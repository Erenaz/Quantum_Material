"""Fetch course-format unary/binary features from the API or a public MP release."""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from pymatgen.core import Structure
from matminer.featurizers.composition import ElementProperty, Stoichiometry
from matminer.featurizers.structure import DensityFeatures, SiteStatsFingerprint
from matminer.featurizers.site import CrystalNNFingerprint

FIELDS = ['material_id','formula_pretty','band_gap','formation_energy_per_atom','is_stable','structure']
BUCKET = 'https://materialsproject-build.s3.amazonaws.com'
RELEASE = '2024-11-14'


def snapshot_rows(stable, cap):
    """Uniform reservoir over qualifying records in sorted unary/binary shards."""
    keys = []
    for count in (1, 2):
        prefix = f'collections/{RELEASE}/summary/nelements={count}/'
        params = {'list-type': '2', 'prefix': prefix}
        while True:
            with urlopen(BUCKET+'/?'+urlencode(params), timeout=60) as resp:
                listing = ET.fromstring(resp.read())
            keys.extend(node.text for node in listing.findall('.//{*}Key') if node.text.endswith('.jsonl.gz'))
            token = listing.findtext('{*}NextContinuationToken')
            if not token: break
            params['continuation-token'] = token
    assert keys
    def read_key(key):
        import time
        for attempt in range(3):
            try:
                with urlopen(BUCKET+'/'+key,timeout=60) as resp:
                    raw = gzip.decompress(resp.read())
                return [json.loads(line) for line in raw.splitlines() if line]
            except OSError:
                if attempt==2: raise
                time.sleep(1+attempt)
    sample, seen, rng = [], 0, random.Random(42)
    # Bound outstanding decompressed shards.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        keys.sort()
        for start in range(0,len(keys),12):
            for shard in pool.map(read_key,keys[start:start+12]):
                for doc in shard:
                    if doc.get('is_stable') is not stable or doc.get('deprecated',False): continue
                    if any(doc.get(f) is None for f in FIELDS): continue
                    seen += 1
                    row = {f:doc[f] for f in FIELDS}
                    if cap is None or len(sample)<cap: sample.append(row)
                    else:
                        i = rng.randrange(seen)
                        if i<cap: sample[i] = row
    print('Matching snapshot records:',seen,'sampled:',len(sample),flush=True)
    for row in sample:
        row['structure'] = Structure.from_dict(row['structure'])
    return sample,seen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population',choices=['stable','unstable'],default='stable')
    parser.add_argument('--source',choices=['api','snapshot'],default='api')
    parser.add_argument('--cap',type=int)
    parser.add_argument('--output-dir',type=Path,default=Path('data'))
    args=parser.parse_args()
    if args.cap is not None and args.cap<1: parser.error('cap must be positive')
    stable=args.population=='stable'
    dest=args.output_dir/f'features_1or2_{args.population}.pkl'
    if dest.exists(): raise SystemExit(f'Cache already exists: {dest}')
    meta=dict(population=args.population,source=args.source,cap=args.cap,
              retrieved_utc=datetime.now(timezone.utc).isoformat(), num_elements=[1,2],is_stable=stable)
    if args.source=='snapshot':
        rows,matched=snapshot_rows(stable,args.cap)
        meta.update(release=RELEASE,source_url=BUCKET,matching_records=matched,sampling_seed=42,
                    sampling='reservoir over all nondeprecated complete summary records in sorted unary and binary shards')
    else:
        from mp_api.client import MPRester
        key=os.getenv('MP_API_KEY') or os.getenv('PMG_MAPI_KEY')
        if not key: raise SystemExit('Set MP_API_KEY in the environment or use --source snapshot.')
        with MPRester(key) as mpr:
            docs=mpr.materials.summary.search(num_elements=[1,2],is_stable=stable,fields=FIELDS,chunk_size=1000)
        rows=[{f:getattr(doc,f) for f in FIELDS} for doc in docs]
        rows=[r for r in rows if all(v is not None for v in r.values())]
        meta['matching_records']=len(rows)
        if args.cap and len(rows)>args.cap:
            rows=random.Random(42).sample(sorted(rows,key=lambda r:str(r['material_id'])),args.cap)
    df=pd.DataFrame(rows)
    assert len(df) and df.material_id.is_unique and df.is_stable.eq(stable).all()
    assert all(len(s.composition.elements) in (1,2) for s in df.structure)
    df['composition']=df.structure.map(lambda s:s.composition)
    comp=[Stoichiometry(),ElementProperty.from_preset('magpie')]
    struct=[DensityFeatures(),SiteStatsFingerprint(CrystalNNFingerprint.from_preset('ops'),stats=['mean','std'])]
    for f in comp+struct:
        f.set_n_jobs(1)
        df=f.featurize_dataframe(df,'composition' if f in comp else 'structure',ignore_errors=True,pbar=False)
    names=[n for f in comp+struct for n in f.feature_labels()]
    y=df[['band_gap','formation_energy_per_atom','is_stable']]
    assert np.isfinite(y.iloc[:,:2]).all().all()
    meta.update(n=len(df),feature_names=names,definitions=['Stoichiometry','ElementProperty:magpie','DensityFeatures','CrystalNNFingerprint:ops; SiteStatsFingerprint mean,std'])
    cache=dict(X=df[names],y=y,material_id=df.material_id.astype(str).to_numpy(),formula_pretty=df.formula_pretty.to_numpy(),
               is_stable=df.is_stable.to_numpy(),provenance=meta)
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_suffix('.tmp')
    with temp.open('wb') as f: pickle.dump(cache,f)
    temp.replace(dest)
    meta['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Saved',len(df),'materials with',len(names),'descriptors.',flush=True)


if __name__=='__main__': main()
