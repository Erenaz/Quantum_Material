#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    -h|--help) echo "Usage: bash execution/run.sh   (execute the full notebook using both local caches)"; exit 0 ;;
esac
if (( $# > 0 )); then
    echo "Usage: bash execution/run.sh" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for cache in data/features_1or2_stable.pkl data/features_1or2_unstable.pkl; do
    if [[ ! -r "$cache" ]]; then
        echo "Missing or unreadable input: $cache. See the README reproduction instructions." >&2
        exit 1
    fi
done

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=aisci290a \
    --ExecutePreprocessor.timeout=-1 01_Notebook.ipynb
