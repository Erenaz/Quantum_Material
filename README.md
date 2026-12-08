# Predicting quantum material properties

Can composition and bulk structure predict Materials Project calculated **band gap (eV)** and **formation energy per atom (eV/atom)**? The [executed notebook](01_Notebook.ipynb) follows 5,141 stable unary and binary materials from the descriptor audit to formula-grouped validation and held-out evaluation. The expansion adds 500 unstable materials from a historical snapshot.

## Presentation

[Download the Quantum Materials presentation video (MOV, 10:12)](Presentation/Quantum%20Material.mov).

## Results

| Comparison | Band gap | Formation energy per atom |
|---|---|---|
| Feature selection by mean validation RMSE, seeds 42–44 | 80 Ridge-ranked inputs won at 0.4790 eV versus 0.5177 with all 141. | All 141 won at 0.1086 eV/atom versus 0.1154 with the best reduced set of 80. |
| Reduced minus full test RMSE, mean of three individual fits | −0.0126 eV, with 29.5% fewer parameters | +0.0082 eV/atom for the same parameter reduction |
| Five-member ensemble on 769 stable test materials | Spread–absolute error Spearman ρ was 0.638 overall and 0.278 among positive gaps. | ρ was 0.449. |
| Joint minus dedicated test RMSE, three matched initializations | −0.0011 eV, small relative to the paired seed SD of 0.0105 eV | +0.0290 eV/atom, with higher error at every seed |

Adding 345 unstable training materials lowered unstable-test RMSE for both properties at seeds 42, 43 and 44. Stable-test formation-energy RMSE rose at all three seeds. Stable-test band-gap RMSE rose at two seeds and fell slightly at seed 44. These are repeated initializations on **one split**, with 769 stable and 67 unstable test materials. The unstable sample was capped and the course cache has an unknown database release. Earlier exploratory work inspected stable test scores. All reported model choices use validation data.

## Assignment map

| Requirement | Notebook evidence and supporting files |
|---|---|
| Audit, formula-grouped split and training-only preprocessing | §§1–5. Checks for unique IDs, disjoint formulas and the 141 retained inputs. |
| Constant, linear and neural baselines for both properties | §§6–8, [validation errors](results/validation_baselines.csv) and §11 [held-out metrics with gap subgroup counts](results/heldout_metrics.csv). Neural baseline rows use seed 42. |
| Independent rankings and smaller MLPs | §§9 and 11. [Named descriptors](results/rankings.csv), [validation errors, sizes and epochs by seed](results/feature_seed_metrics.csv), [paired test comparisons](results/matched_comparisons.csv). |
| Five independent ensemble members | §§10–12. Score the member mean and estimate disagreement with sample variance. [Quartile MAE and counts](results/uncertainty_bins.csv) and [rank correlations](results/uncertainty_correlations.csv). |
| Joint versus dedicated networks | §13. [Matched MAE, RMSE and paired variation](results/joint_vs_single.csv). |
| Extend acquisition and compare stable/unstable training populations | Modified [fetchdata.py](script/fetchdata.py) and §14. [Cohort audit](results/cohort_audit.csv), [absolute MAE and RMSE by seed](results/expanded_seed_metrics.csv), [paired changes by cohort and seed](results/expanded_seed_deltas.csv). |

## Figures

| Open the figure | What it shows |
|---|---|
| [Band-gap feature counts](figures/feature_count_band_gap.png) | Among the tested input counts, 80 Ridge-ranked descriptors gave the lowest three-seed mean validation RMSE. |
| [Formation-energy feature counts](figures/feature_count_formation_energy_per_atom.png) | The full 141-input reference outperformed both reduced-feature paths on validation. |
| [Error by ensemble-disagreement quartile](figures/uncertainty_quartiles.png) | Pooled band-gap error rose across quartiles, while positive-gap MAE peaked in Q3. |
| [Joint versus dedicated](figures/joint_vs_dedicated.png) | Sharing the network increased formation-energy test RMSE for each of three matched seeds. |
| [Effect of adding unstable training materials](figures/expanded_cohorts.png) | Each point is one initialization on the same split. Δ test RMSE is RMSE with stable + unstable training minus RMSE with stable-only training. Negative values indicate improvement. Both properties improved on the unstable cohort at all three seeds. The stable band-gap change crosses zero across seeds. |

## Project scripts

| Entry point | Purpose |
|---|---|
| [execution/run.sh](execution/run.sh) | Launches a numerical experiment, data acquisition, or the full executed notebook. |
| [script/train_stable.py](script/train_stable.py) | Fits baselines, ranked subsets, five-member ensembles, and the two-output network. Saves stable validation and test results. |
| [script/train_expanded.py](script/train_expanded.py) | Fits both training populations at three matched seeds and saves cohort metrics and paired predictions. |
| [script/benchmark_data.py](script/benchmark_data.py) and [script/metrics.py](script/metrics.py) | Load trusted caches, construct formula-grouped partitions, transform inputs and calculate errors and ensemble diagnostics. |
| [fetchdata.py](script/fetchdata.py) | Acquires and featurizes materials. The snapshot command below recreates the expanded input. |
| [regression.py](script/regression.py) | Provides the matched network training and prediction functions imported by the notebook. |

The numerical commands run directly in Python using the active environment. From the project root:

```bash
bash execution/run.sh stable
bash execution/run.sh expanded
```

Each takes `--data-dir` and `--output-dir`. Defaults are `data/` and `runs/stable/` or `runs/expanded/`. The expanded command refits the stable comparators itself, so either command can run independently. The notebook command below also renders the figures and interpretations.

## Reproduction

Run the following commands from the project root, where `01_Notebook.ipynb` and the `script/` directory are located. The CPU analysis was tested in the course 290A environment. To prepare a separate environment using the tested direct package versions, run:

```bash
conda env create -f environment.yml
conda activate qm-submission
python -m ipykernel install --sys-prefix --name aisci290a --display-name "AI SCI 290A"
```

The [environment specification](environment.yml) uses conda-forge package versions. The tested matminer 0.9.3 conda build reports 0.9.2 in Python package metadata. Existing 290A users can use their registered `aisci290a` kernel.

**Inputs.** Place the original trusted course cache at `data/features_1or2_stable.pkl` and the expanded cache at `data/features_1or2_unstable.pkl`. The original stable cache SHA-256 is `c936d1ad3fb7f3a5c969be6583628c150fc4865f1c98bb92fdf8510b42f512b8`. Its original row order determines the split.

**Execute from both caches (offline).** This regenerates the notebook outputs, figures and result files, including the local split manifests and ID-level predictions under `results/`.

```bash
bash execution/run.sh
```

**Acquire the unstable input (network).** With the stable input in place and the unstable cache absent from `data/`, run:

```bash
bash execution/run.sh fetch --source snapshot --population unstable --cap 500 --output-dir data
```

To replay the acquisition alongside existing caches, substitute a fresh directory such as `new_data` for `data`. The script streams the official [MP public snapshot](https://docs.materialsproject.org/downloading-data/aws-opendata) for release 2024-11-14 and selects a seed-42 reservoir of 500 qualifying unary/binary records. It writes the feature cache and a sibling provenance JSON. A snapshot replay reproduced all 500 ordered IDs, labels, targets and descriptor values. The alternative API route reads its key from the environment and queries the current database. Obtain the original stable cache through the course materials to reproduce the reported comparison.
