#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mode="${1:-notebook}"
if (( $# )); then shift; fi

case "$mode" in
    stable|expanded) exec "${PYTHON:-python3}" -m "script.train_${mode}" "$@" ;;
    fetch) exec "${PYTHON:-python3}" -m script.fetchdata "$@" ;;
    -h|--help) echo "Usage: bash execution/run.sh [notebook|stable|expanded|fetch] [options]"; exit 0 ;;
    notebook) ;;
    *) echo "Unknown mode: $mode (see --help)" >&2; exit 2 ;;
esac
if (( $# )); then echo "The notebook mode takes no options." >&2; exit 2; fi

for cache in data/features_1or2_stable.pkl data/features_1or2_unstable.pkl; do
    if [[ ! -r "$cache" ]]; then
        echo "Missing or unreadable input: $cache. See the README reproduction instructions." >&2
        exit 1
    fi
done

exec jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=aisci290a \
    --ExecutePreprocessor.timeout=-1 01_Notebook.ipynb
