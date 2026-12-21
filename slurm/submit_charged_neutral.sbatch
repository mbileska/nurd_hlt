#!/bin/bash
set -eo pipefail
module load "${ANACONDA_MODULE:-anaconda3/2026.7}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate disco
set -u
export PYTHONPATH="${CODE_DIR:?}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR="$BASE/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p "$MPLCONFIGDIR"
args=(--run "$RUN_DIR" --threads "$OMP_NUM_THREADS" --commit "$CODE_COMMIT")
case "$STAGE" in
  prepare) args+=(--converted "$CN_CONVERTED" --source "$SOURCE") ;;
  ae|train|score)
    python -c 'import torch; assert torch.cuda.is_available(), "Requested GPU is not visible"; print(torch.cuda.get_device_name())'
    if [[ "$STAGE" == ae ]]; then args+=(--ae-epochs "${CN_AE_EPOCHS:-100}"); fi ;;
  report) ;;
  *) echo "ERROR: unknown charged/neutral stage $STAGE" >&2; exit 2 ;;
esac
python -m scripts.run_charged_neutral "$STAGE" "${args[@]}"
