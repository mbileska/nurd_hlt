#!/bin/bash
# Fresh no-ttbar AE/NURD followed by a frozen train3M rediscovery benchmark.
set -euo pipefail
if (( $# != 1 )) || [[ ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Usage: bash slurm/launch_ttbar_test.sh UNIQUE_RUN_TAG" >&2; exit 2
fi
RUN_TAG="$1"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ERROR: commit tracked changes before submission" >&2; exit 2
fi
BASE="${BASE:-/scratch/gpfs/IOJALVO/mb7126/nurd_hlt}"
TTBAR_CONVERTED="${TTBAR_CONVERTED:-$BASE/data/train3M_v1/converted_v1}"
for path in FULL_VALIDATION_PASSED train/sample.json test/sample.json weight_train.npz weight_test.npz; do
  if [[ ! -f "$TTBAR_CONVERTED/$path" ]]; then echo "ERROR: missing $TTBAR_CONVERTED/$path" >&2; exit 2; fi
done
TTBAR_AE_EPOCHS="${TTBAR_AE_EPOCHS:-100}"
TTBAR_NURD_EPOCHS="${TTBAR_NURD_EPOCHS:-40}"
TTBAR_BATCH="${TTBAR_BATCH:-1024}"
TTBAR_CRITIC_STEPS="${TTBAR_CRITIC_STEPS:-1}"
TTBAR_TRAIN_TIME="${TTBAR_TRAIN_TIME:-24:00:00}"
TTBAR_A_TARGET="${TTBAR_A_TARGET:-0.01}"
for name in TTBAR_AE_EPOCHS TTBAR_NURD_EPOCHS TTBAR_BATCH TTBAR_CRITIC_STEPS; do
  if [[ ! "${!name}" =~ ^[1-9][0-9]*$ ]]; then echo "ERROR: $name must be a positive integer" >&2; exit 2; fi
done
if (( TTBAR_NURD_EPOCHS < 30 || TTBAR_BATCH < 2 )); then
  echo "ERROR: at least 30 epochs (5 warmup, 10 ramp, 15 post-ramp) and batch size >=2 required" >&2; exit 2
fi
CODE_COMMIT="$(git rev-parse HEAD)"
RUN_DIR="$BASE/outputs/ttbar-test/$RUN_TAG"
CODE_DIR="$RUN_DIR/code"
mkdir -p "$BASE/outputs/ttbar-test"
if ! mkdir "$RUN_DIR"; then echo "ERROR: run exists; choose a fresh tag" >&2; exit 2; fi
mkdir "$CODE_DIR" "$RUN_DIR/logs"
git archive "$CODE_COMMIT" | tar -x -C "$CODE_DIR"
export BASE RUN_TAG RUN_DIR CODE_DIR CODE_COMMIT TTBAR_CONVERTED
export TTBAR_AE_EPOCHS TTBAR_NURD_EPOCHS TTBAR_BATCH TTBAR_CRITIC_STEPS TTBAR_A_TARGET

submit() {
  local stage="$1" dependency="$2"
  shift 2
  local flags=()
  if [[ -n "$dependency" ]]; then flags=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
  STAGE="$stage" sbatch --parsable "${flags[@]}" "$@" --job-name="ttbar_${RUN_TAG}_${stage}" --export=ALL \
    --output="$RUN_DIR/logs/${stage}-%j.out" --error="$RUN_DIR/logs/${stage}-%j.err" \
    "$CODE_DIR/slurm/submit_ttbar_test.sbatch"
}
echo "Run directory: $RUN_DIR"
echo "Code: $CODE_COMMIT"
prep=$(submit prepare '' --partition=cpu --cpus-per-task=4 --mem=16G --time=02:00:00)
echo "Preparation job: $prep"
ae=$(submit ae "${prep%%;*}" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=08:00:00)
echo "AE job: $ae"
nurd=$(submit nurd "${ae%%;*}" --gres=gpu:1 --cpus-per-task=4 --mem=64G --time="$TTBAR_TRAIN_TIME")
echo "NURD job: $nurd"
score=$(submit score "${nurd%%;*}" --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=08:00:00)
echo "Scoring job: $score"
report=$(submit report "${score%%;*}" --partition=cpu --cpus-per-task=4 --mem=16G --time=08:00:00)
echo "Plot/report job: $report"
echo "Results: $RUN_DIR/evaluation/ttbar_holdout_summary.json"
