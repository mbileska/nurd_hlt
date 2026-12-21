#!/bin/bash
# Matched standard/topology runs; submit the optional tail critic after reviewing them.
set -euo pipefail
if (( $# != 2 )); then
  echo "Usage: bash slurm/launch_split_inputs.sh TAG (TTBAR_RUN_DIR or latest)" >&2
  echo "       bash slurm/launch_split_inputs.sh --add-tail TAG" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
BASE="${BASE:-/scratch/gpfs/IOJALVO/mb7126/nurd_hlt}"
RUN_TAG="$1"
SOURCE="$2"
TAIL_ONLY=0
if [[ "$1" == --add-tail ]]; then RUN_TAG="$2"; TAIL_ONLY=1; fi
if [[ ! "$RUN_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then echo "ERROR: invalid run tag" >&2; exit 2; fi
RUN_DIR="$BASE/outputs/split_inputs/$RUN_TAG"
CODE_DIR="$RUN_DIR/code"
export BASE RUN_DIR CODE_DIR RUN_TAG

submit() {
  local stage="$1" arm="$2" dependency="$3"
  shift 3
  local flags=()
  if [[ -n "$dependency" ]]; then flags=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes); fi
  STAGE="$stage" SPLIT_ARM="$arm" sbatch --parsable "${flags[@]}" "$@" --chdir="$RUN_DIR" --export=ALL \
    --job-name="${RUN_TAG}_${arm}_${stage}" --cpus-per-task=4 \
    --output="$RUN_DIR/logs/${arm}_${stage}-%j.out" --error="$RUN_DIR/logs/${arm}_${stage}-%j.err" \
    "$CODE_DIR/slurm/submit_split_inputs.sbatch"
}

arm_chain() {
  local arm="$1" dependency="$2" limit="$3" training scoring
  training=$(submit train "$arm" "$dependency" --gres=gpu:1 --mem=64G --time="$limit") || return
  echo "$arm training: $training" >&2
  scoring=$(submit score "$arm" "${training%%;*}" --gres=gpu:1 --mem=48G --time=08:00:00) || return
  echo "$arm scoring: $scoring" >&2
  submit report "$arm" "${scoring%%;*}" --partition=cpu --mem=16G --time=08:00:00
}

if (( TAIL_ONLY )); then
  if [[ ! -s "$RUN_DIR/comparison/comparison.json" || ! -s "$RUN_DIR/code_commit" ]]; then
    echo "ERROR: wait for the pilot comparison before starting the added tail critic" >&2; exit 2
  fi
  if ! mkdir "$RUN_DIR/tail_submission"; then echo "ERROR: tail arm already submitted or attempted" >&2; exit 2; fi
  CODE_COMMIT=$(<"$RUN_DIR/code_commit")
  export CODE_COMMIT
  tail_report=$(arm_chain topology_double '' "${SPLIT_TAIL_TIME:-2-00:00:00}")
  echo "Topology + tail report: $tail_report"
  comparison=$(submit compare with_tail "${tail_report%%;*}" --partition=cpu --mem=16G --time=02:00:00)
  echo "Comparison job: $comparison"
  echo "Results: $RUN_DIR/comparison_with_tail/"
  exit
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "ERROR: commit tracked changes before submission" >&2; exit 2
fi
if [[ "$SOURCE" == latest ]]; then
  latest=''
  for candidate in "$BASE"/outputs/ttbar-test/*/evaluation/ttbar_holdout_summary.json; do
    if [[ -s "$candidate" && ( -z "$latest" || "$candidate" -nt "$latest" ) ]]; then latest="$candidate"; fi
  done
  if [[ -z "$latest" ]]; then echo "ERROR: no completed ttbar campaign found under $BASE/outputs/ttbar-test" >&2; exit 2; fi
  SOURCE=${latest%/evaluation/ttbar_holdout_summary.json}
fi
SOURCE=$(realpath -e -- "$SOURCE")
for path in inputs/preparation.json checkpoints/ae/checkpoint_ae.pth \
    checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar scores/frozen_plan.json scores/inference_complete.json \
    scores/calibration.npz scores/background_check.npz scores/ttbar_signal.npz; do
  if [[ ! -s "$SOURCE/$path" ]]; then echo "ERROR: missing $SOURCE/$path" >&2; exit 2; fi
done
CODE_COMMIT=$(git rev-parse HEAD)
export SOURCE CODE_COMMIT
mkdir -p "$BASE/outputs/split_inputs"
if ! mkdir "$RUN_DIR"; then echo "ERROR: run exists; choose a fresh tag" >&2; exit 2; fi
mkdir "$CODE_DIR" "$RUN_DIR/logs"
git archive "$CODE_COMMIT" | tar -x -C "$CODE_DIR"
printf '%s\n' "$CODE_COMMIT" > "$RUN_DIR/code_commit"
echo "Run directory: $RUN_DIR"
echo "Source ttbar campaign: $SOURCE"
prep=$(submit prepare common '' --partition=cpu --mem=8G --time=00:20:00)
echo "Preparation job: $prep"
std_report=$(arm_chain standard "${prep%%;*}" "${SPLIT_TRAIN_TIME:-24:00:00}")
echo "Standard report: $std_report"
top_report=$(arm_chain topology "${prep%%;*}" "${SPLIT_TRAIN_TIME:-24:00:00}")
echo "Topology report: $top_report"
comparison=$(submit compare common "${std_report%%;*}:${top_report%%;*}" --partition=cpu --mem=16G --time=02:00:00)
echo "Comparison job: $comparison"
echo "Results: $RUN_DIR/comparison/ and $RUN_DIR/evaluation/"
