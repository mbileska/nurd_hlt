#!/bin/bash
# First audit only; train explicitly after checking weighted view coverage.
set -euo pipefail
if (( $# < 2 || $# > 3 )) || [[ ! "$2" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Usage: bash slurm/launch_charged_neutral.sh audit TAG [TTBAR_RUN_DIR|latest]" >&2
  echo "       bash slurm/launch_charged_neutral.sh train TAG" >&2
  echo "       bash slurm/launch_charged_neutral.sh calo-convert TAG TTBAR_RUN_DIR" >&2
  echo "       bash slurm/launch_charged_neutral.sh calo-audit TAG TTBAR_RUN_DIR" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PHASE="$1"
TAG="$2"
BASE="${BASE:-/scratch/gpfs/IOJALVO/mb7126/nurd_hlt}"
RUN_DIR="$BASE/outputs/split_inputs/$TAG"
CODE_DIR="$RUN_DIR/code"
export BASE RUN_DIR CODE_DIR

submit() {
  local stage="$1" dep="$2"
  shift 2
  local flags=()
  if [[ -n "$dep" ]]; then flags=(--dependency="afterok:${dep%%;*}" --kill-on-invalid-dep=yes); fi
  STAGE="$stage" sbatch --parsable "${flags[@]}" "$@" --cpus-per-task=4 --chdir="$RUN_DIR" --export=ALL \
    --job-name="${TAG}_${stage}" --output="$RUN_DIR/logs/${stage}-%j.out" --error="$RUN_DIR/logs/${stage}-%j.err" \
    "$CODE_DIR/slurm/submit_charged_neutral.sbatch"
}

case "$PHASE" in
  audit|calo-convert|calo-audit)
    if ! git diff --quiet || ! git diff --cached --quiet; then echo "ERROR: commit tracked changes first" >&2; exit 2; fi
    export VIEW_KIND=charged_neutral
    if [[ "$PHASE" == calo-* ]]; then
      export VIEW_KIND=calo_track
      [[ $# == 3 && "${3:-}" != latest ]] || { echo "Specify the original ttbar reference directory" >&2; exit 2; }
      CN_CONVERTED="${CALO_CONVERTED:-$BASE/data/train3M_v1/calo_track_$TAG}"
    else
      CN_CONVERTED="${CN_CONVERTED:-$BASE/data/train3M_v1/charged_neutral_v1}"
    fi
    SOURCE="${3:-latest}"
    if [[ "$SOURCE" == latest ]]; then
      latest=''
      for candidate in "$BASE"/outputs/ttbar-test/*/evaluation/ttbar_holdout_summary.json; do
        if [[ -s "$candidate" && ( -z "$latest" || "$candidate" -nt "$latest" ) ]]; then latest="$candidate"; fi
      done
      if [[ -z "$latest" ]]; then echo "ERROR: no completed ttbar-test reference found" >&2; exit 2; fi
      SOURCE=${latest%/evaluation/ttbar_holdout_summary.json}
    fi
    SOURCE=$(realpath -e -- "$SOURCE")
    if [[ "$PHASE" == calo-convert ]]; then
      : "${ROOT_LIST:?Set ROOT_LIST to the ordered Della ROOT file list}"
      : "${PHYSICS_WEIGHTS:?Set PHYSICS_WEIGHTS to the original all-event npz}"
      ROOT_LIST=$(realpath -e -- "$ROOT_LIST")
      PHYSICS_WEIGHTS=$(realpath -e -- "$PHYSICS_WEIGHTS")
      export ROOT_LIST PHYSICS_WEIGHTS
      [[ -s "$ROOT_LIST" && -s "$PHYSICS_WEIGHTS" && ! -e "$CN_CONVERTED" ]] || {
        echo "ERROR: missing conversion inputs or output already exists: $CN_CONVERTED" >&2; exit 2; }
    elif [[ ! -s "$CN_CONVERTED/conversion_report.json" || -e "$CN_CONVERTED/.conversion_incomplete" ]]; then
      echo "ERROR: complete the conversion to $CN_CONVERTED first" >&2; exit 2
    fi
    for file in inputs/preparation.json scores/frozen_plan.json checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar; do
      if [[ ! -s "$SOURCE/$file" ]]; then echo "ERROR: missing $SOURCE/$file" >&2; exit 2; fi
    done
    CN_CONVERTED=$(realpath -m -- "$CN_CONVERTED")
    CODE_COMMIT=$(git rev-parse HEAD)
    export CN_CONVERTED SOURCE CODE_COMMIT
    mkdir -p "$BASE/outputs/split_inputs"
    mkdir "$RUN_DIR"
    mkdir "$CODE_DIR" "$RUN_DIR/logs"
    git archive "$CODE_COMMIT" | tar -x -C "$CODE_DIR"
    printf '%s\n' "$CODE_COMMIT" > "$RUN_DIR/code_commit"
    convert=''
    if [[ "$PHASE" == calo-convert ]]; then
      cp "$ROOT_LIST" "$RUN_DIR/della_roots.txt"
      convert=$(submit convert '' --partition=cpu --mem=48G --time=06:00:00)
      echo "Conversion job: $convert"
      echo "Converted: $CN_CONVERTED"
    fi
    audit=$(submit prepare "$convert" --partition=cpu --mem=32G --time=02:00:00)
    echo "Audit job: $audit"
    echo "Run: $RUN_DIR"
    echo "Reference: $SOURCE"
    echo "Audit: $RUN_DIR/view_audit.json"
    ;;
  train)
    if (( $# != 2 )) || [[ ! -s "$RUN_DIR/contract.json" || ! -s "$RUN_DIR/view_audit.json" ]]; then
      echo "ERROR: run the audit first and inspect view_audit.json before submitting training" >&2; exit 2
    fi
    CODE_COMMIT=$(<"$RUN_DIR/code_commit")
    export CODE_COMMIT
    mkdir "$RUN_DIR/training_submission"
    ae=$(submit ae '' --gres=gpu:1 --mem=32G --time=08:00:00)
    echo "AE job: $ae"
    nurd=$(submit train "$ae" --gres=gpu:1 --mem=48G --time="${CN_NURD_TIME:-24:00:00}")
    echo "Encoder job: $nurd"
    score=$(submit score "$nurd" --gres=gpu:1 --mem=32G --time=08:00:00)
    echo "Score job: $score"
    report=$(submit report "$score" --partition=cpu --mem=16G --time=08:00:00)
    echo "Evaluation job: $report"
    echo "Results: $RUN_DIR/evaluation/matched_acceptance.csv"
    ;;
  *) echo "ERROR: use audit or train" >&2; exit 2 ;;
esac
