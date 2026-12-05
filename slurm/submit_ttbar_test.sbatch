#!/bin/bash
# Job resources and dependencies are supplied by launch_ttbar_test.sh.
set -eo pipefail
module load "${ANACONDA_MODULE:-anaconda3/2026.7}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate disco
set -u
cd "${RUN_DIR:?}"
export PYTHONPATH="${CODE_DIR:?}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR="$BASE/matplotlib"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
mkdir -p "$MPLCONFIGDIR"
if [[ "$STAGE" == ae || "$STAGE" == nurd || "$STAGE" == score ]]; then
  python -c 'import torch; assert torch.cuda.is_available(), "Requested GPU is not visible"; print(torch.cuda.get_device_name())'
fi
AE="$RUN_DIR/checkpoints/ae/checkpoint_ae.pth"
MODEL="$RUN_DIR/checkpoints/hlt/hlt/nurd/checkpoint_main.pth.tar"
TRAIN=(--data "$RUN_DIR/inputs/background_train/sample.json"
       --gen_weight_path "$RUN_DIR/inputs/background_train/weights.npz" --generator_weight_scope all_events
       --local_testing 1 --manualSeed 42)
case "${STAGE:?}" in
  prepare)
    python -m scripts.prepare_ttbar_holdout --converted "$TTBAR_CONVERTED" --output "$RUN_DIR/inputs" ;;
  ae)
    python "$CODE_DIR/train_ae.py" "${TRAIN[@]}" --output_dir "$RUN_DIR/checkpoints/ae" \
      --ae_weighting_scheme physics --epochs "$TTBAR_AE_EPOCHS" --batch_size 4096
    test -s "$AE" ;;
  nurd)
    test ! -e "$(dirname "$MODEL")"
    python "$CODE_DIR/train_hlt.py" "${TRAIN[@]}" --ae_ckpt "$AE" --exp_name nurd \
      --target_scheme decay8 --balance_strata 1 --balance_clip_quantile 0.995 \
      --batch_size "$TTBAR_BATCH" --epochs "$TTBAR_NURD_EPOCHS" --patience 12 \
      --critic_steps "$TTBAR_CRITIC_STEPS" --critic_shuffle_mode weighted_within_class \
      --nurd_enabled 1 --critic_warmup_epochs 5 --lambda_info_ramp_epochs 10 --lambda_info 1 \
      --selection_after_ramp 1 --min_post_ramp_epochs 15 --contrast_weight 0.3 \
      --checkpoint_every 5 --code_commit "$CODE_COMMIT"
    test -s "$MODEL" ;;
  score)
    python -m scripts.evaluate_ttbar_holdout score --inputs "$RUN_DIR/inputs" --ae "$AE" --model "$MODEL" \
      --output "$RUN_DIR/scores" --acceptance "$TTBAR_A_TARGET" --threads "$OMP_NUM_THREADS" --code-commit "$CODE_COMMIT" ;;
  report)
    python -m scripts.evaluate_ttbar_holdout report --scores "$RUN_DIR/scores" --output "$RUN_DIR/evaluation" \
      --threads "$OMP_NUM_THREADS" ;;
  *) echo "ERROR: unknown stage $STAGE" >&2; exit 2 ;;
esac
