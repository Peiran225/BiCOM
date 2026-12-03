#!/usr/bin/env bash
# BiCOM on CMU-MOSI with the final configuration reported in the paper.
# Run from the repository root:  SEED=999 DEVICE=cuda:0 bash scripts/paper/mosi.sh
# Paper seeds: 999 1000 1001 1002 1003.
# Settings: Table 11 / Appendix E.1 (encoder/head lr 1e-4/1e-5, inner lr audio 3e-3 /
# text 3e-5, T=1, rho=3, nine training epochs).
# NOT stated in the paper: optimizer and batch size. AdamW is the optimizer of the
# original MOSI search configuration; batch 32 is the runner default.
# PROTOCOL DIFFERENCE: the paper selects the configuration with grouped 5-fold CV and
# reports the model after a fixed 9 epochs. This code has no CV driver; the runner
# keeps the checkpoint with the best macro-F1 on the official validation split.
set -euo pipefail

SEED=${SEED:-999}
DEVICE=${DEVICE:-cuda:0}
DATA_ROOT=${DATA_ROOT:-data/CMU_MOSI}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-checkpoint/paper}
CONFIG_ID=${CONFIG_ID:-paper_bicom}
RUN_DIR="${ARTIFACT_ROOT}/CMU_MOSI/BiLevel/cmu_mosi_simplified_mask_v1/${CONFIG_ID}/seed_${SEED}"

COMMON=(--mode fair_tuned --methods BiLevel
        --data-root "${DATA_ROOT}" --artifact-root "${ARTIFACT_ROOT}"
        --config-id "${CONFIG_ID}" --device "${DEVICE}" --seed "${SEED}")

# 1) Train; the checkpoint with the best validation macro-F1 is kept.
MMBL_EVALUATION_PHASE=train python -m run.cmu_mosi_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 9 --batch-size 32 \
  --lr_theta 1e-4 --lr_s 1e-5 --lr_u_a 3e-3 --lr_u_t 3e-5 \
  --inner_steps_T 1 --rho_init 3

# 2) Complete-input test of the validation-selected checkpoint (opened once).
MMBL_EVALUATION_PHASE=final_test python -m run.cmu_mosi_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 9 --batch-size 32 \
  --lr_theta 1e-4 --lr_s 1e-5 --lr_u_a 3e-3 --lr_u_t 3e-5 \
  --inner_steps_T 1 --rho_init 3 \
  --resume best --final-test-only

# 3) Single-modality and half-missing test evaluation of the same checkpoint.
MMBL_EVALUATION_PHASE=final_test python scripts/evaluate_missing_modality.py \
  --dataset mosi --data-root "${DATA_ROOT}" --run-dir "${RUN_DIR}" --device "${DEVICE}"
