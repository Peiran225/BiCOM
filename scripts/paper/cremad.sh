#!/usr/bin/env bash
# BiCOM on CREMA-D with the final configuration reported in the paper.
# Run from the repository root:  SEED=999 DEVICE=cuda:0 bash scripts/paper/cremad.sh
# Paper seeds: 999 1000 1001 1002 1003.
# Settings: Appendix E.1 (AdamW, batch 32, 20 epochs, encoder/head lr 3e-4/3e-5,
# inner lr audio 1e-4 / video 3e-4, T=5, rho=1).
set -euo pipefail

SEED=${SEED:-999}
DEVICE=${DEVICE:-cuda:0}
DATA_ROOT=${DATA_ROOT:-data/CREMAD}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-checkpoint/paper}
CONFIG_ID=${CONFIG_ID:-paper_bicom}
RUN_DIR="${ARTIFACT_ROOT}/CREMAD/BiLevel/cremad_simplified_mask_v1/${CONFIG_ID}/seed_${SEED}"

COMMON=(--mode fair_tuned --methods BiLevel
        --data-root "${DATA_ROOT}" --artifact-root "${ARTIFACT_ROOT}"
        --config-id "${CONFIG_ID}" --device "${DEVICE}" --seed "${SEED}")

# 1) Train; the checkpoint with the best validation macro-F1 is kept.
MMBL_EVALUATION_PHASE=train python -m run.cremad_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 3e-4 --lr_s 3e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 \
  --inner_steps_T 5 --rho_init 1

# 2) Complete-input test of the validation-selected checkpoint (opened once).
MMBL_EVALUATION_PHASE=final_test python -m run.cremad_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 3e-4 --lr_s 3e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 \
  --inner_steps_T 5 --rho_init 1 \
  --resume best --final-test-only

# 3) Single-modality and half-missing test evaluation of the same checkpoint.
MMBL_EVALUATION_PHASE=final_test python scripts/evaluate_missing_modality.py \
  --dataset cremad --data-root "${DATA_ROOT}" --run-dir "${RUN_DIR}" --device "${DEVICE}"
