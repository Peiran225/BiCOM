#!/usr/bin/env bash
# BiCOM on UR-Funny with the final configuration reported in the paper.
# Run from the repository root:  SEED=999 DEVICE=cuda:0 bash scripts/paper/urfunny.sh
# Paper seeds: 999 1000 1001 1002 1003.
# Settings: Table 11 (encoder/head lr 1e-5/1e-5, inner lr audio 1e-4 / video 3e-4 /
# text 3e-5, T=1, rho=10).
# NOT stated in the paper: optimizer, batch size, epochs. AdamW is the optimizer of
# the original UR-Funny search configuration; batch 32 / 20 epochs are the runner
# defaults. Adjust if the authors confirm different values.
set -euo pipefail

SEED=${SEED:-999}
DEVICE=${DEVICE:-cuda:0}
DATA_ROOT=${DATA_ROOT:-data/URFUNNY}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-checkpoint/paper}
CONFIG_ID=${CONFIG_ID:-paper_bicom}
RUN_DIR="${ARTIFACT_ROOT}/URFUNNY/BiLevel/urfunny_simplified_mask_v1/${CONFIG_ID}/seed_${SEED}"

COMMON=(--mode fair_tuned --methods BiLevel
        --data-root "${DATA_ROOT}" --artifact-root "${ARTIFACT_ROOT}"
        --config-id "${CONFIG_ID}" --device "${DEVICE}" --seed "${SEED}")

# 1) Train; the checkpoint with the best validation macro-F1 is kept.
MMBL_EVALUATION_PHASE=train python -m run.urfunny_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 1e-5 --lr_s 1e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 --lr_u_t 3e-5 \
  --inner_steps_T 1 --rho_init 10

# 2) Complete-input test of the validation-selected checkpoint (opened once).
MMBL_EVALUATION_PHASE=final_test python -m run.urfunny_simplified_mask_v1 "${COMMON[@]}" \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 1e-5 --lr_s 1e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 --lr_u_t 3e-5 \
  --inner_steps_T 1 --rho_init 10 \
  --resume best --final-test-only

# 3) Single-modality and half-missing test evaluation of the same checkpoint.
MMBL_EVALUATION_PHASE=final_test python scripts/evaluate_missing_modality.py \
  --dataset urfunny --data-root "${DATA_ROOT}" --run-dir "${RUN_DIR}" --device "${DEVICE}"
