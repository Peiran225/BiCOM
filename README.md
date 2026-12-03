# BiCOM

**Fusion-Conditioned Unimodal Learning Improves Multimodal Performance with Missing Modalities**

Haotian Zheng (Xiamen University), Chendi Wang (Xiamen University), Peiran Yu (University of Texas at Arlington)

- Paper: arXiv link to be added.
- Code: <https://github.com/Peiran225/BiCOM>

This repository contains the PyTorch implementation of **BiCOM** (Bilevel Conditional
Optimization for Multimodal Learning). It covers training, complete-input evaluation and
missing-modality evaluation on CREMA-D, Kinetics-Sounds (IEMF 31-class split), CMU-MOSI,
UR-Funny and AV-MNIST.

## Overview

When one modality suffices for most training examples, joint training can leave the other
encoders under-trained. The model then fails when modalities are missing at test time.
BiCOM ties each modality encoder to the **shared fusion head** with a bilevel objective:

1. **Lower level (auxiliary encoders).** The fusion head and the learned missing-modality
   tokens are frozen. An auxiliary encoder `u_i` is trained for each modality `i` on
   single-modality inputs (all other slots filled with the missing token). Its loss estimates
   how far the main encoder's single-modality loss could still drop.
2. **Upper level (main model).** The main encoders `θ_i` and the fusion head `s` minimise
   `L_fuse + Σ_i ρ_i · max(G_i, 0)²`, where `G_i = L_i(θ_i, s) − L_i(u_i, s)` is the
   estimated gap. The auxiliary encoders are held fixed, so there is no differentiation
   through the lower-level optimisation.

At deployment only the main encoders, the fusion head and the learned missing-modality
tokens are used.

### Where the method lives

| Component | File |
| --- | --- |
| BiCOM engine: lower-level updates, gap estimate, penalised upper-level step | [`tasks/simplified_mask_bilevel.py`](tasks/simplified_mask_bilevel.py) (`SimplifiedMaskBiLevelEngine`) |
| Encoders, concat fusion head, learnable missing-modality tokens | [`model/simplified_mask.py`](model/simplified_mask.py), [`model/utils/resnet.py`](model/utils/resnet.py) |
| Per-dataset training/evaluation tasks | `tasks/<dataset>_simplified_mask_v1.py` |
| Command-line entry points | `run/<dataset>_simplified_mask_v1.py` |
| Data loading and preprocessing | `dataloader/<dataset>_v1.py` |
| Missing-modality evaluation (library + CLI) | [`tasks/unimodal_evaluation.py`](tasks/unimodal_evaluation.py), [`scripts/evaluate_missing_modality.py`](scripts/evaluate_missing_modality.py) |
| Checkpointing, metrics, validation selection, sealed test | [`experiment_runtime/`](experiment_runtime/README.md) |
| Joint and other comparison methods (shared runner) | [`run/cremad_baselines.py`](run/cremad_baselines.py), `tasks/*_baselines.py` |

The `--methods BiLevel` runs are BiCOM. `--methods Normal` is plain joint training with the
same architecture.

## Installation

The paper experiments used Python 3.9, PyTorch 1.12.1, torchvision 0.13.1 and CUDA 11.3.

```bash
conda create -n bicom python=3.9 -y
conda activate bicom
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt
```

The code is written for this environment. With PyTorch ≥ 2.6, `torch.load` defaults to
`weights_only=True` and cannot read the full training checkpoints. Set
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before resuming or testing (only for checkpoints you
created yourself). The frozen-encoder linear probe in `tasks/unimodal_evaluation.py` needs
scikit-learn 1.1.3.

Run every command from the repository root. Weights & Biases logging is **off** by default.
The CREMA-D runners accept `--wandb` to turn it on (`pip install wandb` first).

## Data preparation

Datasets are not redistributed. Each runner takes `--data-root` and expects the layout below.
Split sizes are train/validation/test.

| Dataset | Default `--data-root` | Modalities | Split | Files read by the loader |
| --- | --- | --- | --- | --- |
| CREMA-D | `data/CREMAD` | audio, visual | 6028 / 670 / 744 | `protocol_v1/data_gate_manifest.json`, `protocol_v1/primary_{train,validation,test}_samples.jsonl` (fields `sample_id`, `actor_id`, `class_id`, `audio_path` to the `.wav`, `visual_path` to the frame directory) |
| Kinetics-Sounds (IEMF31) | `data/KINETICS_SOUNDS` | audio, visual | 13295 / 1477 / 2594 | `prepared_iemf31_v1/{train,validation,test}.tsv`, `prepared_iemf31_v1/class_map.json`, `media_iemf31_v1/` |
| CMU-MOSI | `data/CMU_MOSI` | text, audio | 1283 / 214 / 686 | `prepared_v1/{train,validation,test}.tsv`, `prepared_v1/<split>_{text,audio}.npy` |
| UR-Funny | `data/URFUNNY` | audio, visual, text | 8074 / 1034 / 1058 | `humor.pkl`, `protocol_v1/data_gate_manifest.json`, `protocol_v1/{train,validation,test}_samples.jsonl` |
| AV-MNIST | `data/AVMNIST/avmnist` | audio, visual | 54000 / 6000 / 10000 | `{audio,image}/{train,test}_data.npy`, `{train,test}_labels.npy`, `protocol_v1/data_gate_manifest.json`, `protocol_v1/{train,validation,test}_{indices.npy,sample_ids.txt}` |

**Kinetics-Sounds (IEMF31).** We use the 31-class Kinetics-Sounds package (`kinetics_sound.zip`)
released by the IEMF authors ([repository](https://github.com/Brain-Cog-Lab/IEMF#dataset-download)).
The training list is split into train and validation by whole source videos (seed 999).
The IEMF test list is kept unchanged. To build the layout:

```bash
python -m scripts.data_audit.prepare_kinetics_sounds_iemf31_v1 \
  --data-root data/KINETICS_SOUNDS \
  --archive /path/to/kinetics_sound.zip --materialize --verify-archive-sha256
```

You can also pre-compute the deterministic training-split features in FP32 to speed up
training. Pass the output to the runner with `--preprocessed-cache-dir`:

```bash
python -m scripts.build_kinetics_training_cache --data-root data/KINETICS_SOUNDS --output data/KINETICS_SOUNDS/train_cache_fp32
```

**CREMA-D, CMU-MOSI, UR-Funny, AV-MNIST.** Raw data: [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D),
[CMU-MOSI](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK),
[UR-Funny](https://github.com/ROC-HCI/UR-FUNNY),
[AV-MNIST](https://drive.google.com/file/d/1KvKynJJca5tDtI5Mmp6CoRh9pQywH8Xp/view).
The split manifests listed above (`protocol_v1/`, `prepared_v1/`) were produced by a
separate data-audit step whose scripts are **not** part of this release. The loaders in
`dataloader/` define the exact fields and file layout they read.

## Training

Each runner trains on the training split, evaluates on the validation split after every
epoch, and keeps `last.ckpt` and `best_val_macro_f1.ckpt` (the checkpoint used for testing).
Outputs go to `<artifact-root>/<DATASET>/<Method>/<protocol>/<config-id>/seed_<seed>/`,
together with `config.json` and `metrics.jsonl`.

CREMA-D with the paper's final BiCOM configuration (seed 999):

```bash
MMBL_EVALUATION_PHASE=train python -m run.cremad_simplified_mask_v1 \
  --mode fair_tuned --methods BiLevel \
  --data-root data/CREMAD --artifact-root checkpoint/paper --config-id paper_bicom \
  --device cuda:0 --seed 999 \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 3e-4 --lr_s 3e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 \
  --inner_steps_T 5 --rho_init 1
```

The final configurations for all datasets are in [`scripts/paper/`](scripts/paper). Each
script trains, tests the selected checkpoint and runs the missing-modality evaluation.
The paper reports seeds 999–1003.

```bash
SEED=999 DEVICE=cuda:0 bash scripts/paper/cremad.sh
```

| Dataset | Script | Optimizer | Batch / epochs | Encoder / head lr | Inner lr | T | ρ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CREMA-D | `cremad.sh` | AdamW | 32 / 20 | 3e-4 / 3e-5 | a 1e-4, v 3e-4 | 5 | 1 |
| Kinetics-Sounds | `kinetics_sounds.sh` | AdamW | 32 / 20 | 3e-4 / 3e-5 | a 9e-5, v 9e-5 | 1 | 3 |
| CMU-MOSI | `mosi.sh` | AdamW† | 32† / 9 | 1e-4 / 1e-5 | a 3e-3, t 3e-5 | 1 | 3 |
| UR-Funny | `urfunny.sh` | AdamW† | 32† / 20† | 1e-5 / 1e-5 | a 1e-4, v 3e-4, t 3e-5 | 1 | 10 |
| AV-MNIST | `avmnist.sh` | SGD† | 32† / 20† | 1e-4 / 1e-5 | a 1e-4, v 1e-4 | 1 | 20 |

† Not stated in the paper. These are the optimizer of the original search configuration and
the runner defaults.

On MOSI, the paper chooses the configuration and training length with five video-grouped
folds and then trains for a fixed nine epochs. This release has no cross-validation driver,
and the MOSI runner selects its checkpoint by validation macro-F1 like the other datasets.

Other BiCOM defaults of `--mode fair_tuned` are listed by `--help`:

- persistent auxiliary encoders;
- `--inner-selection best_iterate`;
- `--reference-context-grad`;
- the positive-part squared penalty;
- `--comparison-batch disjoint` on CREMA-D and Kinetics-Sounds.

**Joint baseline.** Use `--methods Normal --learning_rate <lr>` on the same runners, or the
shared comparison runner, which takes separate encoder and head learning rates. For example,
Joint on AV-MNIST with the rates from the paper's Table 11:

```bash
MMBL_EVALUATION_PHASE=train python -m run.cremad_baselines --method joint --dataset avmnist \
  --data-root data/AVMNIST/avmnist --lr-theta 1e-4 --lr-shared 1e-5 --seed 999 --device cuda:0
```

## Evaluation

The test split is sealed during training. Use the following two steps on the
validation-selected checkpoint.

**1. Complete inputs.** Re-run the runner with the *same* arguments as for training plus
`--resume best --final-test-only`:

```bash
MMBL_EVALUATION_PHASE=final_test python -m run.cremad_simplified_mask_v1 \
  --mode fair_tuned --methods BiLevel \
  --data-root data/CREMAD --artifact-root checkpoint/paper --config-id paper_bicom \
  --device cuda:0 --seed 999 \
  --optim adamw --epochs 20 --batch-size 32 \
  --lr_theta 3e-4 --lr_s 3e-5 --lr_u_a 1e-4 --lr_u_v 3e-4 \
  --inner_steps_T 5 --rho_init 1 \
  --resume best --final-test-only
```

This writes the test metrics to `metrics.jsonl`:

- `fused`: all modalities present;
- `learned_mask`: one modality present, the others replaced by the learned tokens;
- `literal_zero`: one modality present, the others replaced by zeros.

**2. Missing modalities.** Run:

```bash
MMBL_EVALUATION_PHASE=final_test python scripts/evaluate_missing_modality.py \
  --dataset cremad --data-root data/CREMAD \
  --run-dir checkpoint/paper/CREMAD/BiLevel/cremad_simplified_mask_v1/paper_bicom/seed_999
```

It reports `fused` (complete inputs), `a_<modality>` (only that modality present) and
`missing50`. For `missing50`, ⌊N/2⌋ test examples are drawn with `RandomState(0)` and each
loses one uniformly chosen modality. The same pattern is used for every method and seed.
BiCOM fills missing slots with its learned tokens; joint models use training-set feature
means. Results go to `<run-dir>/missing_modality_test.json`; use `--split validation` for
the validation split. The script reads runs of the `run/<dataset>_simplified_mask_v1` runners
(`--methods BiLevel` or `Normal`). For runs of the comparison runner `run/cremad_baselines.py`,
call the same functions in `tasks/unimodal_evaluation.py` directly.

All metrics are macro-F1 (the paper's metric) and accuracy, computed over the full split.

## Main results

These numbers are **paper-reported**: test macro-F1 (%), mean ± SD over seeds 999–1003.

| Setting | CREMA-D | Kinetics-Sounds | MOSI | UR-Funny | AV-MNIST | Avg. |
| --- | --- | --- | --- | --- | --- | --- |
| Half missing (Table 1) | 71.24 ± 1.00 | 53.07 ± 0.98 | 62.60 ± 0.88 | 62.84 ± 0.61 | 63.02 ± 0.21 | 62.55 |
| Complete inputs (Table 3) | 78.41 ± 1.37 | 62.42 ± 1.03 | 70.68 ± 1.01 | 64.26 ± 0.59 | 72.14 ± 0.36 | 69.58 |

## Citation

A BibTeX entry will be added when the arXiv identifier is available.

## Acknowledgments

This code builds on the AGM codebase for *Boosting Multi-modal Model Performance with Adaptive
Gradient Modulation* (Li et al., ICCV 2023; [paper](https://arxiv.org/abs/2308.07686)). Its
MIT license is kept in [`LICENSE`](LICENSE). The Kinetics-Sounds 31-class data package is from
the IEMF authors (He et al., *Science Advances* 2026; [repository](https://github.com/Brain-Cog-Lab/IEMF)).
Please cite their work when you use that package.

## License

This repository is released under the [MIT License](LICENSE). The license file keeps the
original copyright notice of the AGM codebase (© 2023 Hong Li) and adds the copyright of the
BiCOM authors (© 2026 Haotian Zheng, Chendi Wang, Peiran Yu).
