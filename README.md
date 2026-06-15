# IUPPose

Standalone two-view **relative camera pose estimation** project, extracted from
the HiSplat repo. It keeps the full PoseNet/"enhancer" pipeline — training,
evaluation (MegaDepth-1500 & ScanNet-1500), benchmarking and visualization —
with no dependency on the Gaussian-splatting application code's runtime.

## Layout

```
IUPPose/
├── scripts/                 # clean entry points (use these)
│   ├── env.sh               # shared env: PYTHONPATH + dataset paths (edit here)
│   ├── train.sh             # training (torchrun, 4 GPU)
│   ├── eval.sh              # eval on MegaDepth-1500 / ScanNet-1500
│   ├── benchmark.sh         # speed/accuracy + per-module timing plots
│   └── link_assets.sh       # (re)create the data/weight symlinks
├── pose_tools/              # entry scripts + training/eval libs
│   ├── train_posenet.py     # training loop (Hydra)
│   ├── eval_posenet.py      # eval entry (Hydra)
│   ├── eval_posenet_lib.py  # MegaDepth/ScanNet-1500 evaluators
│   ├── benchmark_posenet.py # benchmarking + plots
│   ├── eval_scannet_val.py  # validation-set evaluator (paired with eval_scannet_val.sh)
│   ├── augmentation.py      # data augmentation utilities (see "Data augmentation" below)
│   ├── train_utils/         # loss computer, dataloader, checkpointing, metrics
│   └── eval_utils/          # depth metrics
├── src/                     # model code (enhancer / pose_enhancer / decoders / losses / geometry / visualization)
├── config/                  # Hydra configs (main_enhanced.yaml + experiment, model/enhancer, loss, posenet_train, dataset)
├── docs/                    # technical reference: benchmark, augmentation, depth, overlap, eval-config notes
├── third_party/
│   ├── accelerated_features/ # provides `modules.dataset.*` + `modules.eval.*` (datasets, MegaDepth/ScanNet-1500)
│   └── reloc3r -> ...        # symlink, optional (vit enhancer variant / reloc3r_preprocess.py)
├── checkpoints/   -> ...     # symlink: dinov2 backbone + trained ckpts (NOT bundled)
├── OpenDataLab___ScanNet_v2/ -> ...  # symlink: ScanNet-1500 eval data (1.9 TB, NOT bundled)
├── requirements.txt
└── .gitignore
```

`src.*`, `pose_tools.*` resolve from the project root; `modules.*` resolves from
`third_party/accelerated_features` — both are put on `PYTHONPATH` by `scripts/env.sh`.

## External symlinks (NOT bundled)

These three are symlinks back into the parent HiSplat project to avoid
duplicating multi-TB data and large checkpoints:

| Symlink                      | Source                                              | Purpose                                  |
|------------------------------|-----------------------------------------------------|------------------------------------------|
| `checkpoints/`               | `/mnt/data/jun.wang03/HiSplat/checkpoints`          | DINOv2 backbone + trained ckpts (loaded at runtime) |
| `OpenDataLab___ScanNet_v2/`  | `/mnt/data/jun.wang03/HiSplat/OpenDataLab___ScanNet_v2` | ScanNet-1500 eval data (1.9 TB) |
| `third_party/reloc3r/`       | `/mnt/data/jun.wang03/HiSplat/third_party/reloc3r`  | Optional, for the ViT enhancer variant   |

Recreate them via `bash scripts/link_assets.sh` (override source with `HISPLAT_SRC=...`).

## Setup (uv)

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` is
the source of truth; Python is pinned to 3.10 (`.python-version`) and torch is pinned
to the original env (`torch==2.1.2` + cu118).

```bash
cd /mnt/data/jun.wang03/IUPPose

# Create .venv and install all deps (uv fetches a managed CPython 3.10 if needed).
uv sync

# (Re)create the heavy symlinks (weights + ScanNet). Override source with HISPLAT_SRC=...
bash scripts/link_assets.sh
```

`scripts/env.sh` auto-detects `./.venv`, so the entry scripts below use it without
`uv run`. (You can still `uv run bash scripts/train.sh ...` explicitly.)

> **Different CUDA?** Edit the `pytorch-cu118` index url in `pyproject.toml`
> (e.g. `.../whl/cu121`), bump the `torch`/`torchvision` pins if needed, then `uv lock && uv sync`.
> A non-uv `requirements.txt` is also kept for pip users (torch must be installed separately).

### Datasets (edit `scripts/env.sh`)

| Use            | Env var          | Default                                  | Must contain                                   |
|----------------|------------------|------------------------------------------|------------------------------------------------|
| Train          | `MEGADEPTH_ROOT` | `/mnt/data/jun.wang03/xfeat_data`        | `MegaDepth_v1`, `train_data/`                  |
| Eval MegaDepth | `MEGADEPTH_DIR`  | `/mnt/data/jun.wang03/megadepth`         | `megadepth_test_1500/`, `megadepth_indices/`   |
| Eval ScanNet   | `SCANNET_ROOT`   | `IUPPose/OpenDataLab___ScanNet_v2` (link)| ScanNet-1500 test pairs                        |

The DINOv2 backbone is loaded as `./checkpoints/dinov2_vitb14_pretrain.pth`
(cwd-relative), which the `checkpoints` symlink satisfies.

## Usage

```bash
# Train (4 GPUs by default; override with NPROC=8). Extra args pass through to Hydra.
bash scripts/train.sh
bash scripts/train.sh posenet_train.steps=80000 output_dir=my_run

# Evaluate a checkpoint
bash scripts/eval.sh outputs/<run>/checkpoints/posenet_md_step_160000.pth megadepth
bash scripts/eval.sh outputs/<run>/checkpoints/posenet_md_step_160000.pth scannet

# Benchmark + visualization (writes module_timings.png etc.)
bash scripts/benchmark.sh outputs/<run>/checkpoints/posenet_md_step_160000.pth megadepth
```

The model architecture overrides in `eval.sh`/`benchmark.sh` mirror `train.sh`,
so a checkpoint produced by `train.sh` loads with `strict=True`. All outputs land
under `outputs/`.

### Direct Hydra invocation (alternative)

If you don't need the canonical training recipe baked into `scripts/train.sh`, you
can drive the Hydra entry points directly:

```bash
# Train on MegaDepth (default)
export MEGADEPTH_ROOT=/path/to/megadepth
python pose_tools/train_posenet.py

# Train on ScanNet
export SCANNET_ROOT=/path/to/scannet
python pose_tools/train_posenet.py posenet_train=scannet

# Mixed (MegaDepth + ScanNet)
python pose_tools/train_posenet.py posenet_train=mixed

# Distributed (4 GPU)
torchrun --nproc_per_node=4 pose_tools/train_posenet.py \
    posenet_train=scannet posenet_train.batch_size=8

# Eval on ScanNet-1500
export SCANNET1500_DIR=/path/to/scannet/scannet_test_1500
python pose_tools/eval_posenet.py \
    checkpointing.load=path/to/checkpoint.pth \
    +eval_dataset=scannet
```

Common knobs: `posenet_train.lr=`, `posenet_train.batch_size=`, `posenet_train.steps=`,
`posenet_train.scannet_ratio=` (mixed-training ratio).

### Inspecting results

```bash
# Training logs (TensorBoard)
tensorboard --logdir outputs/<run>/logdir

# Eval JSON
cat outputs/<run>/posenet_eval_megadepth.json
cat outputs/<run>/posenet_eval_scannet1500.json
```

The ScanNet-1500 evaluator reuses the MegaDepth evaluation logic with a swapped
dataset loader, so reported metrics match between the two: rotation/translation
errors (deg/L2), `mAA AUC@{5,10,20}`, `mAcc@{5,10,20}`.

## Data augmentation

The training script supports photometric + occlusion augmentation, disabled by default.
Enable it via Hydra overrides on `posenet_train.augmentation`:

```bash
# Standard preset (recommended starting point)
bash scripts/train.sh \
    posenet_train.augmentation.enabled=true \
    posenet_train.augmentation.preset=default \
    posenet_train.augmentation.mode=full

# Other presets: light (fast experiments) / strong (severe overfitting)
posenet_train.augmentation.preset=strong
```

| Preset / mode      | Speed | Use case               |
|--------------------|-------|------------------------|
| disabled (default) | 100%  | debugging only         |
| `light` + `light`  |  95%  | fast iteration         |
| `default` + `full` |  85%  | recommended training   |
| `strong` + `full`  |  85%  | severe overfitting     |

Augmentation is automatically disabled during eval. To preview an augmentation
preset on a sample image:

```bash
python pose_tools/augmentation.py        # writes augmentation_demo.png
python pose_tools/test_augmentation.py   # CPU-only sanity check
```

Implementation details (knobs, geometric vs photometric breakdown) are in
`docs/AUGMENTATION_IMPLEMENTATION.md`.

## How it was extracted

- Copied wholesale: `src/`, `pose_tools/`, `config/`, `third_party/accelerated_features`.
- Heavy data/weights are symlinked (see "External symlinks" above).
- All hardcoded `/mnt/data/jun.wang03/HiSplat` paths in code/config were rewritten to `IUPPose`.

The original HiSplat repo is left untouched (this was a copy, not a move).

## Further reading

Specialized technical notes live in `docs/`:

- `BENCHMARK_README.md`, `BENCHMARK_EXAMPLES.md` — per-module timing profiler
- `AUGMENTATION_IMPLEMENTATION.md` — augmentation internals & ablations
- `DEPTH_CONSISTENCY_EXPLAINED.md`, `DEPTH_INTRINSIC_FIX.md` — depth/intrinsic gotchas
- `EVAL_CONFIG_ANALYSIS.md` — config diagnostics for eval-time mismatches
- `CHECK_OVERLAP_README.md`, `SCANNET_OVERLAP_README.md` — view-pair overlap analysis
- `FEATURE_WARPING_CONFIG.md` — feature-warping ablation guide
- `SCENE_BALANCE_SAMPLING.md` — multi-scene training sampler
- `EVAL_VAL_README.txt`, `VAL_EVAL_SUMMARY.txt` — validation-set evaluator reference
