# GRaF: Generalizable Radio Field

**Generalizable Radio-Frequency Radiance Fields for Spatial Spectrum Synthesis**
Kang Yang, Yuning Chen, Wan Du — CVPR 2026

[![Paper](https://img.shields.io/badge/arXiv-2502.05708-b31b1b.svg)](https://arxiv.org/abs/2502.05708)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-GRaF--sim-yellow)](https://huggingface.co/datasets/kyang73/GRaF-sim)
[![Models](https://img.shields.io/badge/🤗%20Models-GRaF--pretrained-yellow)](https://huggingface.co/kyang73/GRaF-pretrained)

A transformer-based neural radio field for predicting wireless channel spectra from sparse
reference measurements. GRaF learns a scene-agnostic prior, enabling zero-shot inference on
unseen scenes and fast finetuning with limited data.

## Highlights

- **Single-scene** training matches per-scene baselines.
- **Cross-scene / cross-category** generalization via a shared feature network + ray transformer.
- **Zero-shot** evaluation on held-out scenes, optionally followed by light **finetuning**.
- **Sim-to-real**: pretrain on simulated scenes, transfer to real measurements.

## Installation

Requires Python 3.10 and a CUDA 12.1-capable GPU.

```bash
python3.10 -m venv .graf
source .graf/bin/activate

pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu121

pip install "numpy<2" imageio tqdm tensorboardX scikit-image lpips \
    pyyaml matplotlib pandas scipy opencv-python
```

> **Note:** NumPy must be `<2.0`. PyTorch 2.1.0 was compiled against NumPy 1.x and crashes
> with NumPy 2.x (`_ARRAY_API not found`).

## Datasets

Place each scene under `data/<scene_id>/`. The repository defines 19 scenes:

| ID        | Description                  |
|-----------|------------------------------|
| `D1`      | Real RFID spectrum measurements — download from [NeRF²](https://github.com/XPengZhao/NeRF2) |
| `D2`–`D7` | Simulated — category A       |
| `D8`–`D13`| Simulated — category B       |
| `D14`–`D19`| Simulated — category C      |

Each scene directory is expected to provide spectrum samples and TX/RX poses. Train/val/test
splits are generated automatically on first run and cached as `train_index.txt` /
`val_index.txt` / `test_index.txt` inside each scene.

Simulated scenes (D2–D19) can be downloaded from
[🤗 kyang73/GRaF-sim](https://huggingface.co/datasets/kyang73/GRaF-sim):

```bash
hf download kyang73/GRaF-sim --repo-type dataset --local-dir data
```

## Pretrained Models

Three pretrained checkpoints are available on
[🤗 kyang73/GRaF-pretrained](https://huggingface.co/kyang73/GRaF-pretrained), matching
Types 2, 3, and 4 below:

| File                   | Pretrained on       | Use with                            |
|------------------------|---------------------|-------------------------------------|
| `type2_catA.pth`       | D2–D5 (category A)  | `configs/type2_catA_test_*.yaml` |
| `type3_AB_testC.pth`   | D2–D13 (A + B)      | `configs/type3_AB_testC_test_*.yaml` |
| `type4_sim2real.pth`   | D2–D19 (all sims)   | `configs/type4_zeroshot_D1.yaml`    |

Download all:

```bash
hf download kyang73/GRaF-pretrained --local-dir pretrained
```

The test YAML configs referenced above are generated on-the-fly by the bash scripts.
To use a pretrained checkpoint **without** running the full pipeline, source
[scripts/gen_config.sh](scripts/gen_config.sh) and generate just the test config you need.
Usage: `gen_config <out.yaml> <expname> <dataset> <mode> <resume_from>`.

**Type 2 — cross-scene (category A, test on D6):**

```bash
source scripts/gen_config.sh
gen_config configs/type2_catA_test_D6.yaml "type2_catA_test_D6" "D6" "test" \
           "pretrained/type2_catA.pth"
python inference.py --config_path configs/type2_catA_test_D6.yaml
```

**Type 3 — cross-category (A+B → C, test on D14):**

```bash
source scripts/gen_config.sh
gen_config configs/type3_AB_testC_test_D14.yaml "type3_AB_testC_test_D14" "D14" "test" \
           "pretrained/type3_AB_testC.pth"
python inference.py --config_path configs/type3_AB_testC_test_D14.yaml
```

**Type 4 — sim-to-real (test on D1):**

```bash
source scripts/gen_config.sh
gen_config configs/type4_zeroshot_D1.yaml "type4_zeroshot_D1" "D1" "test" \
           "pretrained/type4_sim2real.pth"
python inference.py --config_path configs/type4_zeroshot_D1.yaml
```

## Quick Start

All experiments are driven by YAML configs in [configs/](configs/) and launched via the
scripts in [scripts/](scripts/). Logs, checkpoints, and rendered spectra are written to
`logs/<expname>/`.

### Type 1 — Single-scene baseline

Train and test one model per scene.

```bash
bash scripts/type1_single_scene.sh
```

### Type 2 — Cross-scene (same category)

Pretrain on 4 scenes in category A, then zero-shot test on the 2 held-out scenes (D6, D7).
Edit the `train_scenes` / `test_scenes` / `cat` variables at the top of the script to target
categories B or C.

```bash
bash scripts/type2_catA.sh
```

### Type 3 — Cross-category

Pretrain on categories A+B (D2–D13), then zero-shot test on the held-out category C
(D14–D19). Swap the scene lists in the script to run the AC→B or BC→A variants.

```bash
bash scripts/type3_AB_testC.sh
```

### Type 4 — Sim-to-real

Pretrain on all simulated scenes (D2–D19), then zero-shot + finetune on real data (D1).

```bash
bash scripts/type4_sim2real.sh
```

> **Tip:** To skip the pretraining stage, download the corresponding checkpoint from
> [GRaF-pretrained](#pretrained-models) and run only the zero-shot / finetune steps.

## Training & Inference

The driver scripts wrap these two entry points:

```bash
python train.py     --config_path configs/<cfg>.yaml
python inference.py --config_path configs/<cfg>.yaml
```

Common overrides can be passed on the command line (e.g. `--lrate_graf`, `--lrate_feature`,
`--finetune_ratio`, `--gpu`). See [configs/config.py](configs/config.py) for the full list.

Outputs for each run land in `logs/<expname>/`:

```
ckpts/              # model_best.pth, model_<iter>.pth
predictions/        # rendered spectra during training
inference_results/  # plots, spectrums, and per-scene metrics
tensorboard/        # TensorBoard event files
```

## Project Structure

```
GRaF/
├── configs/         # YAML configs + argument schema
├── model/           # feature net, ray sampler/renderer, GRaF transformer
├── scripts/         # experiment pipelines (Types 1–4)
├── utils/           # training helpers, visualization
├── train.py         # training entry point
└── inference.py     # evaluation entry point
```

## Reproducibility

Each run seeds `torch`, `numpy`, and Python's `random`, and saves the resolved config to
`logs/<expname>/config.yml`. Default seed is `5940` (override with `--seed`).

## Citation

```bibtex
@inproceedings{Yang2026_GRaF,
  author    = {Kang Yang and Yuning Chen and Wan Du},
  title     = {Generalizable Radio-Frequency Radiance Fields for Spatial Spectrum Synthesis},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026},
}
```

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details.

Copyright (c) 2025, Kang Yang, Yuning Chen, and Wan Du.
