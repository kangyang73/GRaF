# GRAF

## Installation

```bash
/usr/bin/python3.10 -m venv .graf
source .graf/bin/activate

pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

pip install "numpy<2" imageio tqdm tensorboardX scikit-image lpips pyyaml matplotlib pandas scipy opencv-python
```

> **Note:** NumPy must be < 2.0. PyTorch 2.1.0 was compiled against NumPy 1.x and crashes with NumPy 2.x (`_ARRAY_API not found`).

## Datasets

- D1: real collected data
- D2-D7: category A
- D8-D13: category B
- D14-D19: category C

## Experiments

### Type 1: Single-scene (baseline)

Train and test on each scene individually. One model per scene.

```bash
bash scripts/type1_single_scene.sh
```

### Type 2: Cross-scene (same category)

Train on 4 scenes within a category, zero-shot test on 2 held-out scenes.

```bash
bash scripts/type2_catA.sh   # Train D2-D5,  test D6,D7
bash scripts/type2_catB.sh   # Train D8-D11, test D12,D13
bash scripts/type2_catC.sh   # Train D14-D17, test D18,D19
```

### Type 3: Cross-category

Train on 2 categories, zero-shot test on the 3rd.

```bash
bash scripts/type3_AB_testC.sh   # Train A+B (D2-D13),  test C (D14-D19)
bash scripts/type3_AC_testB.sh   # Train A+C (D2-D7,D14-D19), test B (D8-D13)
bash scripts/type3_BC_testA.sh   # Train B+C (D8-D19),  test A (D2-D7)
```

### Type 4: Sim-to-real

Train on all simulated data (D2-D19), zero-shot test on real data (D1).

```bash
bash scripts/type4_sim2real.sh
```

### TODO: Finetuning

- [ ] Type 2: finetune pretrained model on held-out scenes (D6,D7 / D12,D13 / D18,D19)
- [ ] Type 3: finetune pretrained model on held-out category
- [ ] Type 4: finetune pretrained model on D1 (real data)
- [ ] Compare finetuned (1k/10k iters) vs trained from scratch (same iters) vs trained from scratch (converged)
