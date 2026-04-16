#!/bin/bash
# Type 2: Cross-scene within Category A (D2-D7)
# Pretrain on D2-D5, zero-shot test on D6,D7

script_dir=$(dirname "$(realpath "$0")")/..
config_dir=$script_dir/configs
source $(dirname "$0")/gen_config.sh

# --- Settings ---
train_scenes="D2,D3,D4,D5"
test_scenes="D6 D7"
cat=A

echo "============================================"
echo "Type 2: Cross-scene, category $cat"
echo "============================================"

# --- Pretrain ---
cfg=$config_dir/type2_cat${cat}_pretrain.yaml
gen_config $cfg "type2_cat${cat}_pretrain" "${train_scenes}" "train"
cd $script_dir
python train.py --config_path $cfg

pretrained_ckpt="logs/type2_cat${cat}_pretrain/ckpts/model_best.pth"
echo "Pretrained checkpoint: $pretrained_ckpt"

for scene in $test_scenes; do
    # --- Zero-shot test ---
    echo "Zero-shot: $scene"
    cfg_test=$config_dir/type2_cat${cat}_test_${scene}.yaml
    gen_config $cfg_test "type2_cat${cat}_test_${scene}" "${scene}" "test" "${pretrained_ckpt}"
    python inference.py --config_path $cfg_test
done
