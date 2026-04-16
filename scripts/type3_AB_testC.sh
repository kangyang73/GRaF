#!/bin/bash
# Type 3: Cross-category — Train on A+B, test on C
# Train: D2-D13, Test: D14-D19

script_dir=$(dirname "$(realpath "$0")")/..
config_dir=$script_dir/configs
source $(dirname "$0")/gen_config.sh

# --- Settings ---
train_scenes="D2,D3,D4,D5,D6,D7,D8,D9,D10,D11,D12,D13"
test_scenes="D14 D15 D16 D17 D18 D19"
combo=AB_testC

echo "============================================"
echo "Type 3: Train on A+B, test on C"
echo "============================================"

# --- Pretrain ---
cfg=$config_dir/type3_${combo}_pretrain.yaml
gen_config $cfg "type3_${combo}_pretrain" "${train_scenes}" "train"
cd $script_dir
python train.py --config_path $cfg

pretrained_ckpt="logs/type3_${combo}_pretrain/ckpts/model_best.pth"
echo "Pretrained checkpoint: $pretrained_ckpt"

for scene in $test_scenes; do
    echo "Zero-shot: $scene"
    cfg_test=$config_dir/type3_${combo}_test_${scene}.yaml
    gen_config $cfg_test "type3_${combo}_test_${scene}" "${scene}" "test" "${pretrained_ckpt}"
    python inference.py --config_path $cfg_test
done
