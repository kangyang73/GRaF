#!/bin/bash
# Type 4: Sim-to-real
# Pretrain on all simulated data (D2-D19), zero-shot + finetune on real data (D1)

script_dir=$(dirname "$(realpath "$0")")/..
config_dir=$script_dir/configs
source $(dirname "$0")/gen_config.sh

# --- Settings ---
train_scenes="D2,D3,D4,D5,D6,D7,D8,D9,D10,D11,D12,D13,D14,D15,D16,D17,D18,D19"
scene=D1
ft_ratio=0.2
ft_iters=20000
ft_lr_graf=0.0001
ft_lr_feat=0.0002

echo "============================================"
echo "Type 4: Sim-to-real (pretrain D2-D19, test D1)"
echo "============================================"

# --- Pretrain ---
cfg=$config_dir/type4_pretrain.yaml
gen_config $cfg "type4_pretrain" "${train_scenes}" "train"
cd $script_dir
python train.py --config_path $cfg

pretrained_ckpt="logs/type4_pretrain/ckpts/model_best.pth"
echo "Pretrained checkpoint: $pretrained_ckpt"

# --- Zero-shot test ---
echo "Zero-shot: $scene (real)"
cfg_test=$config_dir/type4_zeroshot_${scene}.yaml
gen_config $cfg_test "type4_zeroshot_${scene}" "${scene}" "test" "${pretrained_ckpt}"
python inference.py --config_path $cfg_test

# --- Finetune ---
echo "Finetune: $scene (${ft_ratio} data, ${ft_iters} iters)"
cfg_ft=$config_dir/type4_finetune_${scene}.yaml
gen_config $cfg_ft "type4_finetune_${scene}" "${scene}" "train" "${pretrained_ckpt}" ${ft_iters}
python train.py --config_path $cfg_ft --lrate_graf $ft_lr_graf --lrate_feature $ft_lr_feat --finetune_ratio $ft_ratio

# --- Test finetuned ---
echo "Test finetuned: $scene"
ft_ckpt="logs/type4_finetune_${scene}/ckpts/model_best.pth"
cfg_ft_test=$config_dir/type4_finetune_test_${scene}.yaml
gen_config $cfg_ft_test "type4_finetune_${scene}" "${scene}" "test" "${ft_ckpt}"
python inference.py --config_path $cfg_ft_test
