#!/bin/bash
# Type 1: Single-scene baseline
# Train and test on each scene individually (one model per scene)

script_dir=$(dirname "$(realpath "$0")")/..
config_dir=$script_dir/configs
source $(dirname "$0")/gen_config.sh

scenes="D1"

for scene in $scenes; do
    echo "============================================"
    echo "Type 1: Training single-scene on $scene"
    echo "============================================"

    cfg=$config_dir/type1_${scene}.yaml

    # Train
    gen_config $cfg "type1_${scene}" "${scene}" "train"
    cd $script_dir
    python train.py --config_path $cfg

    # Test
    gen_config $cfg "type1_${scene}" "${scene}" "test"
    python inference.py --config_path $cfg

    echo "Done: $scene"
done
