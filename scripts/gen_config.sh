#!/bin/bash
# Shared function to generate nested yaml config

gen_config() {
    local CFG_PATH=$1
    local EXPNAME=$2
    local DATASET=$3
    local MODE=$4
    local RESUME_FROM=${5:-""}
    local NUM_ITERS=${6:-500000}
    local LOAD_SCHED=${7:-True}
    local LOAD_OPT=${8:-True}

    cat > $CFG_PATH <<EOF
path:
  datadir: data
  dataset: ${DATASET}
  logdir: logs
  expname: ${EXPNAME}

data:
  train_index_path: train_index.txt
  val_index_path: val_index.txt
  test_index_path: test_index.txt
  train_ratio: 0.75
  val_ratio: 0.05
  mode: ${MODE}
  near: 0.1
  far: 2.0
  min_source_neighbors: 2
  max_source_neighbors: 10
  azimuth_start: 1.0
  azimuth_end: 360.0
  elevation_start: 1.0
  elevation_end: 90.0
  neighbor_mul: 2

network:
  coarse_feat_dim: 64
  fine_feat_dim: 64
  num_importance: 0
  single_net: False
  netwidth: 128
  trans_depth: 8
  num_freqs: 10
  max_freq_log2: 9
  ff_dp_rate: 0.1
  attn_dp_rate: 0.1
  num_heads: 4

training:
  seed: 5940
  lrate_graf: 0.0005
  lrate_feature: 0.001

  num_iters: ${NUM_ITERS}
  early_stop: False
  early_stop_patience: 10
  val_interval: 5_000
  rays_per_step: 512

rendering:
  num_samples: 64
  inv_uniform: True
  det: False
  chunk_size: 3600
  infer_chunk_size: 3600
  infer_fine: False
  num_save_plots: 20

logging:
  print_interval: 1000
  save_interval: 10_000
  vis_interval: 10_000

checkpoint:
  resume_from: "${RESUME_FROM}"
  load_scheduler: ${LOAD_SCHED}
  load_optimizer: ${LOAD_OPT}
  resume: True

device:
  gpu: 0
EOF
}
