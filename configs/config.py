import argparse
import os
import yaml


def config_parser(default_config_path):

    parser = argparse.ArgumentParser()

    parser.add_argument('--config_path', type=str, default=default_config_path)
    parser.add_argument('--datadir', type=str, default='data')
    parser.add_argument('--dataset', type=str, default='D1')
    parser.add_argument('--logdir', type=str, default='logs')
    parser.add_argument('--expname', type=str, default='exp')

    parser.add_argument('--train_index_path', type=str, default='train_index.txt')
    parser.add_argument('--val_index_path', type=str, default='val_index.txt')
    parser.add_argument('--test_index_path', type=str, default='test_index.txt')
    parser.add_argument('--train_ratio', type=float, default=0.75)
    parser.add_argument('--val_ratio', type=float, default=0.05)
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'validation'])
    parser.add_argument('--near', type=float, default=0.1)
    parser.add_argument('--far', type=float, default=2.0)
    parser.add_argument('--min_source_neighbors', type=int, default=2)
    parser.add_argument('--max_source_neighbors', type=int, default=10)
    parser.add_argument('--azimuth_start', type=float, default=1.0)
    parser.add_argument('--azimuth_end', type=float, default=360.0)
    parser.add_argument('--elevation_start', type=float, default=1.0)
    parser.add_argument('--elevation_end', type=float, default=90.0)
    parser.add_argument('--neighbor_mul', type=int, default=2)
    parser.add_argument('--finetune_ratio', type=float, default=1.0)

    parser.add_argument('--coarse_feat_dim', type=int, default=32)
    parser.add_argument('--fine_feat_dim', type=int, default=32)
    parser.add_argument('--num_importance', type=int, default=64)
    parser.add_argument('--single_net', action='store_true', default=False)
    parser.add_argument('--netwidth', type=int, default=64)
    parser.add_argument('--trans_depth', type=int, default=4)
    parser.add_argument('--num_freqs', type=int, default=10)
    parser.add_argument('--max_freq_log2', type=int, default=9)
    parser.add_argument('--ff_dp_rate', type=float, default=0.1)
    parser.add_argument('--attn_dp_rate', type=float, default=0.1)
    parser.add_argument('--num_heads', type=int, default=4)

    parser.add_argument('--seed', type=int, default=5940)
    parser.add_argument('--lrate_graf', type=float, default=0.0005)
    parser.add_argument('--lrate_feature', type=float, default=0.001)

    parser.add_argument('--num_iters', type=int, default=500000)
    parser.add_argument('--early_stop', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--early_stop_patience', type=int, default=10)
    parser.add_argument('--val_interval', type=int, default=5000)
    parser.add_argument('--rays_per_step', type=int, default=512)  # effectively the batch size (rays per step)

    parser.add_argument('--num_samples', type=int, default=64)
    parser.add_argument('--inv_uniform', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--det', action='store_true', default=False)
    parser.add_argument('--chunk_size', type=int, default=3600)
    parser.add_argument('--infer_chunk_size', type=int, default=32400)
    parser.add_argument('--infer_fine', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--num_save_plots', type=int, default=20)


    parser.add_argument('--print_interval', type=int, default=100)
    parser.add_argument('--save_interval', type=int, default=10000)
    parser.add_argument('--vis_interval', type=int, default=10000)

    parser.add_argument('--resume_from', type=str, default='')
    parser.add_argument('--load_scheduler', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--load_optimizer', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument('--gpu', type=int, default=0)

    return parser


def parse_args(default_config_path):
    parser = config_parser(default_config_path)

    args, remaining = parser.parse_known_args()

    if os.path.isfile(args.config_path):
        with open(args.config_path) as f:
            nested_cfg = yaml.safe_load(f)

        flat_cfg = {}
        for key, value in nested_cfg.items():
            if isinstance(value, dict):
                flat_cfg.update(value)
            else:
                flat_cfg[key] = value

        parser.set_defaults(**flat_cfg)

    args = parser.parse_args()

    return args
