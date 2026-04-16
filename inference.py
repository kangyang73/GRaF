import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json
import numpy as np
import torch
import lpips
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.graf_model import GRAFModel
from model.ray_sample import RaySamplerSingleImage
from configs import config
from model.dataset import SpectrumDataset, split_dataset_random
from utils.train_utils import log_view, set_seed, resolve_datadir


def test(args):
    set_seed(args.seed)
    device = torch.device("cuda:{}".format(args.gpu))
    datadir = resolve_datadir(args)

    # --- Output directories ---
    out_folder = os.path.join(args.logdir, args.expname)
    model_out_folder = os.path.join(out_folder, "ckpts")

    results_dir = os.path.join(out_folder, "inference_results")
    plots_dir = os.path.join(results_dir, "plots")
    spectrums_dir = os.path.join(results_dir, "spectrums")
    metrics_dir = os.path.join(results_dir, "metrics")
    for d in [results_dir, plots_dir, spectrums_dir, metrics_dir]:
        os.makedirs(d, exist_ok=True)

    # --- Data split and loading ---
    datadirs = datadir if isinstance(datadir, list) else [datadir]
    for d in datadirs:
        split_dataset_random(
            d,
            os.path.join(d, args.train_index_path),
            os.path.join(d, args.test_index_path),
            ratio=args.train_ratio,
            seed=args.seed,
            val_path=os.path.join(d, args.val_index_path),
            ratio_val=args.val_ratio,
        )

    test_dataset = SpectrumDataset(args, datadir, args.mode)
    test_loader = DataLoader(test_dataset, batch_size=1)

    # --- Load model ---
    graf_model = GRAFModel(
        args,
        model_out_folder,
        load_opt=args.load_optimizer,
        load_scheduler=args.load_scheduler,
    )
    loss_lpips_t = lpips.LPIPS(net='alex')

    # Use larger chunk size for inference (full GPU available)
    args.chunk_size = args.infer_chunk_size

    # --- Evaluation loop ---
    mse_list = []
    ssim_list = []
    psnr_list = []
    lpips_list = []
    neighbor_records = []

    # Only save plots for a random subset of test samples
    num_test = len(test_dataset)
    num_plots = min(args.num_save_plots, num_test)
    plot_indices = set(np.random.choice(num_test, num_plots, replace=False))

    for idx, val_data in enumerate(tqdm(test_loader, desc="Testing")):
        tmp_ray_sampler = RaySamplerSingleImage(
            val_data,
            device,
            azimuth_start=args.azimuth_start,
            azimuth_end=args.azimuth_end,
            elevation_start=args.elevation_start,
            elevation_end=args.elevation_end,
            rng_seed=args.seed,
        )
        gt_spectrum = tmp_ray_sampler.spectrum.reshape(
            tmp_ray_sampler.n_elevation, tmp_ray_sampler.n_azimuth, 1,
        )

        # Extract original sample name from path (e.g., "00042" from ".../spectrum/00042.png")
        query_path = val_data["spectrum_path"][0]
        sample_name = os.path.splitext(os.path.basename(query_path))[0]
        src_paths = val_data["src_neighbor_paths"]
        if isinstance(src_paths[0], (list, tuple)):
            src_paths = [p[0] if isinstance(p, (list, tuple)) else p for p in src_paths]
        neighbor_records.append({
            "query": query_path,
            "neighbors": src_paths,
        })

        # Render full spectrum and compute metrics
        infer_importance = args.num_importance if args.infer_fine else 0
        ssim_value_i, psnr_value_i, lpips_value_i, mse_value_i = log_view(
            global_step=idx,
            args=args,
            model=graf_model,
            ray_sampler=tmp_ray_sampler,
            gt_spectrum=gt_spectrum,
            prefix="test/",
            out_folder=spectrums_dir,
            ret_alpha=infer_importance > 0,
            single_net=args.single_net,
            compute_metrics=True,
            loss_lpips_func=loss_lpips_t,
            num_importance_override=infer_importance,
            save_plot=(idx in plot_indices),
            plots_dir=plots_dir,
            sample_name=sample_name,
        )

        ssim_list.append(ssim_value_i)
        psnr_list.append(psnr_value_i)
        lpips_list.append(lpips_value_i)
        mse_list.append(mse_value_i)

        torch.cuda.empty_cache()

    # --- Compute summary statistics ---
    def compute_stats(values):
        arr = np.array(values)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p50": float(np.percentile(arr, 50)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
            "count": len(arr),
        }

    summary = {
        "psnr": compute_stats(psnr_list),
        "ssim": compute_stats(ssim_list),
        "lpips": compute_stats(lpips_list),
        "mse": compute_stats(mse_list),
    }

    print(
        f"\n  PSNR:  {summary['psnr']['mean']:.2f} +/- {summary['psnr']['std']:.2f}  "
        f"(p50={summary['psnr']['p50']:.2f}, p95={summary['psnr']['p95']:.2f})"
    )
    print(f"  SSIM:  {summary['ssim']['mean']:.4f} +/- {summary['ssim']['std']:.4f}")
    print(f"  LPIPS: {summary['lpips']['mean']:.4f} +/- {summary['lpips']['std']:.4f}")
    print(f"  MSE:   {summary['mse']['mean']:.6f} +/- {summary['mse']['std']:.6f}")

    # --- Save results ---
    summary_path = os.path.join(metrics_dir, 'summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"  Summary saved to {summary_path}")

    metric_csv_path = os.path.join(metrics_dir, 'metrics.csv')
    with open(metric_csv_path, 'w') as f:
        f.write('psnr,ssim,lpips,mse\n')
        for psnr_i, ssim_i, lpips_i, mse_i in zip(psnr_list, ssim_list, lpips_list, mse_list):
            f.write(f'{psnr_i},{ssim_i},{lpips_i},{mse_i}\n')
    print(f"  Per-sample metrics saved to {metric_csv_path}")

    neighbor_path = os.path.join(metrics_dir, 'neighbor_map_inference.json')
    with open(neighbor_path, 'w') as f:
        json.dump(neighbor_records, f, indent=4)
    print(f"  Neighbor map saved to {neighbor_path}")


if __name__ == '__main__':
    default_config = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "configs",
        "exp1.yaml",
    )
    args = config.parse_args(default_config)
    args.mode = "test"
    torch.cuda.set_device(args.gpu)
    test(args)
