import os
import random
import torch
import numpy as np
import skimage.metrics

from utils.graf_utils import spec2mse, tensor_HWC2CHW, spec2psnr
from model.renderer import render_single_view
from utils.data_painter import paint_spectrum_compare


def compute_loss(outputs, ray_batch, scalars_to_log):
    pred_spectrum = outputs["spectrum"]
    pred_mask = outputs["mask"].float() if "mask" in outputs else None
    gt_spectrum = ray_batch["spectrum"]
    loss = spec2mse(pred_spectrum, gt_spectrum, pred_mask)
    return loss, scalars_to_log


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_datadir(args):
    dataset = args.dataset
    if ',' in dataset:
        datadir = [
            os.path.join(args.datadir, d.strip())
            for d in dataset.split(',')
        ]
    else:
        datadir = os.path.join(args.datadir, dataset)
    return datadir


@torch.no_grad()
def log_view(
    global_step,
    args,
    model,
    ray_sampler,
    gt_spectrum,
    prefix="",
    out_folder="",
    ret_alpha=False,
    single_net=True,
    compute_metrics=False,
    loss_lpips_func=None,
    num_importance_override=None,
    save_plot=True,
    plots_dir=None,
    sample_name=None,
):
    model.switch_to_eval()
    with torch.no_grad():
        ray_batch = ray_sampler.get_all()
        if model.feature_net is not None:
            featmaps = model.feature_net(
                ray_batch["src_spectra"]
                .squeeze(0)
                .permute(0, 3, 1, 2)
            )
        else:
            featmaps = [None, None]

        ret = render_single_view(
            ray_sampler=ray_sampler,
            ray_batch=ray_batch,
            model=model,
            chunk_size=args.chunk_size,
            num_samples=args.num_samples,
            inv_uniform=args.inv_uniform,
            det=True,
            num_importance=num_importance_override if num_importance_override is not None else args.num_importance,
            featmaps=featmaps,
            ret_alpha=ret_alpha,
            single_net=single_net,
        )

    pred_spectrum = tensor_HWC2CHW(
        ret["outputs_coarse"]["spectrum"].detach().cpu(),
    )
    if ret["outputs_fine"] is not None:
        pred_spectrum = tensor_HWC2CHW(
            ret["outputs_fine"]["spectrum"].detach().cpu(),
        )

    gt_spectrum_np = tensor_HWC2CHW(gt_spectrum)[0].numpy()
    pred_spectrum_np = pred_spectrum[0].numpy()

    # Save comparison plot (GT vs pred side-by-side)
    if save_plot:
        plot_folder = plots_dir if plots_dir else out_folder
        tag = sample_name if sample_name else str(global_step)
        if compute_metrics:
            filename = os.path.join(plot_folder, f'{tag}.png')
        else:
            filename = os.path.join(
                plot_folder,
                prefix[:-1] + f"_{tag}.png",
            )
        paint_spectrum_compare(pred_spectrum_np, gt_spectrum_np, filename)

    pred_spectrum_tensor = (
        ret["outputs_fine"]["spectrum"]
        if ret["outputs_fine"] is not None
        else ret["outputs_coarse"]["spectrum"]
    )

    if compute_metrics:
        pred_metric = pred_spectrum_tensor.detach().cpu().squeeze().numpy()
        gt_metric = gt_spectrum.squeeze().numpy()

        # Save pred and gt together in one file
        tag = sample_name if sample_name else str(global_step)
        np.savez_compressed(
            os.path.join(out_folder, f'{tag}.npz'),
            pred=pred_metric,
            gt=gt_metric,
        )

        ssim_value = skimage.metrics.structural_similarity(
            pred_metric, gt_metric, data_range=1,
        )
        psnr_value = skimage.metrics.peak_signal_noise_ratio(
            pred_metric, gt_metric, data_range=1,
        )

        pred_tensor = torch.tensor(pred_metric).unsqueeze(0).unsqueeze(0).float()
        gt_tensor = torch.tensor(gt_metric).unsqueeze(0).unsqueeze(0).float()
        lpips_value = loss_lpips_func(pred_tensor, gt_tensor).item()

        mse_value = np.mean((pred_metric - gt_metric) ** 2)

        return ssim_value, psnr_value, lpips_value, mse_value
    else:
        psnr_curr = spec2psnr(
            pred_spectrum_tensor.detach().cpu().squeeze(-1),
            gt_spectrum.squeeze(-1),
        )
        model.switch_to_train()
        return None
