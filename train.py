import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json
import torch
import numpy as np
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.graf_model import GRAFModel
from utils.graf_utils import spec2mse, mse2psnr, cycle
from model.ray_sample import RaySamplerSingleImage
from model.ray_render import render_rays
from model.renderer import render_single_view
from configs import config
from model.dataset import SpectrumDataset, split_dataset_random
from utils.train_utils import log_view, set_seed, resolve_datadir, compute_loss


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda:{}".format(args.gpu))
    datadir = resolve_datadir(args)

    # --- Output directories ---
    out_folder = os.path.join(args.logdir, args.expname)
    model_out_folder = os.path.join(out_folder, "ckpts")
    predict_dir = os.path.join(out_folder, "predictions")
    writer_out_folder = os.path.join(out_folder, "tensorboard")

    for d in [out_folder, model_out_folder, predict_dir, writer_out_folder]:
        os.makedirs(d, exist_ok=True)

    writer = SummaryWriter(writer_out_folder)

    # Save config for reproducibility
    with open(os.path.join(out_folder, "config.yml"), "w") as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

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

    train_dataset = SpectrumDataset(args, datadir, args.mode)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        worker_init_fn=lambda w: np.random.seed(args.seed + w),
        num_workers=8,
        pin_memory=True,
        shuffle=True,
    )

    val_dataset = SpectrumDataset(args, datadir, "validation")
    val_loader = DataLoader(val_dataset, batch_size=1)
    val_loader_iterator = iter(cycle(val_loader))

    # --- Model initialization ---
    graf_model = GRAFModel(
        args,
        model_out_folder,
        load_opt=args.load_optimizer,
        load_scheduler=args.load_scheduler,
    )
    scalars_to_log = {}

    # --- Early stopping state ---
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(model_out_folder, "model_best.pth")

    # --- Neighbor tracking ---
    neighbor_records = []

    # --- Training loop ---
    global_step = graf_model.start_step + 1
    epoch = 0
    pbar = tqdm(
        total=args.num_iters,
        initial=graf_model.start_step,
        desc="Training",
    )

    while global_step < args.num_iters + 1:
        np.random.seed(args.seed + epoch)
        for train_data in train_loader:

            # Record which neighbors were used for this sample
            query_path = train_data["spectrum_path"][0]
            src_paths = train_data["src_neighbor_paths"]
            if isinstance(src_paths[0], (list, tuple)):
                src_paths = [p[0] if isinstance(p, (list, tuple)) else p for p in src_paths]
            neighbor_records.append({
                "step": global_step,
                "query": query_path,
                "neighbors": src_paths,
            })

            # Sample random rays from this spectrum
            ray_sampler = RaySamplerSingleImage(
                train_data,
                device,
                azimuth_start=args.azimuth_start,
                azimuth_end=args.azimuth_end,
                elevation_start=args.elevation_start,
                elevation_end=args.elevation_end,
                rng_seed=args.seed + global_step,
            )
            ray_batch = ray_sampler.random_sample(args.rays_per_step)

            # Extract features from source neighbor spectra
            feature_input = ray_batch["src_spectra"].squeeze(0).permute(0, 3, 1, 2)
            featmaps = graf_model.feature_net(feature_input)

            # Forward pass: coarse + fine rendering
            ret = render_rays(
                ray_batch=ray_batch,
                model=graf_model,
                featmaps=featmaps,
                num_samples=args.num_samples,
                inv_uniform=args.inv_uniform,
                num_importance=args.num_importance,
                det=args.det,
                ret_alpha=args.num_importance > 0,
                single_net=args.single_net,
            )

            # Backward pass
            graf_model.optimizer.zero_grad()
            loss, scalars_to_log = compute_loss(
                ret["outputs_coarse"],
                ray_batch,
                scalars_to_log,
            )
            if ret["outputs_fine"] is not None:
                fine_loss, scalars_to_log = compute_loss(
                    ret["outputs_fine"],
                    ray_batch,
                    scalars_to_log,
                )
                loss += fine_loss

            loss.backward()
            scalars_to_log["loss"] = loss.item()
            torch.nn.utils.clip_grad_norm_(
                list(graf_model.net_coarse.parameters()) +
                list(graf_model.feature_net.parameters()) +
                (list(graf_model.net_fine.parameters()) if graf_model.net_fine is not None else []),
                max_norm=1.0,
            )
            graf_model.optimizer.step()
            graf_model.scheduler.step()

            # --- Logging ---
            writer.add_scalar('Loss/loss', loss.item(), global_step)
            scalars_to_log["lr"] = graf_model.scheduler.get_last_lr()[0]

            if global_step % args.print_interval == 0 or global_step == graf_model.start_step + 1:
                mse_error = spec2mse(
                    ret["outputs_coarse"]["spectrum"],
                    ray_batch["spectrum"],
                ).item()
                scalars_to_log["train/coarse-loss"] = mse_error
                scalars_to_log["train/coarse-psnr-training-batch"] = mse2psnr(mse_error)

                if ret["outputs_fine"] is not None:
                    mse_error = spec2mse(
                        ret["outputs_fine"]["spectrum"],
                        ray_batch["spectrum"],
                    ).item()
                    scalars_to_log["train/fine-loss"] = mse_error
                    scalars_to_log["train/fine-psnr-training-batch"] = mse2psnr(mse_error)

                pbar.write(
                    "{} epoch: {} step: {} loss: {:.6f} lr: {:.6f} "
                    "coarse-psnr: {:.2f} fine-psnr: {:.2f}".format(
                        args.expname, epoch, global_step,
                        scalars_to_log.get("loss", 0),
                        scalars_to_log.get("lr", 0),
                        scalars_to_log.get("train/coarse-psnr-training-batch", 0),
                        scalars_to_log.get("train/fine-psnr-training-batch", 0),
                    )
                )

            # --- Save checkpoints ---
            if global_step % args.save_interval == 0:
                fpath = os.path.join(
                    model_out_folder,
                    "model_{:06d}.pth".format(global_step),
                )
                graf_model.save_model(fpath)
                existing = sorted([
                    f for f in os.listdir(model_out_folder)
                    if f.startswith("model_") and f != "model_best.pth"
                ])
                for old in existing[:-3]:
                    os.remove(os.path.join(model_out_folder, old))

            # --- Visualization: render full spectrum for val and train samples ---
            if global_step % args.vis_interval == 0:
                # Render a validation sample
                val_data = next(val_loader_iterator)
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
                log_view(
                    global_step,
                    args,
                    graf_model,
                    tmp_ray_sampler,
                    gt_spectrum,
                    prefix="val/",
                    out_folder=predict_dir,
                    ret_alpha=args.num_importance > 0,
                    single_net=args.single_net,
                )

                torch.cuda.empty_cache()

                # Render the current training sample
                tmp_ray_train_sampler = RaySamplerSingleImage(
                    train_data,
                    device,
                    azimuth_start=args.azimuth_start,
                    azimuth_end=args.azimuth_end,
                    elevation_start=args.elevation_start,
                    elevation_end=args.elevation_end,
                    rng_seed=args.seed,
                )
                gt_spectrum = tmp_ray_train_sampler.spectrum.reshape(
                    tmp_ray_train_sampler.n_elevation, tmp_ray_train_sampler.n_azimuth, 1,
                )
                log_view(
                    global_step,
                    args,
                    graf_model,
                    tmp_ray_train_sampler,
                    gt_spectrum,
                    prefix="train/",
                    out_folder=predict_dir,
                    ret_alpha=args.num_importance > 0,
                    single_net=args.single_net,
                )

            # --- Validation + early stopping ---
            if args.early_stop and global_step % args.val_interval == 0 and global_step > args.num_iters // 2:
                graf_model.switch_to_eval()
                val_losses = []
                with torch.no_grad():
                    for vi, vdata in enumerate(val_loader):
                        if vi >= 20:
                            break
                        vsampler = RaySamplerSingleImage(
                            vdata,
                            device,
                            azimuth_start=args.azimuth_start,
                            azimuth_end=args.azimuth_end,
                            elevation_start=args.elevation_start,
                            elevation_end=args.elevation_end,
                            rng_seed=args.seed,
                        )
                        vbatch = vsampler.get_all()
                        if graf_model.feature_net is not None:
                            vfeat = graf_model.feature_net(
                                vbatch["src_spectra"].squeeze(0)
                                .permute(0, 3, 1, 2)
                            )
                        else:
                            vfeat = [None, None]
                        vret = render_single_view(
                            ray_sampler=vsampler,
                            ray_batch=vbatch,
                            model=graf_model,
                            chunk_size=args.chunk_size,
                            num_samples=args.num_samples,
                            inv_uniform=args.inv_uniform,
                            det=True,
                            num_importance=args.num_importance,
                            featmaps=vfeat,
                            ret_alpha=args.num_importance > 0,
                            single_net=args.single_net,
                        )
                        vpred = (
                            vret["outputs_fine"]["spectrum"]
                            if vret["outputs_fine"] is not None
                            else vret["outputs_coarse"]["spectrum"]
                        )
                        vpred = vpred.detach().cpu()
                        vgt = vsampler.spectrum.reshape(vsampler.n_elevation, vsampler.n_azimuth, 1)
                        val_losses.append(spec2mse(vpred, vgt).item())

                val_loss = np.mean(val_losses)
                val_psnr = mse2psnr(val_loss)
                writer.add_scalar('Loss/val_loss', val_loss, global_step)
                writer.add_scalar('PSNR/val_psnr', val_psnr, global_step)
                pbar.write(
                    "  [VAL] step: {} val_loss: {:.6f} val_psnr: {:.2f} "
                    "best: {:.6f} patience: {}/{}".format(
                        global_step, val_loss, val_psnr,
                        best_val_loss, patience_counter, args.early_stop_patience,
                    )
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    graf_model.save_model(best_model_path)
                else:
                    patience_counter += 1

                if patience_counter >= args.early_stop_patience:
                    pbar.write(
                        "  [EARLY STOP] No improvement for {} validations. Stopping.".format(
                            args.early_stop_patience,
                        )
                    )
                    graf_model.switch_to_train()
                    break

                graf_model.switch_to_train()
                torch.cuda.empty_cache()

            pbar.update(1)
            pbar.set_postfix_str("loss={:.6f}".format(loss.item()))
            global_step += 1
            if global_step > args.num_iters:
                break

        epoch += 1
        if args.early_stop and patience_counter >= args.early_stop_patience:
            break

    pbar.close()

    # Save final model as model_best.pth if early stopping is disabled
    if not args.early_stop:
        graf_model.save_model(best_model_path)

    # Save neighbor records
    neighbor_path = os.path.join(out_folder, "neighbor_map_train.json")
    with open(neighbor_path, "w") as f:
        json.dump(neighbor_records, f, indent=4)


if __name__ == '__main__':
    default_config = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "configs",
        "exp1.yaml",
    )
    args = config.parse_args(default_config)
    args.mode = "train"
    torch.cuda.set_device(args.gpu)
    train(args)
