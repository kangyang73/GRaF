import torch
from collections import OrderedDict
from model.ray_render import render_rays

# Keys shared across all rays (not chunked by ray index)
_SHARED_KEYS = {
    "query_info",
    "dist_range",
    "src_spectra",
    "src_infos",
    "src_valid_mask",
    "src_neighbor_paths",
}



def render_single_view(
    ray_sampler,
    ray_batch,
    model,
    chunk_size,
    num_samples,
    inv_uniform=False,
    num_importance=0,
    det=False,
    featmaps=None,
    ret_alpha=False,
    single_net=False,
):
    """Render a full spectrum image by processing rays in chunks.

    Splits all rays into batches of chunk_size to fit in GPU memory,
    renders each chunk, then concatenates and reshapes to (n_elevation, n_azimuth, C).
    """
    all_ret = OrderedDict([
        ("outputs_coarse", OrderedDict()),
        ("outputs_fine", OrderedDict()),
    ])
    num_rays = ray_batch["ray_o"].shape[0]

    for i in range(0, num_rays, chunk_size):
        # Split ray_batch: per-ray fields are sliced, shared fields are passed whole
        chunk = OrderedDict()
        for k in ray_batch:
            if k in _SHARED_KEYS:
                chunk[k] = ray_batch[k]
            elif ray_batch[k] is not None:
                chunk[k] = ray_batch[k][i:i + chunk_size]
            else:
                chunk[k] = None

        ret = render_rays(
            chunk,
            model,
            featmaps,
            num_samples=num_samples,
            inv_uniform=inv_uniform,
            num_importance=num_importance,
            det=det,
            ret_alpha=ret_alpha,
            single_net=single_net,
        )

        # Initialize output lists on first chunk
        if i == 0:
            for k in ret["outputs_coarse"]:
                if ret["outputs_coarse"][k] is not None:
                    all_ret["outputs_coarse"][k] = []
            if ret["outputs_fine"] is None:
                all_ret["outputs_fine"] = None
            else:
                for k in ret["outputs_fine"]:
                    if ret["outputs_fine"][k] is not None:
                        all_ret["outputs_fine"][k] = []

        # Collect chunk results (move to CPU to save GPU memory)
        for k in ret["outputs_coarse"]:
            if ret["outputs_coarse"][k] is not None:
                all_ret["outputs_coarse"][k].append(ret["outputs_coarse"][k].cpu())

        if ret["outputs_fine"] is not None:
            for k in ret["outputs_fine"]:
                if ret["outputs_fine"][k] is not None:
                    all_ret["outputs_fine"][k].append(ret["outputs_fine"][k].cpu())

        del ret, chunk
        torch.cuda.empty_cache()

    # Concatenate chunks and reshape to spectrum image dimensions
    for k in all_ret["outputs_coarse"]:
        tmp = torch.cat(all_ret["outputs_coarse"][k], dim=0).reshape(
            ray_sampler.n_elevation, ray_sampler.n_azimuth, -1,
        )
        all_ret["outputs_coarse"][k] = tmp

    if all_ret["outputs_fine"] is not None:
        for k in all_ret["outputs_fine"]:
            tmp = torch.cat(all_ret["outputs_fine"][k], dim=0).reshape(
                ray_sampler.n_elevation, ray_sampler.n_azimuth, -1,
            )
            all_ret["outputs_fine"][k] = tmp

    return all_ret
