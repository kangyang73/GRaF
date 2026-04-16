import torch


def compute_angle(xyz, query_info, src_infos):
    """Compute angular difference between query Tx and source Tx directions
    at each 3D sample point. Returns a 4D encoding: [diff_direction(3), cos_similarity(1)].
    """
    original_shape = xyz.shape[:2]
    xyz = xyz.reshape(-1, 3)

    # Extract Tx positions from packed info
    src_tx_mat = src_infos[:, 18:34].reshape(-1, 4, 4)
    num_views = len(src_tx_mat)
    query_tx_mat = query_info[18:34].reshape(-1, 4, 4).repeat(num_views, 1, 1)

    # Normalized direction from each point to query Tx
    dir_to_query_tx = query_tx_mat[:, :3, 3].unsqueeze(1) - xyz.unsqueeze(0)
    dir_to_query_tx /= torch.norm(dir_to_query_tx, dim=-1, keepdim=True) + 1e-6

    # Normalized direction from each point to each source Tx
    dir_to_src_tx = src_tx_mat[:, :3, 3].unsqueeze(1) - xyz.unsqueeze(0)
    dir_to_src_tx /= torch.norm(dir_to_src_tx, dim=-1, keepdim=True) + 1e-6

    # Encode: normalized direction difference + cosine similarity
    ray_diff = dir_to_query_tx - dir_to_src_tx
    ray_diff_norm = torch.norm(ray_diff, dim=-1, keepdim=True)
    ray_diff_direction = ray_diff / torch.clamp(ray_diff_norm, min=1e-6)
    ray_diff_dot = torch.sum(dir_to_query_tx * dir_to_src_tx, dim=-1, keepdim=True)

    # Output: (num_views, num_rays, num_samples, 4)
    ray_diff = torch.cat([ray_diff_direction, ray_diff_dot], dim=-1)
    ray_diff = ray_diff.reshape((num_views,) + original_shape + (4,))

    return ray_diff


def compute_projections(
    xyz,
    query_info,
    src_spectra,
    src_infos,
    featmaps,
    src_valid_mask=None,
):
    """Prepare inputs for GRAF: source features, angular encoding, and validity mask."""
    src_spectra = src_spectra.squeeze(0)
    src_infos = src_infos.squeeze(0)
    query_info = query_info.squeeze(0)

    spectrum_feat_sampled = featmaps

    # Angular encoding: (num_views, num_rays, num_samples, 4) -> (num_rays, num_samples, num_views, 4)
    ray_diff = compute_angle(xyz, query_info, src_infos)
    ray_diff = ray_diff.permute(1, 2, 0, 3)

    # Validity mask: marks which source neighbors are real vs padded
    num_views = src_spectra.size()[0]
    mask_size = xyz.size()[:2] + (num_views, 1)
    if src_valid_mask is not None:
        mask = src_valid_mask.squeeze(0).reshape(
            1, 1, num_views, 1,
        ).expand(mask_size)
    else:
        mask = torch.ones(mask_size, device=xyz.device)

    return spectrum_feat_sampled, ray_diff, mask


def sample_pdf(bins, weights, num_samples, det=False):
    """Importance sampling: draw samples from a piecewise-constant PDF defined by weights."""
    M = weights.shape[1]
    weights += 1e-5
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, 0:1]), cdf], dim=-1)

    if det:
        u = torch.linspace(0.0, 1.0, num_samples, device=bins.device)
        u = u.unsqueeze(0).repeat(bins.shape[0], 1)
    else:
        u = torch.rand(bins.shape[0], num_samples, device=bins.device)

    # Find bin indices for each sample
    above_inds = torch.zeros_like(u, dtype=torch.long)
    for i in range(M):
        above_inds += (u >= cdf[:, i:i + 1]).long()

    below_inds = torch.clamp(above_inds - 1, min=0)
    inds_g = torch.stack((below_inds, above_inds), dim=2)

    cdf = cdf.unsqueeze(1).repeat(1, num_samples, 1)
    cdf_g = torch.gather(input=cdf, dim=-1, index=inds_g)

    bins = bins.unsqueeze(1).repeat(1, num_samples, 1)
    bins_g = torch.gather(input=bins, dim=-1, index=inds_g)

    # Linear interpolation within each bin
    denom = cdf_g[:, :, 1] - cdf_g[:, :, 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t = (u - cdf_g[:, :, 0]) / denom

    samples = bins_g[:, :, 0] + t * (bins_g[:, :, 1] - bins_g[:, :, 0])
    return samples


def sample_along_ray(
    ray_o,
    ray_d,
    dist_range,
    num_samples,
    inv_uniform=False,
    det=False,
):
    """Sample 3D points along rays between near and far planes."""
    near_dist = dist_range[0, 0]
    far_dist = dist_range[0, 1]
    assert near_dist > 0 and far_dist > 0 and far_dist > near_dist

    near = near_dist * torch.ones_like(ray_d[..., 0])
    far = far_dist * torch.ones_like(ray_d[..., 0])

    # Generate sample distances (inverse-uniform samples more densely near the gateway)
    if inv_uniform:
        start = 1.0 / near
        step = (1.0 / far - start) / (num_samples - 1)
        inv_z_vals = torch.stack(
            [start + i * step for i in range(num_samples)], dim=1,
        )
        z_vals = 1.0 / inv_z_vals
    else:
        start = near
        step = (far - near) / (num_samples - 1)
        z_vals = torch.stack(
            [start + i * step for i in range(num_samples)], dim=1,
        )

    # Add random jitter during training for better coverage
    if not det:
        mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
        lower = torch.cat([z_vals[:, 0:1], mids], dim=-1)
        t_rand = torch.rand_like(z_vals)
        z_vals = lower + (upper - lower) * t_rand

    # Compute 3D points: pts = origin + distance * direction
    ray_d = ray_d.unsqueeze(1).repeat(1, num_samples, 1)
    ray_o = ray_o.unsqueeze(1).repeat(1, num_samples, 1)
    pts = z_vals.unsqueeze(2) * ray_d + ray_o
    return pts, z_vals


def sample_fine_pts(
    inv_uniform,
    num_importance,
    det,
    num_samples,
    ray_batch,
    weights,
    z_vals,
):
    """Generate importance-sampled points using coarse attention weights."""
    if inv_uniform:
        inv_z_vals = 1.0 / z_vals
        inv_z_vals_mid = 0.5 * (inv_z_vals[:, 1:] + inv_z_vals[:, :-1])
        weights = weights[:, 1:-1]
        inv_z_vals = sample_pdf(
            bins=torch.flip(inv_z_vals_mid, dims=[1]),
            weights=torch.flip(weights, dims=[1]),
            num_samples=num_importance,
            det=det,
        )
        z_samples = 1.0 / inv_z_vals
    else:
        z_vals_mid = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
        weights = weights[:, 1:-1]
        z_samples = sample_pdf(
            bins=z_vals_mid,
            weights=weights,
            num_samples=num_importance,
            det=det,
        )

    # Merge coarse and fine samples, sort by distance
    z_vals = torch.cat((z_vals, z_samples), dim=-1)
    z_vals, _ = torch.sort(z_vals, dim=-1)
    num_total_samples = num_samples + num_importance

    viewdirs = ray_batch["ray_d"].unsqueeze(1).repeat(1, num_total_samples, 1)
    ray_o = ray_batch["ray_o"].unsqueeze(1).repeat(1, num_total_samples, 1)
    pts = z_vals.unsqueeze(2) * viewdirs + ray_o
    return pts, z_vals


def render_rays(
    ray_batch,
    model,
    featmaps,
    num_samples,
    inv_uniform=False,
    num_importance=0,
    det=False,
    ret_alpha=False,
    single_net=True,
):
    """Main rendering function: coarse pass + optional fine pass."""
    ret = {"outputs_coarse": None, "outputs_fine": None}
    ray_o = ray_batch["ray_o"]
    ray_d = ray_batch["ray_d"]
    tx_o = ray_batch["tx_o"]

    # --- Coarse pass: uniform samples along rays ---
    pts, z_vals = sample_along_ray(
        ray_o=ray_o,
        ray_d=ray_d,
        dist_range=ray_batch["dist_range"],
        num_samples=num_samples,
        inv_uniform=inv_uniform,
        det=det,
    )

    num_rays, num_samples = pts.shape[:2]

    spectrum_feat, ray_diff, mask = compute_projections(
        pts,
        ray_batch["query_info"],
        ray_batch["src_spectra"],
        ray_batch["src_infos"],
        featmaps=featmaps[0],
        src_valid_mask=ray_batch.get("src_valid_mask", None),
    )

    # Gateway rotation for angular projection (world -> local frame)
    gw_rot = ray_batch["query_info"].squeeze(0)[18:34].reshape(4, 4)[:3, :3]

    spectrum = model.net_coarse(
        spectrum_feat, ray_diff, mask, pts, ray_d, tx_o, gw_rot,
    )

    # Split output into spectrum prediction and attention weights
    if ret_alpha:
        spectrum, weights = spectrum[:, 0:1], spectrum[:, 1:]
        dist_map = torch.sum(weights * z_vals, dim=-1)
    else:
        weights = None
        dist_map = None
    ret["outputs_coarse"] = {
        "spectrum": spectrum,
        "weights": weights,
        "dist": dist_map,
    }

    # --- Fine pass: importance-sampled points guided by coarse weights ---
    if num_importance > 0:
        weights = ret["outputs_coarse"]["weights"].clone().detach()
        pts, z_vals = sample_fine_pts(
            inv_uniform, num_importance, det, num_samples, ray_batch, weights, z_vals,
        )

        spectrum_feat_sampled, ray_diff, mask = compute_projections(
            pts,
            ray_batch["query_info"],
            ray_batch["src_spectra"],
            ray_batch["src_infos"],
            featmaps=featmaps[1],
            src_valid_mask=ray_batch.get("src_valid_mask", None),
        )

        if single_net:
            spectrum = model.net_coarse(
                spectrum_feat_sampled, ray_diff, mask, pts, ray_d, tx_o, gw_rot,
            )
        else:
            spectrum = model.net_fine(
                spectrum_feat_sampled, ray_diff, mask, pts, ray_d, tx_o, gw_rot,
            )

        spectrum, weights = spectrum[:, 0:1], spectrum[:, 1:]
        dist_map = torch.sum(weights * z_vals, dim=-1)
        ret["outputs_fine"] = {
            "spectrum": spectrum,
            "weights": weights,
            "dist": dist_map,
        }

    return ret
