import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fourier_encode(inputs, num_freqs, max_freq_log2):
    """Fourier positional encoding: [input, sin(2^k * input), cos(2^k * input)].
    Output dim = input_dim + input_dim * 2 * num_freqs.
    """
    freq_bands = 2.0 ** torch.linspace(0.0, max_freq_log2, steps=num_freqs, device=inputs.device)
    encoded = [inputs]
    for freq in freq_bands:
        encoded.append(torch.sin(inputs * freq))
        encoded.append(torch.cos(inputs * freq))
    return torch.cat(encoded, dim=-1)


class FeedForward(nn.Module):
    def __init__(self, dim, hid_dim, dp_rate):
        super(FeedForward, self).__init__()
        self.fc1 = nn.Linear(dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, dim)
        self.dropout = nn.Dropout(dp_rate)
        self.activ = nn.ReLU()

    def forward(self, hidden):
        hidden = self.dropout(self.activ(self.fc1(hidden)))
        hidden = self.dropout(self.fc2(hidden))
        return hidden


class Attention2D(nn.Module):
    """Cross-attention: aggregates source neighbor features for each query point."""

    def __init__(self, dim, dp_rate):
        super(Attention2D, self).__init__()
        self.query_fc = nn.Linear(dim, dim, bias=False)
        self.key_fc = nn.Linear(dim, dim, bias=False)
        self.value_fc = nn.Linear(dim, dim, bias=False)

        self.pos_fc = nn.Sequential(
            nn.Linear(4, dim // 8),
            nn.ReLU(),
            nn.Linear(dim // 8, dim),
        )
        self.attn_fc = nn.Sequential(
            nn.Linear(dim, dim // 8),
            nn.ReLU(),
            nn.Linear(dim // 8, dim),
        )
        self.out_fc = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dp_rate)

    def forward(self, query, key, pos, mask=None):
        query = self.query_fc(query)
        value = self.value_fc(key)
        key = self.key_fc(key)
        pos_enc = self.pos_fc(pos)

        attn = key - query[:, :, None, :] + pos_enc
        attn = self.attn_fc(attn)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(attn, dim=-2)
        attn = self.dropout(attn)

        out = ((value + pos_enc) * attn).sum(dim=2)
        out = self.dropout(self.out_fc(out))
        return out


class Transformer2D(nn.Module):
    """Cross-attention transformer block."""

    def __init__(
        self,
        dim,
        ff_hid_dim,
        ff_dp_rate,
        attn_dp_rate,
    ):
        super(Transformer2D, self).__init__()
        self.attn_norm = nn.LayerNorm(dim, eps=1e-6)
        self.ff_norm = nn.LayerNorm(dim, eps=1e-6)
        self.ff = FeedForward(dim, ff_hid_dim, ff_dp_rate)
        self.attn = Attention2D(dim, attn_dp_rate)

    def forward(self, query, key, pos, mask=None):
        residual = query
        out = self.attn(self.attn_norm(query), key, pos, mask)
        out = out + residual

        residual = out
        out = self.ff(self.ff_norm(out))
        out = out + residual
        return out


class Attention(nn.Module):
    """Multi-head self-attention."""

    def __init__(
        self,
        dim,
        n_heads,
        dp_rate,
        attn_mode="qk",
        pos_dim=None,
    ):
        super(Attention, self).__init__()

        if attn_mode in ["qk", "gate"]:
            self.query_fc = nn.Linear(dim, dim, bias=False)
            self.key_fc = nn.Linear(dim, dim, bias=False)

        if attn_mode in ["pos", "gate"]:
            self.pos_fc = nn.Sequential(
                nn.Linear(pos_dim, pos_dim),
                nn.ReLU(),
                nn.Linear(pos_dim, dim // 8),
            )
            self.head_fc = nn.Linear(dim // 8, n_heads)

        if attn_mode == "gate":
            self.gate = nn.Parameter(torch.ones(n_heads))

        self.value_fc = nn.Linear(dim, dim, bias=False)
        self.out_fc = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dp_rate)
        self.n_heads = n_heads
        self.attn_mode = attn_mode

    def forward(self, hidden, pos=None, ret_attn=False):
        batch, seq_len, dim = hidden.shape
        head_dim = dim // self.n_heads

        if self.attn_mode in ["qk", "gate"]:
            query = self.query_fc(hidden).view(
                batch, seq_len, self.n_heads, head_dim,
            ).permute(0, 2, 1, 3)
            key = self.key_fc(hidden).view(
                batch, seq_len, self.n_heads, head_dim,
            ).permute(0, 2, 1, 3)

        value = self.value_fc(hidden).view(
            batch, seq_len, self.n_heads, head_dim,
        ).permute(0, 2, 1, 3)

        if self.attn_mode in ["qk", "gate"]:
            attn = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(head_dim)
            attn = torch.softmax(attn, dim=-1)
        elif self.attn_mode == "pos":
            pos_feat = self.pos_fc(pos)
            attn = self.head_fc(
                pos_feat[:, :, None, :] - pos_feat[:, None, :, :],
            ).permute(0, 3, 1, 2)
            attn = torch.softmax(attn, dim=-1)

        if self.attn_mode == "gate":
            pos_feat = self.pos_fc(pos)
            pos_attn = self.head_fc(
                pos_feat[:, :, None, :] - pos_feat[:, None, :, :],
            ).permute(0, 3, 1, 2)
            pos_attn = torch.softmax(pos_attn, dim=-1)
            gate_weight = self.gate.view(1, -1, 1, 1)
            attn = (
                (1.0 - torch.sigmoid(gate_weight)) * attn
                + torch.sigmoid(gate_weight) * pos_attn
            )
            attn /= attn.sum(dim=-1).unsqueeze(-1)

        attn_weights = attn
        attn = self.dropout(attn)
        out = torch.matmul(attn, value).permute(0, 2, 1, 3).contiguous()
        out = out.view(batch, seq_len, -1)
        out = self.dropout(self.out_fc(out))

        if ret_attn:
            return out, attn_weights
        else:
            return out


class Transformer(nn.Module):
    """Self-attention transformer block."""

    def __init__(
        self,
        dim,
        ff_hid_dim,
        ff_dp_rate,
        n_heads,
        attn_dp_rate,
        attn_mode="qk",
        pos_dim=None,
    ):
        super(Transformer, self).__init__()
        self.attn_norm = nn.LayerNorm(dim, eps=1e-6)
        self.ff_norm = nn.LayerNorm(dim, eps=1e-6)
        self.ff = FeedForward(dim, ff_hid_dim, ff_dp_rate)
        self.attn = Attention(dim, n_heads, attn_dp_rate, attn_mode, pos_dim)

    def forward(self, hidden, pos=None, ret_attn=False):
        residual = hidden
        hidden = self.attn(self.attn_norm(hidden), pos, ret_attn)
        if ret_attn:
            hidden, attn_weights = hidden
        hidden = hidden + residual

        residual = hidden
        hidden = self.ff(self.ff_norm(hidden))
        hidden = hidden + residual

        if ret_attn:
            return hidden, attn_weights.mean(dim=1)[:, 0]
        else:
            return hidden


class FeatureRefiner(nn.Module):
    """Refines source feature maps while preserving spatial dimensions."""

    def __init__(self, in_feat_ch, out_ch):
        super(FeatureRefiner, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_feat_ch, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, feat_map):
        return self.net(feat_map)


class GRAF(nn.Module):
    def __init__(
        self,
        args,
        in_feat_ch=32,
        posenc_dim=3,
        viewenc_dim=3,
        txenc_dim=3,
        ret_alpha=False,
    ):
        super(GRAF, self).__init__()

        self.feature_refiner = FeatureRefiner(in_feat_ch, args.netwidth)

        self.view_selftrans = nn.ModuleList([])
        self.view_crosstrans = nn.ModuleList([])
        self.query_fcs = nn.ModuleList([])

        for layer_idx in range(args.trans_depth):
            self.view_crosstrans.append(Transformer2D(
                dim=args.netwidth,
                ff_hid_dim=int(args.netwidth * 4),
                ff_dp_rate=args.ff_dp_rate,
                attn_dp_rate=args.attn_dp_rate,
            ))

            self.view_selftrans.append(Transformer(
                dim=args.netwidth,
                ff_hid_dim=int(args.netwidth * 4),
                n_heads=args.num_heads,
                ff_dp_rate=args.ff_dp_rate,
                attn_dp_rate=args.attn_dp_rate,
            ))

            if layer_idx % 2 == 0:
                query_fc = nn.Sequential(
                    nn.Linear(
                        args.netwidth + posenc_dim + viewenc_dim + txenc_dim,
                        args.netwidth,
                    ),
                    nn.ReLU(),
                    nn.Linear(args.netwidth, args.netwidth),
                )
            else:
                query_fc = nn.Identity()
            self.query_fcs.append(query_fc)

        self.posenc_dim = posenc_dim
        self.viewenc_dim = viewenc_dim
        self.txenc_dim = txenc_dim
        self.ret_alpha = ret_alpha
        self.az_start = args.azimuth_start
        self.az_end = args.azimuth_end
        self.el_start = args.elevation_start
        self.el_end = args.elevation_end
        self.norm = nn.LayerNorm(args.netwidth)
        self.spectrum_fc = nn.Linear(args.netwidth, 1)

        self.num_freqs = args.num_freqs
        self.max_freq_log2 = args.max_freq_log2

    @staticmethod
    def pts_to_grid(pts, gw_rot, az_start, az_end, el_start, el_end):
        """Convert 3D points to spectrum image grid coordinates in [-1, 1]."""
        az_start_r = az_start / 180 * np.pi
        az_end_r = az_end / 180 * np.pi
        el_start_r = el_start / 180 * np.pi
        el_end_r = el_end / 180 * np.pi

        # World -> local frame (row-vector convention: pts @ R)
        dirs = pts.reshape(-1, 3) @ gw_rot
        dirs = dirs / (torch.norm(dirs, dim=-1, keepdim=True) + 1e-8)
        dirs = dirs.reshape(pts.shape)

        azimuth = torch.atan2(dirs[..., 1], dirs[..., 0])
        elevation = torch.asin(dirs[..., 2].clamp(-1, 1))

        azimuth = azimuth % (2 * np.pi)
        if az_end_r > az_start_r + np.pi:
            azimuth = torch.where(
                azimuth < az_start_r, azimuth + 2 * np.pi, azimuth,
            )
            azimuth = azimuth.clamp(az_start_r, az_end_r)

        grid_x = 2.0 * (azimuth - az_start_r) / (az_end_r - az_start_r) - 1.0
        grid_y = 2.0 * (elevation - el_start_r) / (el_end_r - el_start_r) - 1.0

        grid_x = grid_x.clamp(-1, 1)
        grid_y = grid_y.clamp(-1, 1)

        return torch.stack([grid_x, grid_y], dim=-1)

    def forward(self, spectrum_feat, ray_diff, mask, pts, ray_d, tx_o, gw_rot):
        # --- Encode inputs ---
        viewdirs = ray_d / torch.norm(ray_d, dim=-1, keepdim=True)
        viewdirs_enc = fourier_encode(viewdirs.reshape(-1, 3).float(), self.num_freqs, self.max_freq_log2)
        tx_o_enc = fourier_encode(tx_o.reshape(-1, 3).float(), self.num_freqs, self.max_freq_log2)

        pts_enc = fourier_encode(pts.reshape(-1, pts.shape[-1]).float(), self.num_freqs, self.max_freq_log2)
        pts_enc = pts_enc.reshape(list(pts.shape[:-1]) + [pts_enc.shape[-1]])

        # Expand per-ray encodings to per-sample: (num_rays, dim) -> (num_rays, num_samples, dim)
        viewdirs_expanded = viewdirs_enc[:, None].expand(pts_enc.shape)
        tx_o_expanded = tx_o_enc[:, None].expand(pts_enc.shape)

        input_pts, input_views, input_tx = torch.split(
            torch.cat([pts_enc, viewdirs_expanded, tx_o_expanded], dim=-1),
            [self.posenc_dim, self.viewenc_dim, self.txenc_dim],
            dim=-1,
        )

        # --- Sample per-point features from source neighbors ---
        feat_maps = self.feature_refiner(spectrum_feat)
        num_views = feat_maps.shape[0]

        # Project 3D points to spectrum image coordinates via angular mapping
        grid = self.pts_to_grid(
            pts, gw_rot,
            self.az_start, self.az_end,
            self.el_start, self.el_end,
        )
        grid_expanded = grid.unsqueeze(0).expand(num_views, -1, -1, -1)
        sampled_feat = F.grid_sample(
            feat_maps,
            grid_expanded,
            mode='bilinear',
            padding_mode='border',
            align_corners=True,
        )
        # (num_views, C, num_rays, num_samples) -> (num_rays, num_samples, num_views, C)
        src_feat = sampled_feat.permute(2, 3, 0, 1)

        # --- Initialize query via max-pool (masked for padded neighbors) ---
        src_feat_for_pool = src_feat.masked_fill(mask == 0, float('-inf'))
        query = src_feat_for_pool.max(dim=2)[0]

        # --- Alternating cross-attention + self-attention layers ---
        for layer_idx, (crosstrans, query_fc, selftrans) in enumerate(
            zip(self.view_crosstrans, self.query_fcs, self.view_selftrans),
        ):
            # Cross-attention: aggregate information from source neighbors
            query = crosstrans(query, src_feat, ray_diff, mask)

            # Inject positional encodings at even layers
            if layer_idx % 2 == 0:
                query = query_fc(torch.cat(
                    (query, input_pts, input_views, input_tx), dim=-1,
                ))

            # Self-attention: refine across sample points along each ray
            query = selftrans(query, ret_attn=self.ret_alpha)
            if self.ret_alpha:
                query, attn_weights = query

        # --- Output: mean-pool over sample points -> per-ray spectrum prediction ---
        hidden = self.norm(query)
        outputs = self.spectrum_fc(hidden.mean(dim=1))

        if self.ret_alpha:
            return torch.cat([outputs, attn_weights], dim=1)
        else:
            return outputs
