import numpy as np
import torch


def parse_packed_info(params):
    """Unpack [n_elevation, n_azimuth, rx_info(4x4), tx_info(4x4)] from a 34-element packed vector."""
    n_elevation = params[:, 0]
    n_azimuth = params[:, 1]
    rx_info = params[:, 2:18].reshape((-1, 4, 4))   # gateway info
    tx_info = params[:, 18:34].reshape((-1, 4, 4))   # transmitter info
    return n_azimuth, n_elevation, rx_info, tx_info


class RaySamplerSingleImage(object):
    """Generates and samples rays from the gateway for one spectrum image.

    Each pixel in the spectrum image corresponds to one ray direction
    (azimuth, elevation) from the gateway (Rx). This class creates all rays
    and supports random subsampling for training or full retrieval for rendering.
    """

    def __init__(
        self,
        data,
        device,
        azimuth_start=1.0,
        azimuth_end=360.0,
        elevation_start=1.0,
        elevation_end=90.0,
        rng_seed=5940,
    ):
        super().__init__()

        self.rng = np.random.RandomState(rng_seed)
        self.azimuth_start = azimuth_start
        self.azimuth_end = azimuth_end
        self.elevation_start = elevation_start
        self.elevation_end = elevation_end
        self.spectrum = data["spectrum"] if "spectrum" in data.keys() else None
        self.query_info = data["query_info"]
        self.spectrum_path = data["spectrum_path"]
        self.dist_range = data["dist_range"]
        self.device = device

        # Unpack spectrum dimensions and Rx/Tx info
        n_azimuth, n_elevation, self.rx_info, self.tx_info = parse_packed_info(self.query_info)
        self.n_elevation = int(n_elevation[0])
        self.n_azimuth = int(n_azimuth[0])
        self.rays_per_spectrum = self.n_elevation * self.n_azimuth

        # Generate all ray origins and directions
        self.rays_o, self.rays_d, self.tx_o = self.gen_rays_spectrum(
            self.rx_info,
            self.tx_info,
        )

        # Flatten spectrum to (num_rays, 1) for per-ray indexing
        if self.spectrum is not None:
            self.spectrum = self.spectrum.reshape(-1, 1)

        # Source neighbor data (shared across all rays)
        self.src_spectra = data.get("src_spectra", None)
        self.src_infos = data.get("src_infos", None)
        self.src_valid_mask = data.get("src_valid_mask", None)

    def gen_rays_spectrum(self, rx_info, tx_info):
        """Generate rays from gateway in spherical coordinates.

        Creates one ray per spectrum pixel. Ray layout matches the spectrum image:
        rows = elevation, columns = azimuth (row-major order).
        """
        # Angle grids in radians
        azimuth = torch.linspace(
            self.azimuth_start, self.azimuth_end, self.n_azimuth,
        ) / 180 * np.pi
        elevation = torch.linspace(
            self.elevation_start, self.elevation_end, self.n_elevation,
        ) / 180 * np.pi

        # Expand to full grid: repeat azimuth for each elevation row
        azimuth = torch.tile(azimuth, (self.n_elevation,))
        elevation = torch.repeat_interleave(elevation, self.n_azimuth)

        # Spherical to Cartesian (local frame)
        dir_x = torch.cos(elevation) * torch.cos(azimuth)
        dir_y = torch.cos(elevation) * torch.sin(azimuth)
        dir_z = torch.sin(elevation)
        r_d_local = torch.stack([dir_x, dir_y, dir_z], dim=0)  # (3, num_rays)

        # Rotate ray directions from local to world frame
        rotation = tx_info[0, :3, :3]
        r_d_world = rotation @ r_d_local  # (3, num_rays)

        # All rays originate from gateway (Rx) position
        rx_pos = rx_info[0, :3, 3]
        r_o = torch.tile(rx_pos, (self.rays_per_spectrum,)).reshape(-1, 3)

        # Tx position is the same for all rays (one query Tx per sample)
        tx_pos = tx_info[0, :3, 3]
        tx_o = torch.tile(tx_pos, (self.rays_per_spectrum,)).reshape(-1, 3)

        return r_o, r_d_world.T, tx_o  # .T: (3, num_rays) -> (num_rays, 3)

    def get_all(self):
        """Return all rays for full spectrum rendering."""
        ret = {
            "ray_o": self.rays_o.to(self.device),
            "ray_d": self.rays_d.to(self.device),
            "dist_range": self.dist_range.to(self.device),
            "query_info": self.query_info.to(self.device),
            "spectrum": self.spectrum.to(self.device) if self.spectrum is not None else None,
            "src_spectra": self.src_spectra.to(self.device) if self.src_spectra is not None else None,
            "src_infos": self.src_infos.to(self.device) if self.src_infos is not None else None,
            "src_valid_mask": self.src_valid_mask.to(self.device) if self.src_valid_mask is not None else None,
            "tx_o": self.tx_o.to(self.device),
        }
        return ret

    def sample_random_pixel(self, rays_per_step):
        """Randomly select rays_per_step ray indices without replacement."""
        return self.rng.choice(self.n_elevation * self.n_azimuth, size=(rays_per_step,), replace=False)

    def random_sample(self, rays_per_step):
        """Return a random subset of rays for training."""
        select_inds = self.sample_random_pixel(rays_per_step)

        rays_o = self.rays_o[select_inds]
        rays_d = self.rays_d[select_inds]
        tx_o = self.tx_o[select_inds]

        if self.spectrum is not None:
            spectrum = self.spectrum[select_inds]
        else:
            spectrum = None

        ret = {
            "ray_o": rays_o.to(self.device),
            "ray_d": rays_d.to(self.device),
            "query_info": self.query_info.to(self.device),
            "dist_range": self.dist_range.to(self.device),
            "spectrum": spectrum.to(self.device) if spectrum is not None else None,
            "src_spectra": self.src_spectra.to(self.device) if self.src_spectra is not None else None,
            "src_infos": self.src_infos.to(self.device) if self.src_infos is not None else None,
            "src_valid_mask": self.src_valid_mask.to(self.device) if self.src_valid_mask is not None else None,
            "selected_inds": select_inds,
            "tx_o": tx_o.to(self.device),
        }
        return ret
