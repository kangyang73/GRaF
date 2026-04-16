import os
import random
import imageio
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset


def split_dataset_random(datadir, train_path, test_path, ratio=0.8, seed=5940,
                         val_path=None, ratio_val=0.0):
    spectrum_dir = os.path.join(datadir, 'spectrum')
    spt_names = sorted([f for f in os.listdir(spectrum_dir) if f.endswith('.png')])
    len_image = len(spt_names)

    random.seed(seed)
    np.random.seed(seed)

    all_indices = np.arange(len_image)
    np.random.shuffle(all_indices)

    ratio_test = 1.0 - ratio - ratio_val
    num_train = int(len_image * ratio)
    num_val = int(len_image * ratio_val)
    train_index = np.sort(all_indices[:num_train])
    val_index = np.sort(all_indices[num_train:num_train + num_val])
    test_index = np.sort(all_indices[num_train + num_val:])

    print(f"\n [Random split] Train: {len(train_index)}  Val: {len(val_index)}  "
          f"Test: {len(test_index)}  Ratio: {ratio*100:.0f}/{ratio_val*100:.0f}/{ratio_test*100:.0f}  (seed={seed})\n")

    np.savetxt(train_path, train_index, fmt='%s')
    np.savetxt(test_path, test_index, fmt='%s')
    if val_path:
        np.savetxt(val_path, val_index, fmt='%s')


class SpectrumDataset(Dataset):

    def __init__(self, args, datadir, mode="test"):
        super().__init__()
        self.mode = mode
        self.neighbor_mul = args.neighbor_mul
        self.min_source_neighbors = getattr(args, 'min_source_neighbors', args.max_source_neighbors)

        self.render_spectrum_files = []
        self.render_rx_info = []
        self.render_tx_info = []
        self.render_train_set_ids = []
        self.render_dist_range = []

        self.train_rx_info = []
        self.train_tx_info = []
        self.train_spectrum_files = []

        if isinstance(datadir, str):
            datadirs = [datadir]
        else:
            datadirs = datadir

        self.max_source_neighbors = args.max_source_neighbors

        for scene_id, one_datadir in enumerate(datadirs):
            self._load_scene(args, one_datadir, scene_id)

    def _load_scene(self, args, datadir, scene_id):
        tx_pos_dir = os.path.join(datadir, 'tx_pos.csv')
        tx_pos = pd.read_csv(tx_pos_dir).values
        tx_pos = torch.tensor(tx_pos, dtype=torch.float32)

        gateway_pos_dir = os.path.join(datadir, 'gateway_info.yml')
        spectrum_dir = os.path.join(datadir, 'spectrum')

        spt_names = sorted([f for f in os.listdir(spectrum_dir) if f.endswith('.png')])

        example_spt = imageio.imread(os.path.join(spectrum_dir, spt_names[0]))
        self.n_elevation, self.n_azimuth = example_spt.shape
        self.rays_per_spectrum = self.n_elevation * self.n_azimuth

        num_locations = tx_pos.shape[0]

        train_index = os.path.join(datadir, args.train_index_path)
        val_index = os.path.join(datadir, args.val_index_path)
        test_index = os.path.join(datadir, args.test_index_path)

        train_ids = np.atleast_1d(np.loadtxt(train_index, dtype=int))
        val_ids = np.atleast_1d(np.loadtxt(val_index, dtype=int)) if os.path.isfile(val_index) else np.array([], dtype=int)
        test_ids = np.atleast_1d(np.loadtxt(test_index, dtype=int))

        # Subsample training data for finetuning (finetune_ratio < 1.0)
        ft_ratio = getattr(args, 'finetune_ratio', 1.0)
        if ft_ratio < 1.0 and self.mode == "train":
            np.random.seed(args.seed)
            n_ft = max(1, int(len(train_ids) * ft_ratio))
            train_ids = np.sort(np.random.choice(train_ids, n_ft, replace=False))

        if self.mode == "train":
            render_ids = train_ids
        elif self.mode == "validation":
            render_ids = val_ids if len(val_ids) > 0 else test_ids
        else:
            render_ids = test_ids

        spectrum_files = [os.path.join(spectrum_dir, name) for name in spt_names]

        with open(gateway_pos_dir) as f:
            gw_config = yaml.safe_load(f)
            gateway_pos = gw_config['gateway1']['position']
            gateway_orientation = gw_config['gateway1']['orientation']

        rotation_matrix = torch.from_numpy(Rotation.from_quat(gateway_orientation).as_matrix()).float()
        gw_pos_tensor = torch.tensor(gateway_pos, dtype=torch.float32)

        # Normalize: center on gateway, scale by room half-diagonal
        # so all positions map to ~[-1, 1]
        tx_centered = tx_pos - gw_pos_tensor.unsqueeze(0)
        room_size = gw_config.get('room_size', None)
        if room_size is not None:
            half_diag = torch.norm(torch.tensor(room_size, dtype=torch.float32) / 2.0).item()
        else:
            # Fallback for real data without room_size:
            # use max distance from gateway to any Tx as the scale
            half_diag = torch.norm(tx_centered, dim=-1).max().item()
        if half_diag < 1e-6:
            half_diag = 1.0
        tx_normalized = tx_centered / half_diag
        gw_normalized = torch.zeros(3)  # gateway at origin after centering

        rx_info = torch.eye(4)
        rx_info[:3, 3] = gw_normalized
        rx_info = rx_info.repeat(num_locations, 1, 1)

        tx_info_matrices = torch.zeros((num_locations, 4, 4))
        tx_info_matrices[:, :3, :3] = rotation_matrix
        homogeneous_translations = torch.cat((tx_normalized, torch.ones((num_locations, 1))), dim=1)
        tx_info_matrices[:, :4, 3] = homogeneous_translations
        tx_info_matrices[:, 3, 3] = 1.0

        # near/far are multipliers of room half-diagonal
        # e.g., near=0.1 → start at 10% of room radius, far=2.0 → sample to 2× room radius
        near_norm = float(args.near)
        far_norm = float(args.far)

        self.train_rx_info.append(rx_info[train_ids])
        self.train_tx_info.append(tx_info_matrices[train_ids])
        self.train_spectrum_files.append(np.array(spectrum_files)[train_ids].tolist())

        num_render = len(render_ids)
        self.render_spectrum_files.extend(np.array(spectrum_files)[render_ids].tolist())
        self.render_rx_info.extend([x for x in rx_info[render_ids]])
        self.render_tx_info.extend([x for x in tx_info_matrices[render_ids]])
        self.render_dist_range.extend([[near_norm, far_norm]] * num_render)
        self.render_train_set_ids.extend([scene_id] * num_render)

    def __len__(self):
        if self.mode == "train":
            return len(self.render_spectrum_files) * self.rays_per_spectrum
        return len(self.render_spectrum_files)

    def __getitem__(self, idx):
        idx = idx % len(self.render_spectrum_files)

        spectrum_file = self.render_spectrum_files[idx]
        spectrum = imageio.imread(spectrum_file).astype(np.float32)[:, :, np.newaxis] / 255.0

        query_tx_info = self.render_tx_info[idx]
        rx_info = self.render_rx_info[idx]
        dist_range = self.render_dist_range[idx]

        train_set_id = self.render_train_set_ids[idx]
        train_spectrum_files = self.train_spectrum_files[train_set_id]
        train_tx_info = self.train_tx_info[train_set_id]
        train_rx_info = self.train_rx_info[train_set_id]

        num_select = self.max_source_neighbors
        query_tx_pos = query_tx_info[:3, 3]
        train_tx_pos = train_tx_info[:, :3, 3]
        distances = torch.norm(train_tx_pos - query_tx_pos, dim=1)

        # Exclude the query itself (distance ~0) to prevent data leakage
        nonself_mask = distances > 1e-6
        sorted_ids = distances.argsort()
        sorted_ids = sorted_ids[nonself_mask[sorted_ids]]

        num_candidates = num_select * self.neighbor_mul
        candidate_ids = sorted_ids[:num_candidates]
        num_available = len(candidate_ids)

        # During training, randomly vary the number of source neighbors
        if self.mode == "train" and self.min_source_neighbors < num_select:
            n_use = np.random.randint(self.min_source_neighbors, num_select + 1)
        else:
            n_use = num_select

        if num_available < n_use:
            nearest_ids = np.random.choice(candidate_ids, n_use, replace=True)
        else:
            nearest_ids = np.random.choice(candidate_ids, n_use, replace=False)

        spec_size = spectrum.shape[:2]
        query_packed = np.concatenate((list(spec_size), rx_info.flatten(), query_tx_info.flatten())).astype(np.float32)

        src_spectra = []
        src_packed_list = []
        src_neighbor_paths = []
        for id in nearest_ids:
            src_spectrum = imageio.imread(train_spectrum_files[id]).astype(np.float32)[:, :, np.newaxis] / 255.0
            src_spectra.append(src_spectrum)
            src_packed = np.concatenate((list(src_spectrum.shape[:2]), train_rx_info[id].flatten(), train_tx_info[id].flatten())).astype(np.float32)
            src_packed_list.append(src_packed)
            src_neighbor_paths.append(train_spectrum_files[id])

        src_spectra = np.stack(src_spectra, axis=0)
        src_packed_all = np.stack(src_packed_list, axis=0)

        # Pad to num_select and create validity mask
        src_valid_mask = np.ones(num_select, dtype=np.float32)
        if n_use < num_select:
            pad_spectra = np.zeros((num_select - n_use,) + src_spectra.shape[1:], dtype=np.float32)
            src_spectra = np.concatenate([src_spectra, pad_spectra], axis=0)
            pad_infos = np.zeros((num_select - n_use, src_packed_all.shape[1]), dtype=np.float32)
            src_packed_all = np.concatenate([src_packed_all, pad_infos], axis=0)
            src_valid_mask[n_use:] = 0.0

        dist_range = torch.tensor([dist_range[0], dist_range[1]], dtype=torch.float32)

        return {
            "spectrum": torch.from_numpy(spectrum),
            "query_info": torch.from_numpy(query_packed),
            "spectrum_path": spectrum_file,
            "src_spectra": torch.from_numpy(src_spectra),
            "src_infos": torch.from_numpy(src_packed_all),
            "src_valid_mask": torch.from_numpy(src_valid_mask),
            "src_neighbor_paths": src_neighbor_paths,
            "dist_range": dist_range,
        }
