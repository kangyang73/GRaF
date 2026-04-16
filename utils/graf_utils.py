import torch
import numpy as np

TINY_NUMBER = 1e-6

tensor_HWC2CHW = lambda x: x.permute(2, 0, 1)
mse2psnr = lambda x: -10.0 * np.log(x + TINY_NUMBER) / np.log(10.0)


def spec2mse(x, y, mask=None):
    if mask is None:
        return torch.mean((x - y) * (x - y))
    else:
        return torch.sum((x - y) * (x - y) * mask.unsqueeze(-1)) / (
            torch.sum(mask) * x.shape[-1] + TINY_NUMBER
        )


def spec2psnr(x, y, mask=None):
    return mse2psnr(spec2mse(x, y, mask).item())


def cycle(iterable):
    while True:
        for x in iterable:
            yield x
