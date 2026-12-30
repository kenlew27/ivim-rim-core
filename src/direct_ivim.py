"""Supervised controls operating directly on the eight normalized magnitude measurements."""
import numpy as np
import torch
from torch import nn

LOW = np.array([.005, .0001, .002], dtype=np.float32)
HIGH = np.array([.4, .0025, .065], dtype=np.float32)
MODELS = ("unet", "voxel")


def features(magnitude):
    """No reference parameter, segmentation, case identifier or noise label is an input."""
    if magnitude.shape[-1] != 8 or not np.isfinite(magnitude).all() or np.any(magnitude < 0):
        raise ValueError("Expected finite magnitude measurements at eight b-values")
    x = magnitude / np.maximum(magnitude[..., :1], 1e-8)
    return (np.clip(x, 0., 2.).astype(np.float32) - .6) * 2.


def targets(params, tissue, gamma=5):
    if params.shape != tissue.shape + (3,):
        raise ValueError("Incompatible map and tissue shapes")
    y = (params.real.astype(np.float32) - LOW) / (HIGH - LOW)
    w = np.where(tissue == 8, gamma, tissue != 1).astype(np.float32)[..., None]
    return y, w


def maps(y):
    return LOW + (HIGH - LOW) * np.clip(y, 0, 1)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.LeakyReLU(.1),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.LeakyReLU(.1))


class DirectUNet(nn.Module):
    """Two downsampling steps with concatenative skips. Inputs and outputs are NHWC."""
    def __init__(self):
        super().__init__()
        self.hi, self.mid = block(8, 16), block(16, 32)
        self.low = block(32, 64)
        self.up1, self.up2 = block(96, 32), block(48, 16)
        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.out = nn.Conv2d(16, 3, 1)

    def forward(self, x):
        h = self.hi(x.permute(0, 3, 1, 2))
        m = self.mid(self.pool(h))
        z = self.low(self.pool(m))
        u = self.up1(torch.cat([m, self.up(z)], dim=1))
        y = self.up2(torch.cat([h, self.up(u)], dim=1))
        return self.out(y).permute(0, 2, 3, 1)


def create(name):
    if name == "unet":
        return DirectUNet().to(memory_format=torch.channels_last)
    if name == "voxel":
        return nn.Sequential(nn.Linear(8, 64), nn.LeakyReLU(.1),
                             nn.Linear(64, 64), nn.LeakyReLU(.1),
                             nn.Linear(64, 64), nn.LeakyReLU(.1), nn.Linear(64, 3))
    raise ValueError(f"Unknown model {name}")
