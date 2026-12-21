"""Training-only penalty for underestimating masked 10 m wind speed."""
import numpy as np
import torch

from model import CHANNELS
from split_data import PooledFields

WIND = tuple(CHANNELS.index(name) for name in ("u10", "v10"))


class TrainingFields(PooledFields):
    def __init__(self, *args):
        super().__init__(*args)
        self.months = self.times.astype("datetime64[M]").astype(np.int64) % 12

    def __getitem__(self, index):
        field, valid = super().__getitem__(index)
        return field, valid, self.months[index]


class WindLoss:
    def __init__(self, mean, std, grid_p95, width, device):
        self.mean = torch.as_tensor(mean[list(WIND)], device=device)[None, :, None, None]
        self.std = torch.as_tensor(std[list(WIND)], device=device)[None, :, None, None]
        self.thresholds = torch.as_tensor(grid_p95, device=device)
        self.scale = torch.linalg.vector_norm(self.std)
        self.width = width

    def __call__(self, pred, target, hidden_valid, month, area):
        selected = hidden_valid[:, WIND].all(dim=1)
        p = pred[:, WIND].float() * self.std + self.mean
        t = target[:, WIND].float() * self.std + self.mean
        p_speed = torch.linalg.vector_norm(p, dim=1)
        t_speed = torch.linalg.vector_norm(t, dim=1)
        p95 = self.thresholds[month.to(device=pred.device)]
        gate = torch.sigmoid((t_speed - p95) / self.width)
        shortfall = torch.where(selected, t_speed - p_speed, 0).relu() / self.scale
        weights = selected * area[:, 0]
        return (weights * gate * shortfall.square()).sum(), weights.sum()
