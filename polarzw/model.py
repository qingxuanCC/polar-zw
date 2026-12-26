"""Polar convolutional encoder. Inputs are grayscale values on the 0–255 scale."""

import math
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
DEFAULT_WEIGHTS = WEIGHTS / "polar17.pt"


def configure_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and NVIDIA GPU are required.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def unit(x):
    return F.normalize(x.flatten(1), dim=1, eps=0.001)


def sample(x, angle=None):
    """Map [B,1,64,64] images to [B,1,32,128] polar grids. Angles are radians."""
    if not x.is_cuda or x.shape[1:] != (1, 64, 64) or x.dtype != torch.float32:
        raise ValueError("Expected a CUDA float32 tensor of shape [B,1,64,64].")
    radius = torch.linspace(0.085, 0.89, 32, device=x.device)[:, None]
    theta = torch.arange(128, device=x.device)[None, :] * (2 * math.pi / 128)
    grid = torch.stack((radius * theta.cos(), radius * theta.sin()), -1)[None]
    if angle is not None:
        a = angle.view(-1, 1, 1, 1)
        orthogonal = torch.stack((-grid[..., 1], grid[..., 0]), 3)
        grid = a.cos() * grid + a.sin() * orthogonal
    y = F.grid_sample(x, grid.expand(len(x), -1, -1, -1), mode="bilinear", align_corners=False)
    y = y - y.mean((-2, -1), keepdim=True)
    scale = torch.rsqrt(y.square().mean((-2, -1), keepdim=True) + 0.03**2)
    return (y * scale).clamp(-5, 5)


class Wrap(nn.Module):
    """Wrap the angular axis only. The radial axis uses zero padding."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, padding=(1, 0), bias=False),
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.op(torch.cat((x[..., -1:], x, x[..., :1]), -1))


class Encoder(nn.Module):
    """Return 2 channels x 4 radii as 8 rows, each with 32 angular positions."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            Wrap(1, 16, 2),
            Wrap(16, 16, 1),
            Wrap(16, 24, 2),
            Wrap(24, 24, 1),
            Wrap(24, 32, (2, 1)),
            Wrap(32, 32, 1),
        )
        self.head = nn.Conv2d(32, 2, 1, bias=False)

    def forward(self, x):
        if not x.is_cuda:
            raise ValueError("This encoder requires CUDA inputs.")
        v = self.head(self.blocks(x))
        return unit(v - v.mean(3, keepdim=True)).reshape(-1, 8, 32)


def load_model(path=DEFAULT_WEIGHTS):
    """Return an evaluation model and the digest that identifies its state dict."""
    configure_cuda()
    path = Path(path).resolve()
    with path.open("rb") as stream:
        digest = sha256(stream.read()).hexdigest()
        if path.parent == WEIGHTS.resolve():
            checks = (WEIGHTS / "SHA256SUMS").read_text(encoding="ascii").splitlines()
            known = {name: value for value, name in (line.split() for line in checks)}
            if known.get(path.name) != digest:
                raise ValueError("Bundled checkpoint failed SHA-256 verification.")
        stream.seek(0)
        state = torch.load(stream, map_location="cuda", weights_only=True)
    model = Encoder().cuda()
    model.load_state_dict(state, strict=True)
    return model.eval(), digest
