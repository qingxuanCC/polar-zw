"""Build one 512-bit candidate for each of 36 common compensation angles."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .images import grayscale
from .model import sample
from .watermark import combine


def dct_bits(x):
    """Rotate a single 64 x 64 crop and threshold its 16 x 16 DCT coefficients."""
    views = []
    for j in range(36):
        quarter_turns, remainder = divmod(j, 9)
        view = x
        if remainder:
            angle = torch.tensor(remainder, device=x.device) * (math.pi / 18.0)
            c, s = angle.cos(), angle.sin()
            affine = torch.stack([c, -s, c * 0, s, c, c * 0]).view(1, 2, 3)
            grid = F.affine_grid(affine, x.shape, align_corners=False)
            view = F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")
        views.append(view.rot90(quarter_turns, (-2, -1)))
    u = torch.arange(64, device=x.device, dtype=torch.float64)
    basis = torch.cos((u[:16, None] * (u[None, :] + 0.5)) * math.pi / 64) * (2 / 64) ** 0.5
    basis[0] /= math.sqrt(2)
    coefficients = (basis @ torch.cat(views)[:, 0].double() @ basis.T).flatten(1)
    return (coefficients > coefficients.median(-1, keepdim=True).values).cpu().numpy()


@torch.inference_mode()
def fingerprint(rgb, model):
    gray = grayscale(rgb)
    if np.ptp(gray) <= 1e-4:
        return None
    x = torch.from_numpy(gray)[None, None].cuda()
    polar = model(sample(x))[0].cpu().numpy() > 0
    return combine(polar, dct_bits(x))
