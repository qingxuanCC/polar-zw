"""Fixed demonstration mark, packed records and one-to-one verification."""

from pathlib import Path

import numpy as np

from .images import center_rgb


def mark():
    """Return the same 512 demonstration bits for every registration."""
    p = np.zeros((16, 16), dtype=bool)
    p[3, 1:7] = p[12, 1:7] = True
    for y in range(4, 12):
        p[y, 6 - round((y - 3) * 5 / 9)] = True
    p[3:13, 8] = p[3:13, 14] = True
    for j in range(4):
        p[12 - j, 8 + j] = p[12 - j, 14 - j] = True
    return np.concatenate([p.ravel(), p.T.ravel()])


def combine(polar, dct):
    """Compare the two branches at the same orientation, never two independent maxima."""
    if polar.shape != (8, 32) or dct.shape != (36, 256):
        raise ValueError("Expected [8,32] polar bits and [36,256] DCT bits.")
    return np.stack([
        np.concatenate([np.roll(polar, round(-j * 32 / 36), axis=1).ravel(), dct[j]])
        for j in range(36)
    ])


def accepted(bits, gap):
    return bits >= 332 and (gap <= 4 or bits >= 360)


def register(path, rgb, fingerprints, digest):
    if fingerprints is None:
        raise ValueError("A flat image cannot be registered.")
    packed = np.packbits(fingerprints[0] ^ mark())
    color = center_rgb(rgb)
    with Path(path).open("xb") as stream:
        np.savez(stream, binding=packed, rgb=color, weights=digest)


def verify(path, rgb, fingerprints, digest):
    with np.load(path, allow_pickle=False) as record:
        if str(record["weights"]) != digest:
            raise ValueError("This record belongs to a different checkpoint.")
        binding, color = record["binding"], record["rgb"]
        if binding.dtype != np.uint8 or binding.shape != (64,):
            raise ValueError("Invalid packed binding.")
        if color.dtype != np.uint8 or color.shape != (3,):
            raise ValueError("Invalid color metadata.")
    if fingerprints is None:
        return {"accepted": False, "reason": "flat"}
    restored = fingerprints ^ np.unpackbits(binding).astype(bool)[None, :]
    target = mark()
    counts = (restored == target).sum(1)
    i = int(counts.argmax())
    bits = int(counts[i])
    gap = int(np.abs(center_rgb(rgb).astype(int) - color.astype(int)).max())
    recovered = restored[i]
    cosine = (recovered & target).sum() / max((recovered.sum() * target.sum()) ** 0.5, 1)
    return {
        "accepted": bool(accepted(bits, gap)),
        "bits": bits,
        "channel_gap": gap,
        "compensation": i * 10,
        "cosine": float(cosine),
    }
