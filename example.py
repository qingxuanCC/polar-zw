"""Run a complete one-to-one demo with synthetic inputs and no network access."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from polarzw.fingerprint import fingerprint
from polarzw.model import DEFAULT_WEIGHTS, load_model
from polarzw.watermark import register, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    model, digest = load_model(args.weights)

    # Keep the inputs independent of any real remote sensing data.
    rng = np.random.default_rng(42)
    original = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    other = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    queries = {
        "original": original,
        "rotated_90": np.rot90(original).copy(),
        "unrelated": other,
        "flat": np.zeros_like(original),
    }

    results = {}
    with TemporaryDirectory() as folder:
        record = Path(folder) / "reference.npz"
        register(record, original, fingerprint(original, model), digest)
        for name, image in queries.items():
            results[name] = verify(record, image, fingerprint(image, model), digest)

    print(json.dumps({"weights_sha256": digest, "results": results}, indent=2))


if __name__ == "__main__":
    main()
