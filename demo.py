"""Register one RGB crop or check a query against a local record."""

import argparse
import json
from pathlib import Path

from polarzw.fingerprint import fingerprint
from polarzw.images import read_rgb
from polarzw.model import DEFAULT_WEIGHTS, load_model
from polarzw.watermark import register, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "verify"))
    parser.add_argument("image", type=Path, help="256 x 256 RGB crop")
    parser.add_argument("record", type=Path, help="Local .npz record")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    rgb = read_rgb(args.image)
    model, digest = load_model(args.weights)
    features = fingerprint(rgb, model)
    if args.action == "register":
        register(args.record, rgb, features, digest)
        print(f"Registered {args.record}")
    else:
        print(json.dumps(verify(args.record, rgb, features, digest), indent=2))


if __name__ == "__main__":
    main()
