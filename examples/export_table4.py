"""Build the score-only Table 4 input file from a verified numerical release."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def extract(scores):
    """Keep only needed logits and paired outcomes. Omit all text and answer keys."""
    result = {}
    for name, src, n in (("openbook", "openbook", 332), ("arc", "scale", 784)):
        gold = scores[f"{src}__gold"]
        draft = scores[f"{src}__draft"].argmax(-1) == gold
        for reader, peer in [("25", "3"), ("3", "25")]:
            out = f"{name}_{reader}_"
            solved = scores[f"{src}__expert{reader}"].argmax(-1) == gold
            links = scores[f"{src}__link{reader}"]
            if src == "scale":
                links = np.stack(
                    [block[k : k + 3, k : k + 3] for block in links for k in range(0, 24, 3)]
                )
                reactions = scores[f"{src}__feeling{peer}"]
                choices = scores[f"{src}__request{reader}"]
            else:
                reactions = scores[f"{src}__opinion{peer}"][:, 0]
                choices = scores[f"{src}__choice{reader}"][:, 0]
            result[out + "outcome"] = (solved.astype(np.int8) - draft).reshape(n, 3)
            for key, array, shape in [
                ("links", links, (n, 3, 3, 2, 2)),
                ("reactions", reactions.reshape(n, 3, 2, 2), (n, 3, 2, 2)),
                ("choices", choices, (n, 8, 3, 3)),
            ]:
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError((key, array.shape, shape))
                # Logged logits are outputs of a float32 linear head. Cast only
                # when every entry can be represented without any loss.
                small = array.astype("float32")
                result[out + key] = small if np.array_equal(small, array) else array
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=ROOT / "reproduction/scores.npz")
    ap.add_argument(
        "--output", type=Path, help="create a new NPZ, otherwise compare to the bundled one"
    )
    args = ap.parse_args()
    expected = json.loads((ROOT / "reproduction/release_manifest.json").read_text())["files"][
        "scores.npz"
    ]
    if hashlib.sha256(args.scores.read_bytes()).hexdigest() != expected:
        raise ValueError("expected scores.npz from the pinned release")
    with np.load(args.scores, allow_pickle=False) as scores:
        extracted = extract(scores)
    if args.output:
        with args.output.open("xb") as f:
            np.savez_compressed(f, **extracted)
        print("Saved", args.output)
    else:
        with np.load(ROOT / "data/table4.npz", allow_pickle=False) as packed:
            if set(extracted) != set(packed.files):
                raise ValueError("array names differ")
            for k, value in extracted.items():
                np.testing.assert_array_equal(value, packed[k])
        print(f"Verified {len(extracted)} arrays against the original score archive.")


if __name__ == "__main__":
    main()
