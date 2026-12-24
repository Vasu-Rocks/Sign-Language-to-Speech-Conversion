"""Pick one typical hand skeleton per sign and save it for the sign guide.

    python -m training.export_guide

The guide draws these points, so no dataset photos are republished.
"""

import json
from pathlib import Path

import numpy as np

from training.features import hands_to_features

ROOT = Path(__file__).resolve().parents[1]
MIN_TWO_HANDED = 2  # J is two-handed, but the tracker saw both hands only twice


def main():
    d = np.load(ROOT / "data" / "isl.npz")
    guide = {}
    for sign in np.unique(d["labels"]):
        mine = d["labels"] == sign
        n = 2 if (d["counts"][mine] == 2).sum() >= MIN_TWO_HANDED else 1
        points = d["points"][mine & (d["counts"] == n)][:, :n]
        feats = np.stack([hands_to_features(p) for p in points])
        typical = np.linalg.norm(feats - np.median(feats, axis=0), axis=1).argmin()
        hands = points[typical].astype(float)
        low, high = hands.min((0, 1)), hands.max((0, 1))
        size = (high - low).max()
        hands = (hands - (low + high) / 2) / size * 84 + 50  # fit a 100x100 box
        guide[str(sign)] = np.round(hands, 1).tolist()
    (ROOT / "web" / "signs.json").write_text(json.dumps(guide, separators=(",", ":")))
    print(f"{len(guide)} signs written")


if __name__ == "__main__":
    main()
