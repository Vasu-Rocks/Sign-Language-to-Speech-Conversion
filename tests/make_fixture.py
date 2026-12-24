"""Regenerate tests/fixture.json after retraining: python -m tests.make_fixture

Holds a few real landmark sets with the features and answers Python gives, so
both the Python and JavaScript code can be checked without the dataset.
"""

import json
from pathlib import Path

import numpy as np

from training.features import hands_to_features

ROOT = Path(__file__).resolve().parents[1]


def forward(model, x):
    for i, layer in enumerate(model["layers"]):
        x = np.array(layer["w"]) @ x + np.array(layer["b"])
        if i < len(model["layers"]) - 1:
            x = np.maximum(x, 0)
    return x


def main():
    d = np.load(ROOT / "data" / "isl.npz")
    cases = []
    for sign in np.unique(d["labels"]):
        mine = d["labels"] == sign
        usual = np.bincount(d["counts"][mine]).argmax()
        i = np.flatnonzero(mine & (d["counts"] == usual))[100]
        hands = np.round(d["points"][i][:usual].astype(float), 2)
        cases.append({"sign": str(sign), "hands": hands.tolist(),
                      "features": np.round(hands_to_features(hands), 6).tolist()})
    (ROOT / "tests" / "fixture.json").write_text(json.dumps(cases, separators=(",", ":")))


if __name__ == "__main__":
    main()
