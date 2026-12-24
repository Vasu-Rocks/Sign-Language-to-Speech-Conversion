import json

import numpy as np
import pytest

from tests.make_fixture import ROOT, forward
from training.features import N_FEATURES, hands_to_features

CASES = json.loads((ROOT / "tests" / "fixture.json").read_text())
MODEL = json.loads((ROOT / "web" / "model.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["sign"])
def test_features_and_prediction(case):
    features = hands_to_features(case["hands"])
    assert features.shape == (N_FEATURES,)
    np.testing.assert_allclose(features, case["features"], atol=1e-5)
    scores = forward(MODEL, features)
    allowed = [c.isdigit() == case["sign"].isdigit() for c in MODEL["classes"]]
    assert MODEL["classes"][int(np.where(allowed, scores, -np.inf).argmax())] == case["sign"]


def test_position_and_size_do_not_matter():
    hands = np.array(CASES[-1]["hands"])
    np.testing.assert_allclose(
        hands_to_features(hands), hands_to_features(hands * 3 + 50), atol=1e-9)


def test_hand_order_does_not_matter():
    hands = next(c["hands"] for c in CASES if len(c["hands"]) == 2)
    np.testing.assert_allclose(hands_to_features(hands), hands_to_features(hands[::-1]))


def test_no_hands_is_an_error():
    with pytest.raises(ValueError):
        hands_to_features([])
