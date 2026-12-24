"""Turn MediaPipe hand landmarks into the feature vector the classifier uses.

web/features.js is a line-for-line port. tests/ checks that both agree, so if
you change one, change the other and retrain.
"""

import numpy as np

N_POINTS = 21
WRIST = 0
N_FEATURES = 2 * N_POINTS * 2 * 2 + 2  # 170


def _normalise(points):
    """Centre points on their mean and divide by their RMS distance from it."""
    centred = points - points.mean(axis=0)
    scale = np.sqrt((centred**2).sum(axis=1).mean())
    return centred / max(scale, 1e-6)


def hands_to_features(hands):
    """hands: list of 1 or 2 arrays (21, 2) in PIXELS (x right, y down).

    Hands are ordered left to right in the image rather than by MediaPipe's
    left/right label, which is unreliable when the hands overlap.

    Layout: [both hands in a shared frame (84), each hand in its own frame (84),
    presence flags (2)]. A missing second hand is all zeros.
    """
    hands = sorted((np.asarray(h, dtype=np.float64) for h in hands[:2]),
                   key=lambda h: h[:, 0].mean())
    if not hands:
        raise ValueError("at least one hand is required")

    shared = np.zeros((2, N_POINTS, 2))
    own = np.zeros((2, N_POINTS, 2))
    present = np.zeros(2)

    together = _normalise(np.concatenate(hands))
    for i, hand in enumerate(hands):
        shared[i] = together[i * N_POINTS:(i + 1) * N_POINTS]
        own[i] = _normalise(hand)
        present[i] = 1.0
    return np.concatenate([shared.ravel(), own.ravel(), present])
