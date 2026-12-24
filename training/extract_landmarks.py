"""Run MediaPipe over an image folder and save hand landmarks to one .npz.

    python -m training.extract_landmarks --images DIR --out data/isl.npz
    python -m training.extract_landmarks --images DIR --out data/isl_webcam.npz --webcam --step 4

DIR has one sub-folder per sign. No photos are stored, only 21 points per hand.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "web" / "hand_landmarker.task"
_detector = None


def _init():
    global _detector
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    _detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
    )


def as_webcam_frame(image, seed):
    """Place a tightly cropped photo at a random size and spot in a 640x480 frame.

    The tracker finds fewer hands when they are small or off centre, so the
    classifier has to see those cases too.
    """
    import cv2

    rng = np.random.default_rng(seed)
    side = int(rng.uniform(0.5, 1.0) * 480)
    frame = np.full((480, 640, 3), rng.integers(10, 60), np.uint8)
    x, y = rng.integers(0, 640 - side + 1), rng.integers(0, 480 - side + 1)
    frame[y:y + side, x:x + side] = cv2.resize(image, (side, side), interpolation=cv2.INTER_CUBIC)
    return frame


def _process(job):
    import cv2
    import mediapipe as mp

    path, label, frame, webcam = job
    image = cv2.imread(str(path))
    if image is None:
        return None
    if webcam:
        image = as_webcam_frame(image, seed=[frame, *label.encode()])
    h, w = image.shape[:2]
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    found = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    points = np.full((2, 21, 2), np.nan, dtype=np.float32)
    for i, hand in enumerate(found.hand_landmarks[:2]):
        points[i] = [(p.x * w, p.y * h) for p in hand]
    return points, label, frame, len(found.hand_landmarks[:2])


def frame_number(path):
    digits = re.findall(r"\d+", path.stem)
    return int(digits[-1]) if digits else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=3, help="use every Nth frame")
    ap.add_argument("--webcam", action="store_true", help="place photos in webcam-shaped frames")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    jobs = []
    for folder in sorted(p for p in args.images.iterdir() if p.is_dir()):
        files = [f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        files.sort(key=lambda f: (frame_number(f), f.name))
        jobs += [(f, folder.name.upper(), frame_number(f), args.webcam) for f in files[::args.step]]

    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        rows = [r for r in pool.map(_process, jobs, chunksize=32) if r]

    points, labels, frames, counts = map(np.array, zip(*rows))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, points=points, labels=labels, frames=frames, counts=counts)
    print(f"{len(labels)} images; none/one/two hands found: {np.bincount(counts, minlength=3)}")
    for label in np.unique(labels):
        print(label, np.bincount(counts[labels == label], minlength=3), end=" | ")
    print()


if __name__ == "__main__":
    main()
