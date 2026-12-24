"""Train the sign classifier and export it for the browser.

    python -m training.train --fold 0     # evaluate one time-blocked fold
    python -m training.train --final      # train on everything, write web/model.json
    python -m training.train --report     # combine folds into training/results.json

Frames come from continuous video, so neighbours are nearly identical. A random
split would leak them into the test set. Each fold therefore holds out one
continuous 20% block per sign and drops a buffer of frames on either side.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.features import N_FEATURES, hands_to_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDS = 5
BUFFER = 0.03  # share of each sign's frames dropped next to the test block
COPIES = 6
EPOCHS = 10

# ASL handshapes that match an ISL sign, used only as a check on other people's
# hands. C was in the first version of this list and was removed: ISL C uses only
# the index finger and thumb, ASL C the whole hand, so they are different signs.
EXTERNAL = {"1": "1", "2": "2", "W": "3", "4": "4", "5": "5", "3": "8",
            "L": "L", "O": "O", "V": "V"}


def load_isl():
    """Tight photos and webcam-framed copies. Returns hands, labels, frames, is_webcam."""
    a, b = load("isl"), load("isl_webcam")
    webcam = np.r_[np.zeros(len(a[1]), bool), np.ones(len(b[1]), bool)]
    return a[0] + b[0], np.r_[a[1], b[1]], np.r_[a[2], b[2]], webcam


def load(name):
    d = np.load(DATA / f"{name}.npz")
    keep = d["counts"] > 0
    hands = [[h for h in p if not np.isnan(h[0, 0])] for p in d["points"][keep]]
    return hands, d["labels"][keep], d["frames"][keep]


def augment(hands, rng):
    angle = np.deg2rad(rng.uniform(-40, 40))
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.array([[c, -s], [s, c]]) @ np.array(
        [[rng.uniform(0.85, 1.15), rng.uniform(-0.12, 0.12)], [0, rng.uniform(0.85, 1.15)]])
    if rng.random() < 0.5:  # left-handed signers and mirrored cameras
        matrix = matrix @ np.diag([-1.0, 1.0])
    size = np.ptp(np.concatenate(hands), axis=0).max()
    out = [(h + rng.normal(0, 0.03 * size, 2) * (len(hands) > 1)
            + rng.normal(0, 0.012 * size, h.shape)) @ matrix.T for h in hands]
    return out


def features(hands):
    return np.stack([hands_to_features(h) for h in hands]).astype(np.float32)


def usual_hand_count(hands, labels):
    """Drop training frames where the tracker lost a hand (or invented one).

    Otherwise one stray hand is learned as a valid two-handed sign. Only rare
    hand counts (<20% of a sign's frames) are dropped; test frames are untouched.
    """
    counts = np.array([len(h) for h in hands])
    keep = np.ones(len(hands), bool)
    for c in np.unique(labels):
        for n in (1, 2):
            odd = (labels == c) & (counts == n)
            if odd.sum() < 0.2 * (labels == c).sum():
                keep[odd] = False
    return [h for h, k in zip(hands, keep) if k], labels[keep]


def fit(hands, labels, classes, seed=0):
    hands, labels = usual_hand_count(hands, labels)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    index = {c: i for i, c in enumerate(classes)}
    y = np.array([index[c] for c in labels])
    x = np.concatenate([features(hands)] + [features([augment(h, rng) for h in hands])
                                            for _ in range(COPIES)])
    x, y = torch.from_numpy(x), torch.from_numpy(np.tile(y, COPIES + 1))
    model = nn.Sequential(nn.Linear(N_FEATURES, 128), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(64, len(classes)))
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    steps = EPOCHS * (len(x) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    model.train()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            opt.step()
            sched.step()
    return model.eval()


def predict(model, hands, classes, by_mode=None):
    """by_mode: true labels; restricts each choice to letters or numbers, as the app does."""
    with torch.no_grad():
        logits = model(torch.from_numpy(features(hands))).numpy()
    if by_mode is not None:
        digit = np.array([c.isdigit() for c in classes])
        for row, label in zip(logits, by_mode):
            row[digit != label.isdigit()] = -np.inf
    return np.array(classes)[logits.argmax(1)]


def fold_masks(labels, frames, fold):
    test = np.zeros(len(labels), bool)
    drop = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        top = frames[labels == c].max() + 1
        lo, hi = top * fold / FOLDS, top * (fold + 1) / FOLDS
        mine = labels == c
        test |= mine & (frames >= lo) & (frames < hi)
        drop |= mine & (frames >= lo - BUFFER * top) & (frames < hi + BUFFER * top)
    return ~drop, test


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)

    if args.report:
        return report()

    hands, labels, frames, webcam = load_isl()
    classes = sorted(set(labels.tolist()))

    if args.fold is not None:
        train, test = fold_masks(labels, frames, args.fold)
        pick = lambda m: [h for h, k in zip(hands, m) if k]
        model = fit(pick(train), labels[train], classes)
        np.savez(DATA / f"fold{args.fold}.npz", true=labels[test], webcam=webcam[test],
                 mode=predict(model, pick(test), classes, labels[test]),
                 any=predict(model, pick(test), classes))
    if args.final:
        model = fit(hands, labels, classes)
        layers = [{"w": np.round(m.weight.detach().numpy(), 4).tolist(),
                   "b": np.round(m.bias.detach().numpy(), 4).tolist()}
                  for m in model if isinstance(m, nn.Linear)]
        (ROOT / "web" / "model.json").write_text(
            json.dumps({"classes": classes, "layers": layers}, separators=(",", ":")))
        if (DATA / "asl.npz").exists():
            eh, el, _ = load("asl")
            use = [i for i, c in enumerate(el) if c in EXTERNAL]
            true = np.array([EXTERNAL[el[i]] for i in use])
            np.savez(DATA / "external.npz", true=true,
                     mode=predict(model, [eh[i] for i in use], classes, true))


def summary(true, guess, total):
    ok = guess == true
    mistakes = {}
    for t, p in zip(true[~ok], guess[~ok]):
        mistakes[f"{t}->{p}"] = mistakes.get(f"{t}->{p}", 0) + 1
    return {
        "images": total,
        "hand_found": round(len(true) / total, 4),
        "accuracy_when_hand_found": round(ok.mean(), 4),
        "accuracy_counting_missed_hands_as_errors": round(ok.sum() / total, 4),
        "per_sign": {c: round(ok[true == c].mean(), 4) for c in np.unique(true)},
        "top_mistakes": dict(sorted(mistakes.items(), key=lambda kv: -kv[1])[:10]),
    }


def report():
    folds = [np.load(DATA / f"fold{i}.npz") for i in range(FOLDS)]
    true, mode, anyp, webcam = (
        np.concatenate([f[k] for f in folds]) for k in ("true", "mode", "any", "webcam"))
    result = {"note": "letters and numbers are scored in their own mode, as in the app"}
    for name, file, mask in (("close_up_photos", "isl", ~webcam),
                             ("webcam_framing", "isl_webcam", webcam)):
        total = len(np.load(DATA / f"{file}.npz")["labels"])
        result[name] = summary(true[mask], mode[mask], total)
        result[name]["accuracy_per_fold"] = [
            round((f["mode"] == f["true"])[f["webcam"] == (name == "webcam_framing")].mean(), 4)
            for f in folds]
        result[name]["accuracy_without_modes"] = round((anyp == true)[mask].mean(), 4)
    if (DATA / "external.npz").exists():
        e = np.load(DATA / "external.npz")
        result["other_people"] = summary(e["true"], e["mode"], external_total())
    text = json.dumps(result, indent=2, default=float)
    (ROOT / "training" / "results.json").write_text(text + "\n")
    print(text)


def external_total():
    return int(np.isin(np.load(DATA / "asl.npz")["labels"], list(EXTERNAL)).sum())


if __name__ == "__main__":
    main()
