# Sign Language to Speech

Fingerspell in **Indian Sign Language** in front of a webcam and the browser
types it and says it aloud.

**[Try the live demo](https://vasu-rocks.github.io/Sign-Language-to-Speech-Conversion/)**
(no camera? use a photo of a sign)

![Sign guide showing the hand position for each letter](docs/sign-guide.jpg)

## What it does

- Recognises 35 still signs: A–Z and 1–9, including two-handed letters
- Builds words as you hold each sign, and speaks each word when you pause
- Practice mode asks for a sign and checks yours
- Runs entirely in the browser, so camera video never leaves your device

## How it works

```
webcam -> MediaPipe hand landmarks -> 170 features -> small neural network -> text -> speech
          (21 points per hand)        (position and   (32,000 weights)        hold to   Web Speech
                                       size removed)                          type      API
```

The first version ([`legacy/`](legacy)) ran an image CNN over every window of
every frame, which was too slow for live video. Using hand landmarks makes the
classifier tiny and removes the background from the problem.

`2` and `V` are the same handshape in ISL, so you choose Letters or Numbers.

## Accuracy

| Test | Images | Correct when a hand is found | Counting missed hands as errors |
| --- | --- | --- | --- |
| Close-up photos, held-out video blocks | 14,000 | 97.6% | 97.0% |
| Same photos, placed as in a webcam frame | 10,500 | 95.2% | 90.7% |
| Different people's hands, 9 signs only | 630 | 92.6% | 83.0% |

Per-sign results are in [`training/results.json`](training/results.json).

**How these were measured**

- The dataset is continuous video, so neighbouring frames are almost identical.
  A random split would leak test images into training. I used 5 folds, each
  holding out one continuous block per sign with a gap around it.
- The dataset may contain very few signers, so the first two rows say little
  about new people. The third row uses an American Sign Language set, limited to
  handshapes that match an ISL sign. I looked at this set while improving the
  model, so treat it as a guide rather than a clean final test.

**Known limits**

- Weakest signs in webcam framing: Q (65%), B, G, D, Z and E (83–86%). The hands
  overlap and the tracker often loses one.
- It has not been measured on live signers, or with deaf ISL users.
- Still handshapes only: no moving signs, words or grammar.
- It always picks one of the known signs, so other gestures can be misread.

## Run it locally

The app is a static page with no build step:

```bash
python -m http.server 8000 --directory web
```

Then open <http://localhost:8000>. An internet connection is needed the first
time, to load MediaPipe.

## Tests

```bash
python -m pytest -q                # features and model, in Python
node --test tests/web.test.mjs     # the same cases in JavaScript, plus typing logic
```

The features exist in both Python (training) and JavaScript (app). Shared test
cases check that both give the same numbers. GitHub Actions runs everything and
deploys `web/` when `main` passes.

## Retrain

You need a folder of images with one sub-folder per sign (Python 3.12):

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m training.extract_landmarks --images DATASET --out data/isl.npz
python -m training.extract_landmarks --images DATASET --out data/isl_webcam.npz --webcam --step 4
python -m training.train --fold 0  # repeat for folds 1 to 4
python -m training.train --final
python -m training.train --report
python -m training.export_guide
python -m tests.make_fixture
```

## Credits

- Hand tracking: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) by Google (Apache 2.0)
- Different-people check: ASL images from [MonzerDev/Real-Time-Sign-Language-Recognition](https://github.com/MonzerDev/Real-Time-Sign-Language-Recognition)

No dataset photos are included in this repository, only hand landmark points.
