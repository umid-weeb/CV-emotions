# CV-Emotions

[![Smoke tests](https://github.com/umid-weeb/CV-emotions/actions/workflows/smoke.yml/badge.svg)](https://github.com/umid-weeb/CV-emotions/actions/workflows/smoke.yml) [O‘zbekcha qo‘llanma](README.uz.md)

A real-time facial **expression** classifier built for a university AI course. I trained a small PyTorch CNN from random weights and integrated it into a browser-based camera demo on macOS. The app predicts one of four visible expressions; it does not infer how someone actually feels.

| Happy | Neutral | Angry | Sad |
| :---: | :---: | :---: | :---: |
| ![Happy animation](train/expression_gifs/happy.gif) | ![Neutral animation](train/expression_gifs/neutral.gif) | ![Angry animation](train/expression_gifs/angry.gif) | ![Sad animation](train/expression_gifs/sad.gif) |

*These are the dashboard’s output animations, not training images.*

## How it works

```text
Browser camera → Apple Vision face box → 32 × 32 grayscale crop
               → CameraCNNv2 → four class scores → label and animation
```

- **Model:** Three convolutional blocks and a four-output head, with **130,556 trainable parameters**. No pretrained weights were used for expression classification. Apple Vision only finds the face box.
- **Training:** 3,047 examples, batch size 64, 90 epochs. Validation selected epoch 46. The public repo includes the selected checkpoint.
- **Interface:** The camera view mirrors like a selfie camera. It shows the predicted label above the face, an expression animation, and live FPS and prediction-response timing. Normal demo mode does not save camera frames; processing stays on localhost.

## Evaluation

| FER-2013 held-out subset | Correct / total |
| --- | ---: |
| Overall | **170 / 300 (56.7%)** |
| Happy | 49 / 75 |
| Neutral | 15 / 75 |
| Angry | 54 / 75 |
| Sad | 52 / 75 |

Neutral was the weakest class. A separate classroom check was 5/11 on held-out footage sources, **not** on a verified person-independent split. On-screen scores are not test accuracy. See the [model card](docs/MODEL_CARD.md) for the split, caveats, and what is needed to reproduce the training.

## Run on macOS

Requires Python 3.12 and Xcode Command Line Tools (`xcode-select --install` if needed).

```bash
git clone https://github.com/umid-weeb/CV-emotions.git
cd CV-emotions
python3.12 -m venv train/.venv
train/.venv/bin/python -m pip install -r requirements.txt
swiftc -O train/face_detector.swift -o train/face_detector
train/.venv/bin/python train/camera_app.py
```

Open [localhost:8765](http://127.0.0.1:8765), start the camera, and grant browser permission. The dashboard runs with the included checkpoint, so no dataset download or retraining is required.

To run the checkpoint, camera API, and animation smoke tests without a webcam or the Swift helper:

```bash
train/.venv/bin/python -m unittest discover -s tests -v
```

| File | Role |
| --- | --- |
| [`train/model_v2.py`](train/model_v2.py) | CNN architecture |
| [`train/train_full90.py`](train/train_full90.py) | Training, validation selection, and held-out evaluation |
| [`train/camera_app.py`](train/camera_app.py) · [`train/camera.html`](train/camera.html) | Local API and dashboard |
| [`train/run90/result.json`](train/run90/result.json) | Aggregate metrics and training history |
| [`data/`](data/README.md) | FER-2013 provenance; classroom media is not published |
