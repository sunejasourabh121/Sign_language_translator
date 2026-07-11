# Real-Time ASL Sign Language Translator

> An offline, edge-deployed system that translates American Sign Language (ASL) fingerspelling into text and speech in real time — running entirely on a Raspberry Pi 4 with no GPU or internet connection required.

**Patent Disclosure Pending — April 2026**

---

## Demo

> _Add a GIF or screenshot here — even a 5-second screen recording goes a long way._
> `![Demo GIF](assets/demo.gif)`

---

## Overview

This project makes ASL fingerspelling accessible in environments where connectivity and cost are barriers — hospitals, schools, and public-service counters. It recognises **29 gesture classes** (A–Z + 3 control gestures) and converts them to text and speech, all on hardware costing under ₹5,000 (~USD 60).

| Metric | Value |
|---|---|
| Gesture classes | 29 (A–Z + SPACE, DELETE, NOTHING) |
| Validation accuracy | ~98% |
| Inference speed | 15–20 fps |
| Hardware | Raspberry Pi 4 + webcam |
| Hardware cost | < ₹5,000 (~USD 60) |
| Internet required | No |
| GPU required | No |

---

## How It Works

```
Webcam feed
    └── MediaPipe Hands → 21 landmarks (x, y, z)
            └── Wrist-relative normalisation → 63 features
                    └── CLAHE preprocessing (LAB colour space)
                            └── Random Forest classifier (200 trees)
                                    └── 45-frame confidence gate (60% threshold)
                                            └── Text output + gTTS offline speech
```

### Key design decisions

**CLAHE preprocessing in LAB colour space**
Converts frames to LAB before applying Contrast Limited Adaptive Histogram Equalisation. This makes predictions robust to background clutter, lighting variation, and skin tone diversity — a critical requirement for real-world deployment.

**Wrist-relative landmark normalisation**
MediaPipe returns 21 hand landmarks (63 x/y/z values). Normalising relative to the wrist removes positional variance — the model learns gesture shape, not hand position in frame.

**Domain gap fix via weighted sampling**
The base dataset used studio-captured images. Real webcam footage looks different. Custom webcam-captured samples were added and weighted 3× during training to bridge this gap, lifting real-world accuracy significantly.

**45-frame confidence gate**
A gesture is only registered when the model outputs ≥60% confidence for 45 consecutive frames. This suppresses false positives caused by hand tremor and transition frames between gestures.

**Offline TTS**
Audio is pre-cached using gTTS and played via pygame — no network call at inference time, eliminating cloud latency entirely.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Hand tracking | MediaPipe Hands |
| Image processing | OpenCV, CLAHE (LAB colour space) |
| Classification | scikit-learn — Random Forest (200 trees) |
| Text-to-speech | gTTS (pre-cached) + pygame |
| Hardware | Raspberry Pi 4, Pi Camera Module / USB webcam |
| OS | Raspberry Pi OS (embedded Linux) |
| Language | Python 3 |

---

## Dataset

- **87,000 images** total across 29 classes
- Studio-captured base dataset
- Custom webcam-captured images (weighted 3× in training) to close the studio-to-real-world domain gap
- Preprocessing: CLAHE in LAB colour space, wrist-relative landmark normalisation

---

## Installation

### Requirements

- Raspberry Pi 4 (2GB RAM minimum recommended)
- USB webcam or Pi Camera Module
- Python 3.7+

### Setup

```bash
# Clone the repo
git clone https://github.com/sunejasourabh121/Sign_language_translator.git
cd Sign_language_translator

# Install dependencies
pip install -r requirements.txt

# Run the translator
python main.py
```

### Dependencies

```
mediapipe
opencv-python
scikit-learn
gtts
pygame
numpy
```

> Add a `requirements.txt` to the repo with the above — makes setup one command.

---

## Project Structure

```
Sign_language_translator/
├── main.py               # Entry point — runs the real-time translator
├── model/
│   ├── train.py          # Model training script
│   └── classifier.pkl    # Saved Random Forest model
├── data/
│   └── collect.py        # Data collection script (webcam)
├── utils/
│   ├── preprocessing.py  # CLAHE + landmark normalisation
│   └── tts_cache/        # Pre-cached gTTS audio files
├── requirements.txt
└── README.md
```

> Update this tree to match your actual file structure.

---

## Results

| Class split | Accuracy |
|---|---|
| Validation | ~98% |
| Real-world (webcam) | Testing ongoing |

Confusion matrix and per-class accuracy plots — _add if available._

---

## Real-World Impact

India has approximately **18 million deaf and hard-of-hearing people**. Most assistive communication tools require smartphones, internet connectivity, or expensive hardware — making them inaccessible in rural hospitals, government counters, and underfunded schools.

This system runs on a ₹5,000 device with no ongoing costs, no connectivity dependency, and no cloud vendor lock-in.

---

## Team

Built by a team of 3 as part of a research project at **Symbiosis Institute of Technology, Pune**.

- **Sourabh Suneja** — [LinkedIn](https://www.linkedin.com/in/sunejasourabh) · [GitHub](https://github.com/sunejasourabh121)

> Add your teammates here if they're okay with it.

---

## Patent

A patent disclosure for this work was filed in **April 2026** and is currently pending.

---

## License

This project is currently unlicensed pending patent proceedings. Contact [sunejasourabh121@gmail.com](mailto:sunejasourabh121@gmail.com) for enquiries.

---

## Acknowledgements

- [MediaPipe](https://github.com/google/mediapipe) — Google's hand landmark detection framework
- [scikit-learn](https://scikit-learn.org/) — Random Forest implementation
- [gTTS](https://github.com/pndurette/gTTS) — Google Text-to-Speech Python library
