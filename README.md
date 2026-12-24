# Real-Time ASL Fingerspelling Translator

Translates American Sign Language (ASL) **fingerspelling** from a live camera feed into on-screen text and spoken words, running on a **Raspberry Pi 4** with no GPU. Hand tracking is done by MediaPipe, letters are classified by a Random Forest, and words are spoken by the offline Piper text-to-speech engine.

Built as a Project-Based Learning (PBL) capstone at Symbiosis Institute of Technology (SIT), Pune.

---

## Contents

1. [At a glance](#at-a-glance)
2. [How it works](#how-it-works)
3. [Repository contents](#repository-contents)
4. [Data and model](#data-and-model)
5. [Results](#results)
6. [Requirements](#requirements)
7. [Setup on the Raspberry Pi](#setup-on-the-raspberry-pi)
8. [Running](#running)
9. [Configuration reference](#configuration-reference)
10. [Reproducing the model](#reproducing-the-model)
11. [Known limitations](#known-limitations)
12. [Troubleshooting](#troubleshooting)
13. [Team](#team)
14. [Licence](#licence)
15. [Acknowledgements](#acknowledgements)

---

## At a glance

| | |
|---|---|
| Task | Static ASL fingerspelling, letter by letter, into words and sentences |
| Classes | 29: `A`-`Z`, `space`, `del`, `nothing` |
| Hand tracking | MediaPipe Hands, 1 hand, 21 landmarks |
| Features | 63 values per frame (21 landmarks x x/y/z, relative to the wrist) |
| Classifier | scikit-learn `RandomForestClassifier`, 200 trees, max depth 20 |
| Letter confirmation | Prediction confidence >= 0.6, held for 20 consecutive frames (`CONFIRM_FRAMES`) |
| Speech | Piper offline text-to-speech (`en_US-lessac-medium`) |
| Target hardware | Raspberry Pi 4 + a camera OpenCV can open at index 0 |
| Network needed at runtime | No |
| Held-out accuracy (landmarks) | 98.9% on Kaggle-derived landmarks, 96.7% on held-out webcam frames from the same session (see [Results](#results)) |
| Real-world accuracy | Not yet measured |

---

## How it works

```
Camera frame (640x480)
  |
  +-- every 3rd frame: resize to 320x240, convert BGR -> RGB
        |
        MediaPipe Hands (max 1 hand)  ->  21 landmarks (x, y, z)
        |
        Subtract the wrist landmark from every landmark  ->  63 features
        |
        Random Forest predict_proba  ->  label + confidence (+ top 3)
  |
  +-- every frame: confirmation logic
        confidence >= 0.6 and same label as previous frame, N frames in a row
        |
        letter appended to the current word / space / delete / word committed
        |
        committed word -> text panel + queued for text-to-speech
```

### Features

For each of the 21 MediaPipe hand landmarks the script takes `(x, y, z)` and subtracts the wrist landmark (landmark 0). This removes the position of the hand in the frame, so the model sees hand shape and not hand location. There is **no scale normalisation**, so the apparent size of the hand (distance from the camera) still affects the features. The same feature extraction is used when building the training data and at inference time.

```python
wrist = hand_lm.landmark[0]
row = [v for lm in hand_lm.landmark
         for v in (lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z)]   # 63 values
```

### Frame loop and performance choices

- Camera is opened at index `0`, 640x480, requested 30 fps, capture buffer size 1 (so the Pi does not process stale queued frames). The frame is used as captured, without mirroring.
- MediaPipe runs on **every 3rd frame**, on a **320x240 downscaled** copy. The last prediction and landmarks are cached and reused for the frames in between.
- The side panel background is pre-built once instead of blended per frame.
- Text-to-speech runs in a background thread so speaking never blocks the camera loop.

### Confirmation logic

State is updated on **every displayed frame** (not only on frames where MediaPipe ran), using the cached prediction.

- A prediction counts only if its confidence is **>= `CONF_THRESH` (0.6)**. Below that, the counter and last label reset.
- If the label equals the previous label the counter increments; a different label restarts the counter at 0. A letter is accepted once the counter reaches `CONFIRM_FRAMES` (20), then the counter resets to 0 (so holding the same sign keeps adding that letter every 20 frames).
- Because the prediction is cached for 3 frames at a time, 20 frames is about 7 fresh predictions in agreement.
- Time per letter is roughly `CONFIRM_FRAMES / displayed_fps` seconds (for example 20 frames at 30 fps is about 0.67 s). The on-screen fps counter shows the real rate.

What an accepted label does:

| Accepted label | Effect |
|---|---|
| `A`-`Z` | Appended to the current word |
| `del` | Removes the last letter of the current word |
| `space` | Commits the current word: appended to the sentence, spoken, word cleared |
| `nothing` | Commits the current word the same way, but only once until another label resets it (`blank_flag`) |

Other details:

- When **no hand is detected**, the cached label becomes `nothing` with confidence 0.0. Because 0.0 is below the threshold, this resets the counter and never confirms. So `nothing` only commits a word if the classifier predicts `nothing` with confidence >= 0.6 while a hand is visible.
- The sentence line is cleared when it grows beyond 45 characters.
- Keys: `q` quits, `r` resets the word, sentence and counter. On exit the full text is printed to the terminal.

### On-screen display

A dark side panel shows: the current predicted label (green when confidence >= 0.6, orange otherwise), its confidence, the top 3 predictions, the current word, the sentence, and the live fps. The top-left corner shows `Hand Detected` or `No Hand`, and MediaPipe landmarks are drawn over the hand.

### Text-to-speech

- For each committed word, a worker thread runs the Piper binary as a subprocess (`--model en_US-lessac-medium.onnx --output-raw --sentence-silence 0.1`, 10 s timeout) with the word on stdin.
- The raw 16-bit PCM it returns is written to a persistent `aplay` process (`-r 22050 -f S16_LE -c 1`), which uses the default ALSA output device. If `aplay` exits, it is restarted.
- `speak()` **drops the request if the queue is not empty**, so a word committed while another is still being spoken is not spoken.

### Startup checks

Before opening the camera the script checks that `CONF_THRESH` is between 0 and 1 and that `CONFIRM_FRAMES` and `PROCESS_EVERY` are at least 1. It then checks that the Piper binary, the Piper voice and both model files exist, and exits with install instructions or a clear error message if anything is missing.

---

## Repository contents

| Path | What it is |
|---|---|
| `inference_landmarks_piper_rpi4.py` | The real-time translator (main entry point) |
| `train/landmark_classifier.pkl` | Trained Random Forest (about 200 MB) |
| `train/label_encoder.pkl` | `LabelEncoder` for the 29 class names |
| `train/landmarks.csv` | Landmarks extracted from the Kaggle ASL Alphabet images (63,675 rows) |
| `train/landmark_data.csv` | Landmarks collected from the team's own webcam (7,531 rows) |
| `requirements.txt` | Python packages, with the non-pip system packages listed in comments |
| `.gitattributes` | Stores the large model and data files with Git LFS |
| `.gitignore` | Local files kept out of the repository |

---

## Data and model

### Class labels

29 classes, in the encoder's order: `A`-`Z`, `del`, `nothing`, `space`.

### Dataset 1: Kaggle ASL Alphabet (`train/landmarks.csv`)

- Source: the ASL Alphabet dataset on Kaggle (`grassknoted/asl-alphabet`), 29 class folders of 3,000 studio images each, 87,000 images in total.
- MediaPipe was run on every image (`static_image_mode=True`, 1 hand, `min_detection_confidence=0.5`); images with no detected hand were skipped. The images were **not** mirrored.
- Result: **63,675 rows** (about 73% of the images), 29 classes. Per-class rows range from 1,276 (`N`) to 2,876 (`F`); `nothing` has only 3 rows, `del` 1,700 and `space` 1,625.

### Dataset 2: own webcam data (`train/landmark_data.csv`)

- Collected with the author's webcam: 300 samples per key press, after a 3-second countdown, **mirrored** frame, MediaPipe `min_detection_confidence=0.7`, `min_tracking_confidence=0.5`. A sample is only saved on frames where a hand is detected.
- Result: **7,531 rows**, 26 classes.
  - 300 rows each for `B`-`I`, `K`-`P`, `R`-`W`, `Y`, `Z`, `space`.
  - `A` has 600 rows (two collection sessions).
  - `del` has 20 rows and `nothing` has 11 rows.
  - **`J`, `Q` and `X` have no webcam data.**
- Rows are stored in capture order: `A`, `B`, ... `Z`, then `nothing`, `del`, `space`, then a second `A` block.

### Training

- Kaggle rows plus the webcam rows **repeated 3 times** (`WEBCAM_REPEAT = 3`) to weight real-camera data more: 63,675 + 3 x 7,531 = 86,268 rows.
- Stratified 80/20 train/validation split (`random_state=42`), `LabelEncoder` on the labels.
- `RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)`.
- Saved as two pickles: `landmark_classifier.pkl` and `label_encoder.pkl`.
- The classifier was trained with **scikit-learn 1.7.2**. Use the same version when loading it.

---

## Results

Measured by retraining with the recipe above and holding out data the model had not seen (the shipped model was trained on a random split, so it was not itself held out):

| Held-out set | Accuracy |
|---|---|
| Kaggle landmarks, random 20% | **98.9%** |
| Webcam frames, last 20% of each capture block (1,506 rows) | **96.7%** (97.0% excluding `nothing` and `del`) |

- The Kaggle hold-out is a random split of one studio dataset.
- The webcam hold-out comes from the same recording session as the training frames. Weakest classes: `nothing` 0%, `del` 25%, `D` 58%, `Z` 78%.
- Not measured: accuracy with new users, backgrounds, lighting or cameras; end-to-end words per minute; frames per second on the Pi (the on-screen counter shows the live rate).

---

## Requirements

### Hardware

- Raspberry Pi 4
- A camera that OpenCV opens at index `0` (a USB webcam works)
- A display session (the script uses `cv2.imshow`)
- Audio output for the spoken words

### Software

| Component | Version / note |
|---|---|
| Python | 3.11 (Miniforge/conda on the Pi) |
| MediaPipe | 0.10.9 |
| scikit-learn | 1.7.2 (matches the saved model) |
| OpenCV | `opencv-python` |
| NumPy | any version compatible with the above |
| pandas | only for building the dataset and retraining |
| Piper | release `2023.11.14-2` (`piper_linux_aarch64.tar.gz`) plus the `en_US-lessac-medium` voice |
| `alsa-utils` | provides `aplay`, which plays Piper's output |
| Git LFS | only to clone the repository (the model and the Kaggle landmark file are stored with it) |

Install all Python packages from the repository folder:

```bash
pip install -r requirements.txt
```

The full list, including the system packages that `pip` cannot install, is in `requirements.txt`.

---

## Setup on the Raspberry Pi

### 1. Get the code and model files

The model and the Kaggle landmark file are stored with Git LFS, so install it before cloning:

```bash
sudo apt install git-lfs
git lfs install
git clone https://github.com/sunejasourabh121/Sign_language_translator.git
cd Sign_language_translator
```

The script loads `train/landmark_classifier.pkl` and `train/label_encoder.pkl` from the `train/` folder next to it, so nothing needs to be moved or edited.

### 2. Python environment

Raspberry Pi OS blocks system-wide `pip install` (`externally-managed-environment`) and its default Python is too new for MediaPipe 0.10.9. Use Miniforge:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
# restart the shell, then:
conda create -n asl python=3.11
conda activate asl
pip install -r requirements.txt          # run from the repository folder
```

### 3. Piper text-to-speech

```bash
mkdir -p ~/piper && cd ~/piper
wget https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_aarch64.tar.gz
tar -xzf piper_linux_aarch64.tar.gz          # creates ~/piper/piper/ ; the binary is ~/piper/piper/piper
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
sudo apt install alsa-utils
```

The script expects the binary at `~/piper/piper/piper` and the voice at `~/piper/en_US-lessac-medium.onnx`. If you install Piper elsewhere, edit `PIPER_EXE` and `PIPER_MODEL` at the top of the script.

### 4. Check speech output

```bash
echo "hello" | ~/piper/piper/piper --model ~/piper/en_US-lessac-medium.onnx --output-raw | aplay -r 22050 -f S16_LE -c 1
```

### 5. Check the camera

```bash
python -c "import cv2; c=cv2.VideoCapture(0); print(c.isOpened(), c.read()[0])"
```

---

## Running

```bash
conda activate asl
python inference_landmarks_piper_rpi4.py
```

1. Keep one hand in view of the camera and hold a letter steady until it is accepted (green label, then the letter appears in `Word:`).
2. Make the `space` sign and hold it to commit the word. The word moves to the sentence line and is spoken.
3. Make the `del` sign to remove the last letter.
4. Press `r` to reset, `q` to quit.

---

## Configuration reference

Constants at the top of `inference_landmarks_piper_rpi4.py`:

| Constant | Default | Meaning |
|---|---|---|
| `MODEL_PATH`, `ENCODER_PATH` | `train/` next to the script | Classifier and label encoder pickles |
| `PIPER_EXE` | `~/piper/piper/piper` | Piper binary |
| `PIPER_MODEL` | `~/piper/en_US-lessac-medium.onnx` | Piper voice file |
| `CONF_THRESH` | `0.6` | Minimum confidence for a prediction to count (0 to 1) |
| `CONFIRM_FRAMES` | `20` | Consecutive frames needed to accept a letter. Lower is faster but makes accidental letters more likely |
| `PROCESS_EVERY` | `3` | Run MediaPipe on every Nth frame |
| `PROC_W`, `PROC_H` | `320`, `240` | Size of the image sent to MediaPipe |
| `DISP_W`, `DISP_H` | `640`, `480` | Capture and display size |

Fixed in code:

| Setting | Value |
|---|---|
| MediaPipe | `static_image_mode=False`, `max_num_hands=1`, `min_detection_confidence=0.5`, `min_tracking_confidence=0.3` |
| Camera | index 0, 30 fps requested, buffer size 1, not mirrored |
| Sentence clear | when longer than 45 characters |
| Piper | `--sentence-silence 0.1`, 10 s timeout |
| `aplay` | 22,050 Hz, signed 16-bit little-endian, mono, default device |

---

## Reproducing the model

How the data and model were built:

1. **Extract landmarks from the Kaggle images.** Walk the 29 class folders in `asl_alphabet_train/asl_alphabet_train`, run MediaPipe in static-image mode (1 hand, 0.5 detection confidence), skip images with no hand, write 63 wrist-relative values and the folder name as `label` to `landmarks.csv`. Header: `x0,y0,z0,...,x20,y20,z20,label`.
2. **Collect webcam landmarks.** Live camera at 640x480, mirrored. Press a letter key to collect 300 samples of that letter after a 3-second countdown. Keys `0`, `1`, `2` collect `nothing`, `space`, `del`. Samples are appended to `landmark_data.csv` and are only recorded on frames where a hand is detected (so collecting `nothing` with no hand in view records nothing).
3. **Train.** Load both CSVs, repeat the webcam rows 3 times, stratified 80/20 split with seed 42, fit the Random Forest above, save the two pickles.

---

## Known limitations

**Behaviour**

- In practice a word is committed by holding the `space` sign. `nothing` rarely commits a word because it is barely represented in the training data, and removing the hand resets the counter instead of committing.
- Static letters only. `J` and `Z` involve motion in real ASL and are classified here from a single frame. This is fingerspelling, not full sign language translation.
- One hand only; MediaPipe handedness is not used.
- A word committed while another is still being spoken is not spoken (`speak()` drops it when busy).
- Features are translated to the wrist but not scaled, so distance from the camera matters.

**Data**

- Webcam data covers 26 of 29 classes: `J`, `Q` and `X` are missing, so they rely on studio images only.
- `nothing` has 3 Kaggle rows and 11 webcam rows. `del` has 20 webcam rows.
- The last 300 rows of `landmark_data.csv` are labelled `A` but look different from the first 300 `A` rows (the model labels about two thirds of them `space`), and the last third of the `space` block is classified as `F`. These look like drifted or mislabelled captures. Evaluated on its own webcam CSV the shipped model scores 94.3% overall, with `A` at 58.5%, `space` at 49.7%, and `del` and `nothing` at 0%. Every other letter is 100%.
- Only about 73% of the Kaggle images produced landmarks, and `M` and `N` lost the most.
- The webcam data was collected mirrored and the Kaggle data was not, while the live frame is not mirrored. If some letters are unreliable on a given camera, try mirroring the frame (`cv2.flip(frame, 1)`) before MediaPipe.

**Platform**

- The script needs a desktop session for `cv2.imshow`.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `error: externally-managed-environment` | Do not `pip install` into the system Python. Use the conda environment above |
| MediaPipe will not install on the Pi | Python is too new. Use Python 3.11 and `mediapipe==0.10.9` |
| `Piper binary not found at ...` | The binary is `~/piper/piper/piper` when the archive was extracted inside `~/piper`. Set `PIPER_EXE` to it, not to the folder |
| `Piper model not found at ...` | Download the `.onnx` and `.onnx.json` voice files into `~/piper/` |
| `Model file not found at ...` | The `train/` folder must sit next to the script and contain both `.pkl` files |
| Pickle load error, or the `.pkl` files are only a few hundred bytes | The files are Git LFS pointers. Run `git lfs install` and `git lfs pull` |
| scikit-learn version warnings when loading the pickle | The model was saved with 1.7.2. Install that version |
| `Error: Camera not found.` | Check the camera is connected and try another index in `cv2.VideoCapture(...)` |
| Laggy video on the Pi | Raise `PROCESS_EVERY`, keep `PROC_W/PROC_H` at 320x240, close other programs |
| Letters are wrong or flicker | Plain background, steady light, keep distance consistent, hold the sign steady; try mirroring the frame |
| Letters appear too slowly or too quickly | Change `CONFIRM_FRAMES` |

---

## Team

- **Sourabh Suneja** - [GitHub](https://github.com/sunejasourabh121) - [LinkedIn](https://www.linkedin.com/in/sunejasourabh)
- **Akshit Bansal**
- **Aaditya Parihar**

Faculty guide: Dr. Saurabh Nagar, Symbiosis Institute of Technology, Pune.

Contact: sunejasourabh121@gmail.com

---

## Licence

No licence has been chosen yet; all rights are reserved. Contact the author before reusing the code, data or model.

---

## Acknowledgements

- [MediaPipe](https://github.com/google/mediapipe) for hand landmark detection
- [scikit-learn](https://scikit-learn.org/) for the Random Forest
- [ASL Alphabet dataset on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) (`grassknoted/asl-alphabet`)
- [Piper](https://github.com/rhasspy/piper) and the `en_US-lessac-medium` voice from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices)
- [OpenCV](https://opencv.org/)
