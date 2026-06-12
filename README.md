# ASL Translator (Raspberry Pi)

A real-time **American Sign Language (ASL) Translator** built using **OpenCV** and **TensorFlow Lite**, optimized for Raspberry Pi. The system detects hand signs from a webcam feed, predicts ASL alphabets using a trained `.tflite` model, and gradually builds words and sentences.

## Features

* Real-time ASL alphabet recognition
* TensorFlow Lite inference for fast execution on Raspberry Pi
* Live webcam feed with prediction overlay
* Automatic word and sentence formation
* Confirmation mechanism to reduce false predictions
* Delete and space gesture support
* Threshold visualization window for hand segmentation
* FPS monitoring
* Lightweight implementation without requiring full TensorFlow

---

## Project Structure

```
.
├── asl_model.tflite          # Trained TensorFlow Lite model
├── class_labels.json         # Label mapping file
├── main.py                   # Main application
└── README.md
```

---

## Requirements

Install the required dependencies:

```bash
pip install opencv-python numpy
```

For Raspberry Pi (recommended):

```bash
pip install tflite-runtime
```

If TensorFlow Lite runtime is unavailable:

```bash
pip install tensorflow
```

---

## Model Files

### `asl_model.tflite`

Contains the trained ASL classification model.

### `class_labels.json`

Maps class names to their corresponding indices.

Example:

```json
{
  "A": 0,
  "B": 1,
  "C": 2,
  "nothing": 27,
  "space": 28,
  "del": 29
}
```

---

## How It Works

### 1. Capture Frame

The webcam captures frames continuously and flips them horizontally for a mirror view.

### 2. Region of Interest (ROI)

A fixed box is placed in the top-right corner where the user performs hand gestures.

```
+----------------------+
|                      |
|        ROI           |
|                      |
+----------------------+
```

---

### 3. Image Preprocessing

The hand region undergoes:

* Grayscale conversion
* Gaussian blur
* Adaptive thresholding
* Morphological opening

This helps isolate the hand from the background.

---

### 4. TensorFlow Lite Inference

The ROI is:

1. Resized to 128×128
2. Converted from BGR to RGB
3. Normalized to [0,1]
4. Passed into the TensorFlow Lite model

The model outputs probabilities for all classes, and the class with the highest confidence is selected.

---

### 5. Letter Confirmation

To prevent accidental predictions, a sign must remain stable for multiple frames.

```
Detected Sign
      ↓
Same Prediction?
      ↓
Count Frames
      ↓
Reached Threshold?
      ↓
Accept Letter
```

By default:

```python
CONFIRM_FRAMES = 50
```

---

### 6. Word and Sentence Formation

Special classes are used:

| Gesture | Function                  |
| ------- | ------------------------- |
| nothing | Space between words       |
| space   | Space between words       |
| del     | Delete previous character |

Example:

```
Signs:
H → E → L → L → O → nothing → W → O → R → L → D

Output:
HELLO WORLD
```

---

## Running the Application

Start the program:

```bash
python main.py
```

Press:

```text
q
```

to quit the application.

---

## User Interface

The application displays:

* Live webcam feed
* ROI box
* Predicted sign and confidence
* Current word
* Current sentence
* FPS counter
* Confirmation progress bar
* Threshold view window

Example:

```
Sign : A (98%)
Word : HELLO
Sent : HOW ARE YOU
FPS : 23.4
```

---

## Configuration

Modify these parameters according to your requirements:

```python
MODEL_PATH  = "asl_model.tflite"
LABELS_PATH = "class_labels.json"
IMG_SIZE    = 128
CONF_THRESH = 0.6
CONFIRM_FRAMES = 50
BLANK_CLASS = "nothing"
```

### Confidence Threshold

```python
CONF_THRESH = 0.6
```

Minimum confidence required for displaying predictions.

### Confirmation Frames

```python
CONFIRM_FRAMES = 50
```

Number of consecutive frames needed before accepting a sign.

---

## Future Improvements

* MediaPipe hand tracking
* Dynamic gesture recognition
* Text-to-speech conversion
* Sentence correction using NLP
* Word prediction and autocomplete
* Support for complete sign language vocabularies
* GUI dashboard
* Mobile deployment

---

## Technologies Used

* Python
* OpenCV
* NumPy
* TensorFlow Lite
* Raspberry Pi
* Computer Vision

---

## Applications

* Communication aid for deaf and mute individuals
* Human-computer interaction
* Educational tools for learning ASL
* Assistive technology systems
* Real-time gesture-based interfaces

---

## Controls

| Key | Action           |
| --- | ---------------- |
| q   | Quit application |

---

## License

This project is open-source and available under the MIT License.
