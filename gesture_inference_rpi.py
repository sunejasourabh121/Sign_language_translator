import cv2
import numpy as np
import json
import time

# ─── TFLite runtime (lightweight, no full TF needed on RPi) ───────────────────
try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    # Fallback if using full TF on RPi
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "asl_model.tflite"
LABELS_PATH = "class_labels.json"
IMG_SIZE    = 128
CONF_THRESH = 0.6          # minimum confidence to display prediction
# ──────────────────────────────────────────────────────────────────────────────

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
print("Loading TFLite model...")
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Reverse the class map: index -> label
with open(LABELS_PATH, "r") as f:
    class_map = json.load(f)
index_to_label = {v: k for k, v in class_map.items()}

print(f"Model loaded. {len(index_to_label)} classes.")
print("Press 'q' to quit.\n")

# ─── INFERENCE FUNCTION ───────────────────────────────────────────────────────
def predict(roi_bgr):
    """Preprocess ROI and run TFLite inference. Returns (label, confidence)."""
    img = cv2.resize(roi_bgr, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)          # shape: (1, 128, 128, 3)

    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]["index"])[0]
    top_idx = np.argmax(output)
    confidence = output[top_idx]
    label = index_to_label.get(top_idx, "?")
    return label, confidence

# ─── PREPROCESSING (same pipeline as gesture_test1.py) ────────────────────────
def preprocess_roi(roi):
    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    return thresh

# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

# Word/sentence building (same logic as reference project)
current_word     = ""
current_sentence = ""
last_label       = ""
label_count      = 0
blank_flag       = False
CONFIRM_FRAMES   = 50          # frames before a letter is accepted
BLANK_CLASS      = "nothing"   # Kaggle dataset uses 'nothing' for blank

fps_time = time.time()
fps      = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    # ── ROI (top-right, avoids face) ──────────────────────────────────────────
    x1 = int(0.65 * w)
    y1 = 50
    x2 = w - 20
    y2 = int(0.65 * w)

    roi = frame[y1:y2, x1:x2]

    # ── Preprocess + Predict ───────────────────────────────────────────────────
    thresh = preprocess_roi(roi)

    # Convert thresh back to BGR for model (model expects color input)
    roi_for_model = roi.copy()
    label, conf   = predict(roi_for_model)

    # ── Letter confirmation logic (from reference project) ────────────────────
    if conf >= CONF_THRESH:
        if label == last_label:
            label_count += 1
        else:
            label_count = 0
            last_label  = label

        if label_count >= CONFIRM_FRAMES:
            label_count = 0
            if label == BLANK_CLASS or label == "space":
                if not blank_flag:
                    blank_flag = True
                    if current_word:
                        current_sentence += " " + current_word
                        current_word = ""
                        if len(current_sentence) > 40:
                            current_sentence = ""
            elif label == "del":
                current_word = current_word[:-1]
                blank_flag   = False
            else:
                blank_flag    = False
                current_word += label

    # ── FPS ───────────────────────────────────────────────────────────────────
    fps = 1.0 / (time.time() - fps_time + 1e-6)
    fps_time = time.time()

    # ── Draw UI on frame ──────────────────────────────────────────────────────
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # Prediction box (bottom of ROI)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 120), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Labels
    color = (0, 255, 0) if conf >= CONF_THRESH else (0, 165, 255)
    cv2.putText(frame, f"Sign : {label} ({conf:.0%})",
                (10, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Word : {current_word}",
                (10, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Sent : {current_sentence}",
                (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}",
                (w - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

    # Progress bar for confirmation
    bar_w = int((label_count / CONFIRM_FRAMES) * (x2 - x1))
    cv2.rectangle(frame, (x1, y2 + 5), (x1 + bar_w, y2 + 15), (0, 255, 0), -1)
    cv2.rectangle(frame, (x1, y2 + 5), (x2, y2 + 15), (100, 100, 100), 1)

    # ── Show windows ──────────────────────────────────────────────────────────
    cv2.imshow("ASL Translator (RPi)", frame)
    cv2.imshow("Threshold View", thresh)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nFinal sentence: {current_sentence} {current_word}")
