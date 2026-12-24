import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time
import threading
import queue
import subprocess
import sys

# ─── CONFIG ───────────────────────────────────────────────────────────────────
# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH     = os.path.join(SCRIPT_DIR, "train", "landmark_classifier.pkl")
ENCODER_PATH   = os.path.join(SCRIPT_DIR, "train", "label_encoder.pkl")

PIPER_EXE      = os.path.expanduser("~/piper/piper/piper")          # path to piper binary
PIPER_MODEL    = os.path.expanduser("~/piper/en_US-lessac-medium.onnx")

CONF_THRESH    = 0.6
CONFIRM_FRAMES = 20
PROCESS_EVERY  = 3
PROC_W, PROC_H = 320, 240
DISP_W, DISP_H = 640, 480
# ──────────────────────────────────────────────────────────────────────────────

# ─── VALIDATION ───────────────────────────────────────────────────────────────
if not 0 <= CONF_THRESH <= 1:
    print(f"ERROR: CONF_THRESH must be between 0 and 1, got {CONF_THRESH}")
    sys.exit(1)

if CONFIRM_FRAMES < 1:
    print(f"ERROR: CONFIRM_FRAMES must be positive, got {CONFIRM_FRAMES}")
    sys.exit(1)

if PROCESS_EVERY < 1:
    print(f"ERROR: PROCESS_EVERY must be positive, got {PROCESS_EVERY}")
    sys.exit(1)

# ─── SANITY CHECK ─────────────────────────────────────────────────────────────
if not os.path.isfile(PIPER_EXE):
    print(f"ERROR: Piper binary not found at {PIPER_EXE}")
    print("Install guide:")
    print("  mkdir -p ~/piper && cd ~/piper")
    print("  wget https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_aarch64.tar.gz")
    print("  tar -xzf piper_linux_aarch64.tar.gz")
    print("  # Then download a voice model:")
    print("  wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx")
    print("  wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json")
    sys.exit(1)

if not os.path.isfile(PIPER_MODEL):
    print(f"ERROR: Piper model not found at {PIPER_MODEL}")
    print("Download it with:")
    print("  wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx -P ~/piper/")
    print("  wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json -P ~/piper/")
    sys.exit(1)

# Check if model files exist
if not os.path.isfile(MODEL_PATH):
    print(f"ERROR: Model file not found at {MODEL_PATH}")
    print("Please ensure the train/ directory contains landmark_classifier.pkl and label_encoder.pkl")
    sys.exit(1)

if not os.path.isfile(ENCODER_PATH):
    print(f"ERROR: Encoder file not found at {ENCODER_PATH}")
    print("Please ensure the train/ directory contains landmark_classifier.pkl and label_encoder.pkl")
    sys.exit(1)

# ─── MODEL ────────────────────────────────────────────────────────────────────
print("Loading model...")
with open(MODEL_PATH, "rb") as f:
    clf = pickle.load(f)
with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

print(f"Ready. {len(le.classes_)} classes.")
print("'r' = reset  |  'q' = quit\n")

# ─── PIPER TTS (non-blocking) ─────────────────────────────────────────────────
# Piper is called as a subprocess:
#   echo "hello" | piper --model model.onnx --output-raw | aplay -r 22050 -f S16_LE -c 1
# We keep a persistent aplay process open and pipe raw PCM into it to avoid
# the overhead of spawning a new process on every word.

tts_queue  = queue.Queue()
aplay_proc = None

def make_aplay():
    return subprocess.Popen(
        ["aplay", "-r", "22050", "-f", "S16_LE", "-c", "1", "-q"],
        stdin=subprocess.PIPE
    )

def tts_worker():
    global aplay_proc
    aplay_proc = make_aplay()

    while True:
        word = tts_queue.get()
        if word is None:            # sentinel → shut down
            break

        try:
            # Run piper, capture raw PCM output
            piper = subprocess.run(
                [PIPER_EXE,
                 "--model",      PIPER_MODEL,
                 "--output-raw",
                 "--sentence-silence", "0.1"],   # shorter pause after sentence
                input=word.encode(),
                capture_output=True,
                timeout=10
            )

            if piper.returncode == 0 and piper.stdout:
                # Feed raw audio straight to the already-open aplay process
                try:
                    aplay_proc.stdin.write(piper.stdout)
                    aplay_proc.stdin.flush()
                except BrokenPipeError:
                    # aplay died — restart it
                    aplay_proc = make_aplay()
                    aplay_proc.stdin.write(piper.stdout)
                    aplay_proc.stdin.flush()
            else:
                print(f"[TTS] Piper error: {piper.stderr.decode().strip()}")

        except subprocess.TimeoutExpired:
            print("[TTS] Piper timed out, skipping.")
        except Exception as e:
            print(f"[TTS] Unexpected error: {e}")

        tts_queue.task_done()

    # Cleanup
    try:
        aplay_proc.stdin.close()
        aplay_proc.wait(timeout=2)
    except Exception:
        aplay_proc.kill()

tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

def speak(word):
    """Queue a word for TTS. Drops if already busy to prevent backlog."""
    if tts_queue.empty():
        tts_queue.put(word)

# ─── MEDIAPIPE ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.3,
)

# ─── CAMERA ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISP_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISP_H)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Camera not found.")
    tts_queue.put(None)
    sys.exit(1)

# ─── STATE ────────────────────────────────────────────────────────────────────
current_word     = ""
current_sentence = ""
last_label       = ""
label_count      = 0
blank_flag       = False
frame_idx        = 0

cached_label     = "nothing"
cached_conf      = 0.0
cached_top3      = []
cached_landmarks = None

# Pre-built dark side-panel (avoids per-frame full-frame blend)
PANEL_X  = DISP_W - 220
panel_bg = np.zeros((DISP_H, DISP_W, 3), dtype=np.uint8)
panel_bg[:, PANEL_X - 10:] = (30, 30, 30)

fps_time = time.time()

# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1

    # ─── MEDIAPIPE (every N frames, on downscaled image) ─────────────────────
    if frame_idx % PROCESS_EVERY == 0:
        small  = cv2.resize(frame, (PROC_W, PROC_H))
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_lm          = result.multi_hand_landmarks[0]
            cached_landmarks = hand_lm

            wrist = hand_lm.landmark[0]
            row   = [v
                     for lm in hand_lm.landmark
                     for v in (lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z)]

            features     = np.array(row, dtype=np.float32).reshape(1, -1)
            proba        = clf.predict_proba(features)[0]
            top3_idx     = np.argsort(proba)[::-1][:3]
            cached_top3  = [(le.classes_[i], float(proba[i])) for i in top3_idx]
            cached_label = cached_top3[0][0]
            cached_conf  = cached_top3[0][1]
        else:
            cached_landmarks = None
            cached_label     = "nothing"
            cached_conf      = 0.0
            cached_top3      = []

    label = cached_label
    conf  = cached_conf
    top3  = cached_top3

    # ─── CONFIRMATION LOGIC ───────────────────────────────────────────────────
    if conf >= CONF_THRESH:
        if label == last_label:
            label_count += 1
        else:
            label_count = 0
            last_label  = label

        if label_count >= CONFIRM_FRAMES:
            label_count = 0
            if label == "nothing":
                if not blank_flag:
                    blank_flag = True
                    if current_word:
                        current_sentence = (current_sentence + " " + current_word).strip()
                        speak(current_word)
                        current_word = ""
                        if len(current_sentence) > 45:
                            current_sentence = ""
            elif label == "space":
                if current_word:
                    current_sentence = (current_sentence + " " + current_word).strip()
                    speak(current_word)
                    current_word = ""
                blank_flag = False
            elif label == "del":
                current_word = current_word[:-1]
                blank_flag   = False
            else:
                blank_flag    = False
                current_word += label
    else:
        label_count = 0
        last_label  = ""

    # ─── DRAW ─────────────────────────────────────────────────────────────────
    cv2.addWeighted(panel_bg, 0.6, frame, 0.4, 0, frame)

    if cached_landmarks:
        mp_draw.draw_landmarks(frame, cached_landmarks, mp_hands.HAND_CONNECTIONS)

    color = (0, 255, 80) if conf >= CONF_THRESH else (0, 100, 255)

    cv2.putText(frame, "ASL Translator",
                (PANEL_X, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.line(frame, (PANEL_X - 10, 38), (DISP_W, 38), (80, 80, 80), 1)

    cv2.putText(frame, label,
                (PANEL_X, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
    cv2.putText(frame, f"{conf:.0%}",
                (PANEL_X, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    for i, (lbl, c) in enumerate(top3):
        cv2.putText(frame, f"{lbl}: {c:.0%}",
                    (PANEL_X, 140 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    cv2.line(frame, (PANEL_X - 10, DISP_H - 100), (DISP_W, DISP_H - 100), (80, 80, 80), 1)
    cv2.putText(frame, f"Word: {current_word}",
                (PANEL_X, DISP_H - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, current_sentence,
                (PANEL_X, DISP_H - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    fps      = 1.0 / (time.time() - fps_time + 1e-6)
    fps_time = time.time()
    cv2.putText(frame, f"{fps:.0f}fps",
                (10, DISP_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)

    status_txt   = "Hand Detected" if cached_landmarks else "No Hand"
    status_color = (0, 255, 80)    if cached_landmarks else (0, 100, 255)
    cv2.putText(frame, status_txt, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1)

    cv2.imshow("ASL Translator", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        current_word     = ""
        current_sentence = ""
        label_count      = 0
        print("Reset.")

# ─── CLEANUP ──────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
hands.close()
tts_queue.put(None)     # signal TTS thread to exit cleanly
tts_thread.join(timeout=3)
print(f"\nOutput: {(current_sentence + ' ' + current_word).strip()}")