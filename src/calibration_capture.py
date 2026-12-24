import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
import time
import csv
import os
import shutil

from head_pose_openvino import HeadPoseEstimator
from openvino import Core
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -------------------------------
# Configuration
# -------------------------------

COLLECTION_TIME = 2.5
SETTLE_TIME = 0.8

POINTS = [
    (0.10, 0.10), (0.50, 0.10), (0.90, 0.10),
    (0.10, 0.50), (0.50, 0.50), (0.90, 0.50),
    (0.10, 0.90), (0.50, 0.90), (0.90, 0.90)
]


# -------------------------------
# Load Face Landmarker
# -------------------------------

base_options = python.BaseOptions(
    model_asset_path="models/face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)


# -------------------------------
# Load Gaze Model
# -------------------------------

core = Core()

model_path = (
    "models/gaze-estimation-adas-0002/"
    "gaze-estimation-adas-0002.xml"
)

model = core.read_model(model_path)
compiled_model = core.compile_model(model, "CPU")

print("Gaze model loaded!")

head_pose_estimator = HeadPoseEstimator()


# -------------------------------
# Landmark definitions
# -------------------------------

LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


# -------------------------------
# Eye cropping
# -------------------------------

def crop_eye(frame, landmarks, indices):

    height, width = frame.shape[:2]

    points = np.array([
        [landmarks[i].x * width,
         landmarks[i].y * height]
        for i in indices
    ], dtype=np.int32)

    x, y, w, h = cv2.boundingRect(points)

    pad_x = int(w * 0.25)
    pad_y = int(h * 0.50)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return cv2.resize(
        crop,
        (60, 60),
        interpolation=cv2.INTER_AREA
    )


# -------------------------------
# Prepare model input
# -------------------------------

def prepare_eye_image(eye):

    eye = eye.astype(np.float32)
    eye = np.transpose(eye, (2, 0, 1))

    return np.expand_dims(eye, axis=0)


# -------------------------------
# Webcam
# -------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    landmarker.close()
    raise RuntimeError("Could not access webcam.")


# -------------------------------
# Calibration interface
# -------------------------------

root = tk.Tk()
root.title("Ariex 9-Point Calibration")
root.attributes("-fullscreen", True)
root.configure(bg="#101820")

SCREEN_WIDTH = root.winfo_screenwidth()
SCREEN_HEIGHT = root.winfo_screenheight()

canvas = tk.Canvas(
    root,
    width=SCREEN_WIDTH,
    height=SCREEN_HEIGHT,
    bg="#101820",
    highlightthickness=0
)

canvas.pack(fill="both", expand=True)

point_radius = 12
current_point = 0
stage_start = time.monotonic()

samples = []
sample_counts = [0] * len(POINTS)
finished = False
closing = False


# -------------------------------
# Display target
# -------------------------------

def show_point(index):

    canvas.delete("all")

    x_ratio, y_ratio = POINTS[index]

    target_x = int(SCREEN_WIDTH * x_ratio)
    target_y = int(SCREEN_HEIGHT * y_ratio)

    canvas.create_text(
        SCREEN_WIDTH // 2,
        40,
        text=f"Calibration point {index + 1} / {len(POINTS)}",
        fill="white",
        font=("Arial", 20)
    )

    canvas.create_oval(
        target_x - point_radius,
        target_y - point_radius,
        target_x + point_radius,
        target_y + point_radius,
        fill="#00E5FF",
        outline=""
    )

    canvas.create_text(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT - 55,
        text="Keep your head still. Look directly at the dot using your eyes.",
        fill="white",
        font=("Arial", 15)
    )

    canvas.create_text(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT - 25,
        text="Avoid leaning or turning your head. Press ESC to cancel.",
        fill="#AAAAAA",
        font=("Arial", 11)
    )


# -------------------------------
# Save samples
# -------------------------------

def save_samples():

    os.makedirs("data", exist_ok=True)

    output_path = "data/calibration_data.csv"
    backup_path = "data/calibration_data_4point_backup.csv"

    # Preserve the previous calibration
    if os.path.exists(output_path):
        shutil.copy2(output_path, backup_path)
        print(f"Previous calibration backed up to: {backup_path}")

    fieldnames = [
        "point",
        "target_x",
        "target_y",
        "gaze_x",
        "gaze_y",
        "gaze_z",
        "yaw",
        "pitch",
        "roll",
        "timestamp"
    ]

    with open(output_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(samples)

    print("\n========== CALIBRATION COMPLETE ==========")

    for i, count in enumerate(sample_counts):
        print(f"Point {i + 1}: {count} samples")

    print(f"Total samples: {len(samples)}")
    print(f"Saved to: {output_path}")


# -------------------------------
# Finish calibration
# -------------------------------

def finish_calibration():

    global finished

    finished = True

    canvas.delete("all")

    canvas.create_text(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT // 2,
        text="9-point calibration complete!",
        fill="white",
        font=("Arial", 24)
    )

    save_samples()


# -------------------------------
# Main collection loop
# -------------------------------

def update():

    global current_point, stage_start

    if finished or closing:
        return

    ret, frame = cap.read()

    if not ret:
        root.after(10, update)
        return

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = time.monotonic_ns() // 1_000_000

    result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    elapsed = time.monotonic() - stage_start

    # Collect after the settling period
    if elapsed >= SETTLE_TIME:

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            left_eye = crop_eye(frame, landmarks, LEFT_EYE)
            right_eye = crop_eye(frame, landmarks, RIGHT_EYE)

            head_pose = head_pose_estimator.estimate(
                frame, landmarks
            )

            if (
                left_eye is not None
                and right_eye is not None
                and head_pose is not None
            ):

                yaw, pitch, roll = head_pose

                left_input = prepare_eye_image(left_eye)
                right_input = prepare_eye_image(right_eye)

                pose_input = np.array(
                    [[yaw, pitch, roll]],
                    dtype=np.float32
                )

                outputs = compiled_model({
                    "left_eye_image": left_input,
                    "right_eye_image": right_input,
                    "head_pose_angles": pose_input
                })

                gaze = outputs[
                    compiled_model.output(0)
                ][0].copy()

                norm = np.linalg.norm(gaze)

                if norm > 0:

                    gaze = gaze / norm
                    gaze[2] *= -1

                    x_ratio, y_ratio = POINTS[current_point]

                    samples.append({
                        "point": current_point + 1,
                        "target_x": int(SCREEN_WIDTH * x_ratio),
                        "target_y": int(SCREEN_HEIGHT * y_ratio),
                        "gaze_x": float(gaze[0]),
                        "gaze_y": float(gaze[1]),
                        "gaze_z": float(gaze[2]),
                        "yaw": float(yaw),
                        "pitch": float(pitch),
                        "roll": float(roll),
                        "timestamp": time.time()
                    })

                    sample_counts[current_point] += 1

    # Move to next target
    if elapsed >= SETTLE_TIME + COLLECTION_TIME:

        current_point += 1

        if current_point >= len(POINTS):
            finish_calibration()
            return

        stage_start = time.monotonic()
        show_point(current_point)

    cv2.imshow("Ariex - Webcam Preview", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        close_program()
        return

    root.after(1, update)


# -------------------------------
# Close program
# -------------------------------

def close_program(event=None):

    global closing

    if closing:
        return

    closing = True
    root.destroy()


root.bind("<Escape>", close_program)

show_point(current_point)

print("Starting 9-point calibration.")
print("Look directly at each dot.")
print("Keep your head still and move only your eyes.")
print("Press Q in the webcam window or ESC to cancel.")

root.after(100, update)
root.mainloop()


# -------------------------------
# Cleanup
# -------------------------------

cap.release()
landmarker.close()
cv2.destroyAllWindows()