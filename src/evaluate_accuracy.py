import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import joblib
import csv

from pathlib import Path
from openvino import Core
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from head_pose_openvino import HeadPoseEstimator


# =====================================
# CONFIGURATION
# =====================================

SCREEN_WIDTH = 1536
SCREEN_HEIGHT = 960

SETTLE_TIME = 1.5
COLLECTION_TIME = 3.0
SMOOTHING = 0.25

CALIBRATION_MODEL_PATH = "models/screen_calibration.joblib"

OUTPUT_PATH = Path("outputs/accuracy_evaluation.csv")

POINTS = [
    (0.10, 0.10),
    (0.50, 0.10),
    (0.90, 0.10),

    (0.10, 0.50),
    (0.50, 0.50),
    (0.90, 0.50),

    (0.10, 0.90),
    (0.50, 0.90),
    (0.90, 0.90)
]


# =====================================
# LOAD CALIBRATION MODEL
# =====================================

calibration_model = joblib.load(
    CALIBRATION_MODEL_PATH
)

print("Calibration model loaded!")


# =====================================
# LOAD MEDIAPIPE
# =====================================

base_options = python.BaseOptions(
    model_asset_path="models/face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)


# =====================================
# LOAD GAZE MODEL
# =====================================

core = Core()

model = core.read_model(
    "models/gaze-estimation-adas-0002/"
    "gaze-estimation-adas-0002.xml"
)

compiled_model = core.compile_model(
    model, "CPU"
)

print("Gaze model loaded!")


# =====================================
# LOAD HEAD POSE MODEL
# =====================================

head_pose_estimator = HeadPoseEstimator()


# =====================================
# LANDMARKS
# =====================================

LEFT_EYE = [
    33, 133, 159, 145, 160, 144, 158, 153
]

RIGHT_EYE = [
    362, 263, 386, 374, 385, 380, 387, 373
]


# =====================================
# EYE CROPPING
# =====================================

def crop_eye(frame, landmarks, indices):

    height, width = frame.shape[:2]

    points = np.array([
        [
            landmarks[i].x * width,
            landmarks[i].y * height
        ]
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


# =====================================
# PREPARE EYE INPUT
# =====================================

def prepare_eye_image(eye):

    eye = eye.astype(np.float32)

    eye = np.transpose(
        eye,
        (2, 0, 1)
    )

    return np.expand_dims(eye, axis=0)


# =====================================
# DRAW TARGET SCREEN
# =====================================

def draw_target(point_number, target_x, target_y, status):

    canvas = np.zeros(
        (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
        dtype=np.uint8
    )

    cv2.putText(
        canvas,
        "ARIEX - LIVE ACCURACY EVALUATION",
        (40, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        canvas,
        f"Target {point_number}/9",
        (40, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        canvas,
        status,
        (40, 145),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.circle(
        canvas,
        (target_x, target_y),
        18,
        (0, 255, 0),
        -1
    )

    cv2.circle(
        canvas,
        (target_x, target_y),
        30,
        (255, 255, 255),
        2
    )

    cv2.putText(
        canvas,
        "Look directly at the green target. Keep your head steady.",
        (40, SCREEN_HEIGHT - 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        1
    )

    return canvas


# =====================================
# CALCULATE METRICS
# =====================================

def calculate_metrics(rows):

    if not rows:
        print("No valid evaluation samples collected.")
        return

    errors_x = np.array([
        row["error_x"] for row in rows
    ])

    errors_y = np.array([
        row["error_y"] for row in rows
    ])

    distances = np.sqrt(
        errors_x ** 2 + errors_y ** 2
    )

    print("\n========== ARIEX ACCURACY REPORT ==========")

    print(f"Total samples: {len(rows)}")

    print(
        f"Mean absolute X error: "
        f"{np.mean(np.abs(errors_x)):.2f} pixels"
    )

    print(
        f"Mean absolute Y error: "
        f"{np.mean(np.abs(errors_y)):.2f} pixels"
    )

    print(
        f"Mean positional error: "
        f"{np.mean(distances):.2f} pixels"
    )

    print(
        f"Median positional error: "
        f"{np.median(distances):.2f} pixels"
    )

    print(
        f"90th percentile error: "
        f"{np.percentile(distances, 90):.2f} pixels"
    )

    print("\n========== PER-TARGET RESULTS ==========")

    for point in range(1, 10):

        target_rows = [
            row for row in rows
            if row["point"] == point
        ]

        if not target_rows:
            print(f"Point {point}: No samples")
            continue

        target_errors = [
            row["distance_error"]
            for row in target_rows
        ]

        print(
            f"Point {point}: "
            f"{np.mean(target_errors):.2f} pixels "
            f"({len(target_rows)} samples)"
        )


# =====================================
# WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")


# =====================================
# EVALUATION WINDOWS
# =====================================

cv2.namedWindow(
    "Ariex Evaluation",
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    "Ariex Evaluation",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

cv2.namedWindow("Ariex Webcam")


# =====================================
# MAIN EVALUATION
# =====================================

all_rows = []

smoothed_x = None
smoothed_y = None

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

print("\nStarting nine-point evaluation.")
print("Press Q to quit early.")


try:

    for point_index, (rx, ry) in enumerate(POINTS):

        point_number = point_index + 1

        target_x = int(rx * SCREEN_WIDTH)
        target_y = int(ry * SCREEN_HEIGHT)

        smoothed_x = None
        smoothed_y = None

        start_time = time.time()

        collection_start = (
            start_time + SETTLE_TIME
        )

        collection_end = (
            collection_start + COLLECTION_TIME
        )

        point_rows = []

        while time.time() < collection_end:

            ret, frame = cap.read()

            if not ret:
                continue

            # Keep webcam UNMIRRORED.

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = (
                time.monotonic_ns() // 1_000_000
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            current_time = time.time()

            elapsed = current_time - start_time

            if current_time < collection_start:
                status = (
                    f"Get ready... "
                    f"{SETTLE_TIME - elapsed:.1f}s"
                )
            else:
                status = (
                    f"Collecting... "
                    f"{collection_end - current_time:.1f}s"
                )

            screen = draw_target(
                point_number,
                target_x,
                target_y,
                status
            )

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                left_eye = crop_eye(
                    frame, landmarks, LEFT_EYE
                )

                right_eye = crop_eye(
                    frame, landmarks, RIGHT_EYE
                )

                head_pose = head_pose_estimator.estimate(
                    frame, landmarks
                )

                if (
                    left_eye is not None
                    and right_eye is not None
                    and head_pose is not None
                ):

                    yaw, pitch, roll = head_pose

                    left_input = prepare_eye_image(
                        left_eye
                    )

                    right_input = prepare_eye_image(
                        right_eye
                    )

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

                        gx, gy = gaze[0], gaze[1]

                        prediction = calibration_model.predict(
                               pd.DataFrame(
                                  [[gx, gy]],
                               columns=["gaze_x", "gaze_y"]
                                )
                        )[0]

                        predicted_x = float(
                            np.clip(
                                prediction[0],
                                0,
                                SCREEN_WIDTH - 1
                            )
                        )

                        predicted_y = float(
                            np.clip(
                                prediction[1],
                                0,
                                SCREEN_HEIGHT - 1
                            )
                        )

                        if smoothed_x is None:
                            smoothed_x = predicted_x
                            smoothed_y = predicted_y
                        else:
                            smoothed_x = (
                                SMOOTHING * predicted_x
                                + (1 - SMOOTHING) * smoothed_x
                            )

                            smoothed_y = (
                                SMOOTHING * predicted_y
                                + (1 - SMOOTHING) * smoothed_y
                            )

                        if current_time >= collection_start:

                            error_x = smoothed_x - target_x
                            error_y = smoothed_y - target_y

                            distance = np.sqrt(
                                error_x ** 2 + error_y ** 2
                            )

                            point_rows.append({
                                "point": point_number,
                                "target_x": target_x,
                                "target_y": target_y,
                                "predicted_x": smoothed_x,
                                "predicted_y": smoothed_y,
                                "gaze_x": float(gx),
                                "gaze_y": float(gy),
                                "error_x": error_x,
                                "error_y": error_y,
                                "distance_error": distance
                            })

                        # Draw predicted position on evaluation screen
                        dot_x = int(
                            smoothed_x
                        )

                        dot_y = int(
                            smoothed_y
                        )

                        cv2.circle(
                            screen,
                            (dot_x, dot_y),
                            12,
                            (255, 0, 0),
                            -1
                        )

                        cv2.putText(
                            frame,
                            f"Predicted X: {int(smoothed_x)}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Predicted Y: {int(smoothed_y)}",
                            (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Samples: {len(point_rows)}",
                            (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2
                        )

                cv2.imshow("Ariex Webcam", frame)

            else:

                cv2.putText(
                    screen,
                    "Face not detected",
                    (40, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("Ariex Evaluation", screen)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        all_rows.extend(point_rows)

        print(
            f"Point {point_number}/9 completed: "
            f"{len(point_rows)} samples"
        )

    # Save raw evaluation results
    if all_rows:

        with open(
            OUTPUT_PATH,
            "w",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=all_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(all_rows)

        print(f"\nSaved evaluation data: {OUTPUT_PATH}")

    calculate_metrics(all_rows)


except KeyboardInterrupt:

    print("\nEvaluation stopped by user.")

finally:

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()