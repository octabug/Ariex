import cv2
import mediapipe as mp
import numpy as np
import time
import joblib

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

DISPLAY_SCALE = 0.5
SMOOTHING = 0.25

CALIBRATION_MODEL_PATH = "models/screen_calibration.joblib"
OUTPUT_PATH = Path("outputs/gaze_heatmap.png")

BLUR_STRENGTH = 51


# =====================================
# LOAD CALIBRATION MODEL
# =====================================

calibration_model = joblib.load(CALIBRATION_MODEL_PATH)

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

landmarker = vision.FaceLandmarker.create_from_options(options)


# =====================================
# LOAD OPENVINO MODELS
# =====================================

core = Core()

model = core.read_model(
    "models/gaze-estimation-adas-0002/"
    "gaze-estimation-adas-0002.xml"
)

compiled_model = core.compile_model(model, "CPU")

head_pose_estimator = HeadPoseEstimator()

print("Gaze and head-pose models loaded!")


# =====================================
# LANDMARKS
# =====================================

LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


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

    return cv2.resize(crop, (60, 60))


# =====================================
# PREPARE MODEL INPUT
# =====================================

def prepare_eye_image(eye):

    eye = eye.astype(np.float32)
    eye = np.transpose(eye, (2, 0, 1))

    return np.expand_dims(eye, axis=0)


# =====================================
# HEATMAP SETUP
# =====================================

display_width = int(SCREEN_WIDTH * DISPLAY_SCALE)
display_height = int(SCREEN_HEIGHT * DISPLAY_SCALE)

heatmap_accumulator = np.zeros(
    (display_height, display_width),
    dtype=np.float32
)

smoothed_x = None
smoothed_y = None

sample_count = 0

session_start = time.time()
previous_sample_time = None
total_tracking_time = 0.0


# =====================================
# WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")

print("\nAriex gaze heatmap started.")
print("Look around your screen naturally.")
print("Press Q to finish and save the heatmap.")
print("Press R to reset the heatmap.")


try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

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

                    gx, gy = gaze[0], gaze[1]

                    prediction = calibration_model.predict(
                        [[gx, gy]]
                    )[0]

                    screen_x = float(np.clip(
                        prediction[0],
                        0,
                        SCREEN_WIDTH - 1
                    ))

                    screen_y = float(np.clip(
                        prediction[1],
                        0,
                        SCREEN_HEIGHT - 1
                    ))

                    # Smooth gaze coordinates
                    if smoothed_x is None:

                        smoothed_x = screen_x
                        smoothed_y = screen_y

                    else:

                        smoothed_x = (
                            SMOOTHING * screen_x
                            + (1 - SMOOTHING) * smoothed_x
                        )

                        smoothed_y = (
                            SMOOTHING * screen_y
                            + (1 - SMOOTHING) * smoothed_y
                        )

                    # Convert to display coordinates
                    dot_x = int(smoothed_x * DISPLAY_SCALE)
                    dot_y = int(smoothed_y * DISPLAY_SCALE)

                    # =====================================
                    # ACCUMULATE GAZE DWELL TIME
                    # =====================================

                    current_time = time.time()

                    if previous_sample_time is not None:

                        delta_time = (
                            current_time - previous_sample_time
                        )

                        # Ignore unusually large time gaps
                        delta_time = min(delta_time, 0.1)

                        cv2.circle(
                            heatmap_accumulator,
                            (dot_x, dot_y),
                            5,
                            float(delta_time),
                            -1
                        )

                        total_tracking_time += delta_time

                    previous_sample_time = current_time
                    sample_count += 1

                    # =====================================
                    # WEBCAM INFORMATION
                    # =====================================

                    cv2.putText(
                        frame,
                        f"Samples: {sample_count}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Screen: ({int(smoothed_x)}, {int(smoothed_y)})",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                    cv2.imshow("Left Eye", left_eye)
                    cv2.imshow("Right Eye", right_eye)

        # =====================================
        # GENERATE LIVE HEATMAP
        # =====================================

        blurred = cv2.GaussianBlur(
            heatmap_accumulator,
            (BLUR_STRENGTH, BLUR_STRENGTH),
            0
        )

        if np.max(blurred) > 0:

            normalized = cv2.normalize(
                blurred,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            )

            normalized = normalized.astype(np.uint8)

            colored_heatmap = cv2.applyColorMap(
                normalized,
                cv2.COLORMAP_JET
            )

            colored_heatmap[normalized == 0] = 0

        else:

            colored_heatmap = np.zeros(
                (display_height, display_width, 3),
                dtype=np.uint8
            )

        # =====================================
        # SESSION INFORMATION
        # =====================================

        session_duration = time.time() - session_start

        cv2.putText(
            colored_heatmap,
            "ARIEX - GAZE HEATMAP",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.putText(
            colored_heatmap,
            f"Samples: {sample_count} | "
            f"Tracking: {total_tracking_time:.1f}s | "
            f"Session: {session_duration:.1f}s",
            (15, display_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Ariex - Gaze Heatmap",
            colored_heatmap
        )

        cv2.imshow(
            "Ariex - Webcam",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):

            heatmap_accumulator.fill(0)

            sample_count = 0
            smoothed_x = None
            smoothed_y = None

            previous_sample_time = None
            total_tracking_time = 0.0
            session_start = time.time()

            print("Heatmap reset!")


finally:

    # =====================================
    # SAVE FINAL HEATMAP
    # =====================================

    if total_tracking_time > 0:

        blurred = cv2.GaussianBlur(
            heatmap_accumulator,
            (BLUR_STRENGTH, BLUR_STRENGTH),
            0
        )

        normalized = cv2.normalize(
            blurred,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        final_heatmap = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        final_heatmap[normalized == 0] = 0

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(OUTPUT_PATH),
            final_heatmap
        )

        print(f"\nHeatmap saved to: {OUTPUT_PATH}")
        print(f"Total gaze samples: {sample_count}")
        print(
            f"Tracking duration: "
            f"{total_tracking_time:.2f} seconds"
        )
        print(
            f"Session duration: "
            f"{time.time() - session_start:.2f} seconds"
        )

    else:

        print("\nNot enough tracking time to save a heatmap.")

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()