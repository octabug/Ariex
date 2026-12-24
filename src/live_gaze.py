import cv2
import mediapipe as mp
import numpy as np
import time
import joblib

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


# =====================================
# LOAD CALIBRATION MODEL
# =====================================

calibration_model = joblib.load(CALIBRATION_MODEL_PATH)

print("Screen calibration model loaded!")


# =====================================
# LOAD MEDIAPIPE FACE LANDMARKER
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
# LOAD OPENVINO GAZE MODEL
# =====================================

core = Core()

model_path = (
    "models/gaze-estimation-adas-0002/"
    "gaze-estimation-adas-0002.xml"
)

model = core.read_model(model_path)
compiled_model = core.compile_model(model, "CPU")

print("Gaze model loaded!")


# =====================================
# LOAD HEAD POSE MODEL
# =====================================

head_pose_estimator = HeadPoseEstimator()


# =====================================
# LANDMARK DEFINITIONS
# =====================================

LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


# =====================================
# CROP EYE REGIONS
# =====================================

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


# =====================================
# PREPARE MODEL INPUT
# =====================================

def prepare_eye_image(eye):

    eye = eye.astype(np.float32)
    eye = np.transpose(eye, (2, 0, 1))
    eye = np.expand_dims(eye, axis=0)

    return eye


# =====================================
# GAZE DISPLAY
# =====================================

display_width = int(SCREEN_WIDTH * DISPLAY_SCALE)
display_height = int(SCREEN_HEIGHT * DISPLAY_SCALE)

gaze_display = np.zeros(
    (display_height, display_width, 3),
    dtype=np.uint8
)

smoothed_x = None
smoothed_y = None


# =====================================
# WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")

print("Ariex live gaze tracking started.")
print("Press Q to quit.")


try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Keep the camera UNMIRRORED,
        # matching the calibration data.

        height, width = frame.shape[:2]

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

                # Gaze inference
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

                    gx, gy, gz = gaze

                    # Predict screen coordinates
                    prediction = calibration_model.predict(
                        [[gx, gy]]
                    )[0]

                    screen_x = float(
                        np.clip(
                            prediction[0],
                            0,
                            SCREEN_WIDTH - 1
                        )
                    )

                    screen_y = float(
                        np.clip(
                            prediction[1],
                            0,
                            SCREEN_HEIGHT - 1
                        )
                    )

                    # Exponential moving average smoothing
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

                    # Update gaze display
                    gaze_display[:] = 0

                    dot_x = int(smoothed_x * DISPLAY_SCALE)
                    dot_y = int(smoothed_y * DISPLAY_SCALE)

                    cv2.circle(
                        gaze_display,
                        (dot_x, dot_y),
                        12,
                        (0, 255, 0),
                        -1
                    )

                    cv2.putText(
                        gaze_display,
                        "ARiex - Estimated Screen Gaze",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        1
                    )

                    # Camera information
                    cv2.putText(
                        frame,
                        f"Gaze X: {gx:.3f}  Gaze Y: {gy:.3f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Screen X: {int(smoothed_x)}",
                        (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Screen Y: {int(smoothed_y)}",
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Yaw: {yaw:.1f} Pitch: {pitch:.1f} Roll: {roll:.1f}",
                        (20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        2
                    )

                    cv2.imshow("Left Eye", left_eye)
                    cv2.imshow("Right Eye", right_eye)

        cv2.imshow(
            "Ariex - Webcam",
            frame
        )

        cv2.imshow(
            "Ariex - Screen Gaze",
            gaze_display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()