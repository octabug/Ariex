import cv2
import mediapipe as mp
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Model path
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

# Eye landmark indices
EYE_A = {
    "corners": [33, 133],
    "top": 159,
    "bottom": 145,
    "iris": 468
}

EYE_B = {
    "corners": [362, 263],
    "top": 386,
    "bottom": 374,
    "iris": 473
}

# Smooth measurements to reduce jitter
smoothed_values = {}

def get_eye_position(landmarks, eye, name):

    left_corner = landmarks[eye["corners"][0]]
    right_corner = landmarks[eye["corners"][1]]

    top = landmarks[eye["top"]]
    bottom = landmarks[eye["bottom"]]

    iris = landmarks[eye["iris"]]

    eye_left = min(left_corner.x, right_corner.x)
    eye_right = max(left_corner.x, right_corner.x)

    eye_top = min(top.y, bottom.y)
    eye_bottom = max(top.y, bottom.y)

    width = eye_right - eye_left
    height = eye_bottom - eye_top

    if width < 0.001 or height < 0.001:
        return None

    gaze_x = (iris.x - eye_left) / width
    gaze_y = (iris.y - eye_top) / height

    # Exponential moving average
    alpha = 0.25

    if name not in smoothed_values:
        smoothed_values[name] = (gaze_x, gaze_y)
    else:
        old_x, old_y = smoothed_values[name]

        gaze_x = alpha * gaze_x + (1 - alpha) * old_x
        gaze_y = alpha * gaze_y + (1 - alpha) * old_y

        smoothed_values[name] = (gaze_x, gaze_y)

    return gaze_x, gaze_y, iris


# Configure MediaPipe
base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

with vision.FaceLandmarker.create_from_options(options) as detector:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not access webcam.")

    print("Ariex eye tracking started. Press Q to quit.")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = time.monotonic_ns() // 1_000_000

            results = detector.detect_for_video(
                mp_image, timestamp_ms
            )

            h, w, _ = frame.shape

            if results.face_landmarks:

                landmarks = results.face_landmarks[0]

                for name, eye in [
                    ("Eye A", EYE_A),
                    ("Eye B", EYE_B)
                ]:

                    position = get_eye_position(
                        landmarks, eye, name
                    )

                    if position is None:
                        continue

                    gaze_x, gaze_y, iris = position

                    iris_x = int(iris.x * w)
                    iris_y = int(iris.y * h)

                    # Mark iris centre
                    cv2.circle(
                        frame,
                        (iris_x, iris_y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                    # Display measurements
                    text = (
                        f"{name}: X={gaze_x:.2f}, "
                        f"Y={gaze_y:.2f}"
                    )

                    y_position = 40 if name == "Eye A" else 80

                    cv2.putText(
                        frame,
                        text,
                        (20, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

            else:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "Ariex - Eye Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

print("Ariex eye tracking stopped.")