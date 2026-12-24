import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


base_options = python.BaseOptions(
    model_asset_path="models/face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)


LEFT_EYE = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE = [362, 263, 386, 374, 385, 380, 387, 373]


def crop_eye(frame, landmarks, indices):
    height, width = frame.shape[:2]

    points = np.array([
        [landmarks[i].x * width, landmarks[i].y * height]
        for i in indices
    ], dtype=np.int32)

    x, y, w, h = cv2.boundingRect(points)

    # Add some padding around the eye
    pad_x = int(w * 0.25)
    pad_y = int(h * 0.50)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    eye_crop = frame[y1:y2, x1:x2]

    if eye_crop.size == 0:
        return None

    eye_crop = cv2.resize(eye_crop, (60, 60))

    return eye_crop


cap = cv2.VideoCapture(0)

print("Eye cropping started. Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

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

            left_eye = crop_eye(frame, landmarks, LEFT_EYE)
            right_eye = crop_eye(frame, landmarks, RIGHT_EYE)

            if left_eye is not None and right_eye is not None:
                cv2.imshow("Left Eye Crop", left_eye)
                cv2.imshow("Right Eye Crop", right_eye)

        cv2.imshow("Ariex - Eye Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()