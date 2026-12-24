import cv2
import mediapipe as mp
import numpy as np
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Load MediaPipe Face Landmarker
base_options = python.BaseOptions(
    model_asset_path="models/face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

landmarker = vision.FaceLandmarker.create_from_options(options)


# Six facial landmarks used for head-pose estimation
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# Approximate 3D facial reference points (in arbitrary units)
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip
    (0.0, -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),  # Left eye corner
    (225.0, 170.0, -135.0),   # Right eye corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0)   # Right mouth corner
], dtype=np.float64)


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam.")

print("Head pose estimation started. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break



    height, width = frame.shape[:2]

    # Convert frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    timestamp_ms = time.monotonic_ns() // 1_000_000

    detection_result = landmarker.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if detection_result.face_landmarks:

        face_landmarks = detection_result.face_landmarks[0]

        image_points = np.array([
            (
                face_landmarks[i].x * width,
                face_landmarks[i].y * height
            )
            for i in LANDMARK_IDS
        ], dtype=np.float64)

        # Approximate camera intrinsic matrix
        focal_length = width

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion_coefficients = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:

            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

            angles = cv2.RQDecomp3x3(rotation_matrix)[0]

            pitch, yaw, roll = angles

            # Display estimated head-pose angles
            cv2.putText(
                frame,
                f"Pitch: {pitch:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Yaw: {yaw:.2f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Roll: {roll:.2f}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Draw the six landmarks used
            for point in image_points:
                x, y = point.astype(int)
                cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    cv2.imshow("Ariex - Head Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
landmarker.close()
cv2.destroyAllWindows()