import cv2
import mediapipe as mp
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

# Model location
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Configure the face landmarker
base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

# Initialize detector
with vision.FaceLandmarker.create_from_options(options) as detector:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not access webcam.")

    print("Ariex face detection started. Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Could not read webcam frame.")
                break

            # Mirror the webcam feed
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect facial landmarks
            timestamp_ms = time.monotonic_ns() // 1_000_000

            results = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # Draw landmarks
            if results.face_landmarks:
                for face_landmarks in results.face_landmarks:

                    drawing_utils.draw_landmarks(
                        image=rgb_frame,
                        landmark_list=face_landmarks,
                        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style()
                    )

                    drawing_utils.draw_landmarks(
                        image=rgb_frame,
                        landmark_list=face_landmarks,
                        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style()
                    )

                    drawing_utils.draw_landmarks(
                        image=rgb_frame,
                        landmark_list=face_landmarks,
                        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
                    )

                    drawing_utils.draw_landmarks(
                        image=rgb_frame,
                        landmark_list=face_landmarks,
                        connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style()
                    )

                cv2.putText(
                    rgb_frame,
                    "Face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            else:
                cv2.putText(
                    rgb_frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2
                )

            # Display result
            display_frame = cv2.cvtColor(
                rgb_frame,
                cv2.COLOR_RGB2BGR
            )

            cv2.imshow("Ariex - Face and Eye Tracking", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

print("Ariex stopped successfully.")