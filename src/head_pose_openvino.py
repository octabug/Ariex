import cv2
import numpy as np
from openvino import Core


class HeadPoseEstimator:

    def __init__(self):
        core = Core()

        path = (
            "models/head-pose-estimation-adas-0001/"
            "head-pose-estimation-adas-0001.xml"
        )

        model = core.read_model(path)
        self.compiled = core.compile_model(model, "CPU")

        self.input = self.compiled.input("data")

        self.yaw_output = self.compiled.output("angle_y_fc")
        self.pitch_output = self.compiled.output("angle_p_fc")
        self.roll_output = self.compiled.output("angle_r_fc")

        print("OpenVINO head-pose estimator ready!")

    def estimate(self, frame, landmarks):

        height, width = frame.shape[:2]

        points = np.array([
            [lm.x * width, lm.y * height]
            for lm in landmarks
        ], dtype=np.int32)

        x, y, w, h = cv2.boundingRect(points)

        # Add padding around the face
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.15)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            return None

        face = cv2.resize(face, (60, 60))

        # BGR image, NCHW layout
        face = face.astype(np.float32)
        face = np.transpose(face, (2, 0, 1))
        face = np.expand_dims(face, axis=0)

        result = self.compiled({self.input: face})

        yaw = float(result[self.yaw_output][0][0])
        pitch = float(result[self.pitch_output][0][0])
        roll = float(result[self.roll_output][0][0])

        return yaw, pitch, roll