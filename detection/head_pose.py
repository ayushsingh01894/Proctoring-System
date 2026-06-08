import cv2
import mediapipe as mp
import numpy as np
import time

class HeadPoseEstimator:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True
        )

        self.last_forward_time = time.time()
        self.looking_away_duration = 0

    def process(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        output = {
            "looking_direction": "Unknown",
            "angles": (0, 0, 0),
            "away_duration": 0
        }

        if not results.multi_face_landmarks:
            self.looking_away_duration += 0.1
            output["looking_direction"] = "No Face"
            output["away_duration"] = round(self.looking_away_duration, 2)
            return output

        face_landmarks = results.multi_face_landmarks[0]

        # Key landmark indices (MediaPipe standard)
        indices = [33, 263, 1, 61, 291, 199]

        face_2d = []
        face_3d = []

        for idx in indices:
            lm = face_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)

            face_2d.append([x, y])
            face_3d.append([x, y, lm.z])

        face_2d = np.array(face_2d, dtype=np.float64)
        face_3d = np.array(face_3d, dtype=np.float64)

        # Camera matrix
        focal_length = w
        cam_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1]
        ])

        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, trans_vec = cv2.solvePnP(
            face_3d, face_2d, cam_matrix, dist_matrix
        )

        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        x_angle = angles[0] * 360
        y_angle = angles[1] * 360

        # Direction logic
        if y_angle < -10:
            direction = "Looking Left"
        elif y_angle > 10:
            direction = "Looking Right"
        elif x_angle < -10:
            direction = "Looking Down"
        elif x_angle > 10:
            direction = "Looking Up"
        else:
            direction = "Forward"

        # Time tracking
        if direction == "Forward":
            self.last_forward_time = time.time()
            self.looking_away_duration = 0
        else:
            self.looking_away_duration = time.time() - self.last_forward_time

        output["looking_direction"] = direction
        output["angles"] = (round(x_angle, 2), round(y_angle, 2))
        output["away_duration"] = round(self.looking_away_duration, 2)

        return output

    def draw(self, frame, data):
        text = f"{data['looking_direction']} | Away: {data['away_duration']}s"

        cv2.putText(frame, text, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 0, 0), 2)

        return frame