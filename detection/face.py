import cv2
import mediapipe as mp
import time

class FaceMonitor:
    def __init__(self, min_detection_confidence=0.5):
        self.mp_face = mp.solutions.face_detection
        self.detector = self.mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence
        )

        # State tracking
        self.last_seen_time = time.time()
        self.face_missing_duration = 0
        self.total_faces = 0

    def process(self, frame):
        """
        Process frame and return structured face data
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.detector.process(rgb)

        face_count = 0
        boxes = []

        if results.detections:
            face_count = len(results.detections)

            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape

                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)

                boxes.append((x, y, width, height))

            self.last_seen_time = time.time()
            self.face_missing_duration = 0

        else:
            # No face detected
            self.face_missing_duration = time.time() - self.last_seen_time

        self.total_faces = face_count

        return {
            "face_detected": face_count > 0,
            "face_count": face_count,
            "boxes": boxes,
            "missing_duration": round(self.face_missing_duration, 2)
        }

    def draw(self, frame, data):
        """
        Draw bounding boxes + info
        """
        for (x, y, w, h) in data["boxes"]:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        text = f"Faces: {data['face_count']}"
        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if not data["face_detected"]:
            cv2.putText(frame, "NO FACE DETECTED!",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)

        return frame