import cv2
import time
import os
import winsound

from detection.face import FaceMonitor
from detection.head_pose import HeadPoseEstimator
from detection.object_detection import ObjectDetector
from analysis.behavior import BehaviorAnalyzer, draw_behavior


def main():
    cap = cv2.VideoCapture(0)

    # Initialize modules
    face_monitor = FaceMonitor()
    pose_estimator = HeadPoseEstimator()
    object_detector = ObjectDetector()
    behavior_analyzer = BehaviorAnalyzer()

    frame_count = 0

    # Create evidence folder
    os.makedirs("evidence", exist_ok=True)

    # Initialize object_data
    object_data = {
        "person_count": 0,
        "phone_detected": False,
        "phone_count": 0,
        "detections": []
    }

    
    last_saved_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        # 🔹 Face Detection
        face_data = face_monitor.process(frame)
        frame = face_monitor.draw(frame, face_data)

        # 🔹 Head Pose
        pose_data = pose_estimator.process(frame)
        frame = pose_estimator.draw(frame, pose_data)

        # 🔹 Object Detection
        if frame_count % 3 == 0:
            object_data = object_detector.process(frame)
        frame_count += 1

        frame = object_detector.draw(frame, object_data)

        # 🔹 Behavior Analysis
        behavior_data = behavior_analyzer.analyze(
            face_data, pose_data, object_data
        )

        frame = draw_behavior(frame, behavior_data)

        # 🔥 Evidence Capture (SMART)
        if behavior_data["risk_level"] == "HIGH":
            if time.time() - last_saved_time > 5:
                filename = f"evidence/frame_{int(time.time())}.jpg"
                cv2.imwrite(filename, frame)
                last_saved_time = time.time()

        # Show output
        cv2.imshow("AI Proctoring System", frame)

        # Exit key
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()