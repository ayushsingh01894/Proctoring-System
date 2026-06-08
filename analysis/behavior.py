import time
import cv2
import winsound
from collections import deque


class BehaviorAnalyzer:
    def __init__(self):
        self.score_window = deque(maxlen=15)   # smaller window (balanced)
        self.last_alert_time = 0
        self.last_beep_time = 0


        self.warning_text = ""
        self.warning_time = 0

    def analyze(self, face_data, pose_data, object_data):
        score = 0
        alerts = []

        # -------------------------
        # 🎯 FACE CHECK
        # -------------------------
        if not face_data.get("face_detected", True):
            if face_data.get("missing_duration", 0) > 2:
                score += 60
                alerts.append("Face Not Visible")

        if face_data.get("face_count", 1) > 1:
            score += 70
            alerts.append("Multiple Faces")

        # -------------------------
        # 👁️ HEAD POSE (REALISTIC)
        # -------------------------
        direction = pose_data.get("looking_direction", "Forward")
        away_time = pose_data.get("away_duration", 0)

        if direction != "Forward":
            if away_time > 2:
                score += 60
                alerts.append("Looking Away")
            elif away_time > 1:
                score += 30   # warning level
            # <1 sec ignored (natural movement)

        # -------------------------
        # 📱 OBJECT DETECTION
        # -------------------------
        if object_data.get("phone_detected", False):
            score += 80
            alerts.append("Phone Detected")

        if object_data.get("person_count", 1) > 1:
            score += 70
            alerts.append("Multiple Persons")

        # -------------------------
        # 🧠 SMOOTHING (IMPORTANT)
        # -------------------------
        self.score_window.append(score)
        avg_score = sum(self.score_window) / len(self.score_window)

        final_score = int(min(avg_score, 100))

        # -------------------------
        # 🚨 RISK LEVEL (BALANCED)
        # -------------------------
        if final_score < 25:
            level = "LOW"
        elif final_score < 50:
            level = "MEDIUM"
        else:
            level = "HIGH"

        # -------------------------
        # 🔔 ALERT THROTTLING (SMART)
        # -------------------------
        current_time = time.time()

        if level == "MEDIUM" and alerts:
            self.warning_text = alerts[0]
            self.warning_time = current_time

        if level == "HIGH":
             self.warning_text = ""

        show_warning = False
        if current_time - self.warning_time < 2:
             show_warning = True

        
        return {
            "risk_score": final_score,
            "risk_level": level,
            "alerts": alerts,
            "show_warning": show_warning,
            "warning_text": self.warning_text
        }


# 🔊 Controlled beep
last_beep_time = 0


def draw_behavior(frame, behavior_data):
    global last_beep_time

    h, w, _ = frame.shape
    x, y = 10, h - 100

    text = f"Risk: {behavior_data['risk_score']} ({behavior_data['risk_level']})"

    color = (0, 255, 0)

    if behavior_data["risk_level"] == "MEDIUM":
        color = (0, 255, 255)

    elif behavior_data["risk_level"] == "HIGH":
        color = (0, 0, 255)

        current_time = time.time()
        if current_time - last_beep_time > 3:
            winsound.Beep(1000, 200)
            last_beep_time = current_time

    # Shadow
    cv2.putText(frame, text, (x+2, y+2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Alerts
    y += 30
    for alert in behavior_data["alerts"][:3]:
        cv2.putText(frame, f"- {alert}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += 25

    # Big alert box
    if behavior_data["risk_level"] == "HIGH" and behavior_data["alerts"]:
        alert_text = behavior_data["alerts"][0]

        cv2.rectangle(frame, (50, 150), (w-50, 250), (0, 0, 255), -1)

        (text_w, _), _ = cv2.getTextSize(alert_text,
                                         cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        text_x = (w - text_w) // 2

        cv2.putText(frame, alert_text, (text_x, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    return frame