import csv
import os

class Logger:
    def __init__(self):
        os.makedirs("logs", exist_ok=True)
        self.file = "logs/log.csv"

        if not os.path.exists(self.file):
            with open(self.file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Time", "Score", "Level", "Alerts"])

    def log(self, data):
        with open(self.file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                data["time"],
                data["score"],
                data["level"],
                ", ".join(data["alerts"])
            ])