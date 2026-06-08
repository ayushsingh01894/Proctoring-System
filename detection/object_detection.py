import cv2
import numpy as np

class ObjectDetector:
    def __init__(self, model_path="models/"):
        # Load class names
        with open(model_path + "coco.names", "r") as f:
            self.classes = [line.strip() for line in f.readlines()]

        # Load YOLO
        self.net = cv2.dnn.readNet(
            model_path + "yolov4-tiny.weights",
            model_path + "yolov4-tiny.cfg"
        )

        self.layer_names = self.net.getLayerNames()
        self.output_layers = [self.layer_names[i - 1]
                              for i in self.net.getUnconnectedOutLayers()]

        # Detection targets
        self.target_classes = ["person", "cell phone"]

    def process(self, frame):
        h, w, _ = frame.shape

        # Prepare input blob
        blob = cv2.dnn.blobFromImage(
            frame, 1/255.0, (416, 416),
            swapRB=True, crop=False
        )

        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)

        class_ids = []
        confidences = []
        boxes = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.5:
                    label = self.classes[class_id]

                    if label in self.target_classes:
                        center_x = int(detection[0] * w)
                        center_y = int(detection[1] * h)
                        width = int(detection[2] * w)
                        height = int(detection[3] * h)

                        x = int(center_x - width / 2)
                        y = int(center_y - height / 2)

                        boxes.append([x, y, width, height])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)

        # Non-Max Suppression
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

        persons = 0
        phones = 0
        final_boxes = []

        if len(indexes) > 0:
            for i in indexes.flatten():
                label = self.classes[class_ids[i]]

                if label == "person":
                    persons += 1
                elif label == "cell phone":
                    phones += 1

                final_boxes.append({
                    "label": label,
                    "box": boxes[i],
                    "confidence": confidences[i]
                })

        return {
            "person_count": persons,
            "phone_detected": phones > 0,
            "phone_count": phones,
            "detections": final_boxes
        }

    def draw(self, frame, data):
        for det in data["detections"]:
            x, y, w, h = det["box"]
            label = det["label"]
            conf = det["confidence"]

            color = (0, 255, 0) if label == "person" else (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 2)

        # Summary text
        text = f"Persons: {data['person_count']} | Phones: {data['phone_count']}"
        cv2.putText(frame, text, (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

        return frame