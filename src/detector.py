
from ultralytics import YOLO
import cv2
from pathlib import Path

class HazardDetector:
    def __init__(self, smoke_model_path, flood_model_path, conf=0.25):
        self.conf = conf
        self.smoke_model = self._load_model(smoke_model_path)
        self.flood_model = self._load_model(flood_model_path)

    def _load_model(self, model_path):
        if Path(model_path).exists():
            return YOLO(model_path)
        else:
            print(f"Warning: {model_path} not found. Using yolov8n.pt only for pipeline testing.")
            return YOLO("yolov8n.pt")

    def detect(self, frame):
        alerts = {
            "smoke": False,
            "flood": False,
            "detections": []
        }

        smoke_results = self.smoke_model(frame, conf=self.conf, verbose=False)
        flood_results = self.flood_model(frame, conf=self.conf, verbose=False)

        frame = self._draw_results(frame, smoke_results, "SMOKE", alerts, "smoke")
        frame = self._draw_results(frame, flood_results, "FLOOD", alerts, "flood")

        return frame, alerts

    def _draw_results(self, frame, results, label_prefix, alerts, alert_type):
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])

                if conf < self.conf:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                alerts[alert_type] = True
                alerts["detections"].append({
                    "type": alert_type,
                    "confidence": round(conf, 2),
                    "bbox": [x1, y1, x2, y2]
                })

                color = (0, 0, 255) if alert_type == "smoke" else (255, 0, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    f"{label_prefix}: {conf:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        return frame
