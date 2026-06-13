
import streamlit as st
import cv2
import tempfile
import time
import pandas as pd
from pathlib import Path
from ultralytics import YOLO


# -----------------------------
# Detector class
# -----------------------------
class HazardDetector:
    def __init__(self, smoke_model_path, flood_model_path, conf=0.25):
        self.conf = conf
        self.smoke_model = YOLO(smoke_model_path)
        self.flood_model = YOLO(flood_model_path)

    def detect(self, frame):
        alerts = {
            "smoke": False,
            "flood": False,
            "detections": []
        }

        smoke_results = self.smoke_model(frame, conf=self.conf, verbose=False)
        flood_results = self.flood_model(frame, conf=self.conf, verbose=False)

        frame = self.draw_results(frame, smoke_results, "SMOKE", "smoke", alerts)
        frame = self.draw_results(frame, flood_results, "FLOOD", "flood", alerts)

        return frame, alerts

    def draw_results(self, frame, results, label_text, alert_type, alerts):
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])

                if confidence < self.conf:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                alerts[alert_type] = True
                alerts["detections"].append({
                    "type": alert_type,
                    "confidence": round(confidence, 2),
                    "bbox": [x1, y1, x2, y2]
                })

                color = (0, 0, 255) if alert_type == "smoke" else (255, 0, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                cv2.putText(
                    frame,
                    f"{label_text}: {confidence:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        return frame


# -----------------------------
# Alert logic
# -----------------------------
def get_system_status(alerts):
    if alerts["smoke"] and alerts["flood"]:
        return "CRITICAL", "Smoke and Flood Detected"

    if alerts["smoke"]:
        return "WARNING", "Smoke Detected"

    if alerts["flood"]:
        return "WARNING", "Flood Detected"

    return "NORMAL", "No Hazard Detected"


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="AI Smoke and Flood Detection",
    layout="wide"
)

st.title("AI Smoke and Flood Detection System")
st.write("Proof-of-concept web application for real-time smoke and flood detection from video streams.")

st.sidebar.header("Settings")

conf = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.25,
    step=0.05
)

mode = st.sidebar.radio(
    "Select Input Mode",
    ["Upload Video", "Webcam"]
)

smoke_model_path = "models/smoke.pt"
flood_model_path = "models/flood.pt"

if not Path(smoke_model_path).exists():
    st.error("models/smoke.pt not found")

if not Path(flood_model_path).exists():
    st.error("models/flood.pt not found")

detector = HazardDetector(
    smoke_model_path=smoke_model_path,
    flood_model_path=flood_model_path,
    conf=conf
)

col_video, col_dashboard = st.columns([2, 1])

video_placeholder = col_video.empty()
status_placeholder = col_dashboard.empty()
metrics_placeholder = col_dashboard.empty()
table_placeholder = col_dashboard.empty()


def display_dashboard(alerts, frame_count, total_alerts, start_time, detection_log):
    status, message = get_system_status(alerts)
    fps = frame_count / max(time.time() - start_time, 1)

    status_placeholder.subheader("System Status")

    if status == "CRITICAL":
        status_placeholder.error(message)
    elif status == "WARNING":
        status_placeholder.warning(message)
    else:
        status_placeholder.success(message)

    metrics_placeholder.metric("FPS", f"{fps:.2f}")
    metrics_placeholder.metric("Total Alert Frames", total_alerts)
    metrics_placeholder.metric("Smoke", "YES" if alerts["smoke"] else "NO")
    metrics_placeholder.metric("Flood", "YES" if alerts["flood"] else "NO")

    if detection_log:
        table_placeholder.subheader("Recent Detections")
        table_placeholder.dataframe(
            pd.DataFrame(detection_log[-10:]),
            use_container_width=True
        )


# -----------------------------
# Upload video mode
# -----------------------------
if mode == "Upload Video":
    uploaded_video = st.file_uploader(
        "Upload a video file",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video:
        temp_file = tempfile.NamedTemporaryFile(delete=False)
        temp_file.write(uploaded_video.read())

        cap = cv2.VideoCapture(temp_file.name)

        total_alerts = 0
        frame_count = 0
        detection_log = []
        start_time = time.time()

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            processed_frame, alerts = detector.detect(frame)

            if alerts["smoke"] or alerts["flood"]:
                total_alerts += 1

            for det in alerts["detections"]:
                det["frame"] = frame_count
                detection_log.append(det)

            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

            video_placeholder.image(
                processed_frame,
                channels="RGB",
                use_container_width=True
            )

            display_dashboard(
                alerts,
                frame_count,
                total_alerts,
                start_time,
                detection_log
            )

        cap.release()
        st.success("Video processing complete.")


# -----------------------------
# Webcam mode
# -----------------------------
elif mode == "Webcam":
    st.warning("For a reliable demo, uploaded sample videos are recommended.")

    run_webcam = st.checkbox("Start Webcam")

    if run_webcam:
        cap = cv2.VideoCapture(0)

        total_alerts = 0
        frame_count = 0
        detection_log = []
        start_time = time.time()

        while True:
            ret, frame = cap.read()

            if not ret:
                st.error("Could not read from webcam.")
                break

            frame_count += 1

            processed_frame, alerts = detector.detect(frame)

            if alerts["smoke"] or alerts["flood"]:
                total_alerts += 1

            for det in alerts["detections"]:
                det["frame"] = frame_count
                detection_log.append(det)

            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

            video_placeholder.image(
                processed_frame,
                channels="RGB",
                use_container_width=True
            )

            display_dashboard(
                alerts,
                frame_count,
                total_alerts,
                start_time,
                detection_log
            )

        cap.release()
