# AI Smoke and Flood Detection System

## Overview

This is a proof-of-concept computer vision web application for detecting smoke and flood hazards from video streams.

## Features

- Smoke detection from video
- Flood detection from video
- OpenCV frame processing
- YOLO object detection
- Streamlit web dashboard
- Alert status display
- Optional webcam mode

## Tech Stack

- Python
- Ultralytics YOLOv8
- OpenCV
- Streamlit
- Roboflow datasets

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── smoke.pt
│   └── flood.pt
├── datasets/
├── sample_videos/
├── outputs/
└── src/
    ├── detector.py
    └── alert_logic.py
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run app:

```bash
streamlit run app.py
```

## Model Training

The project trains two YOLOv8 nano models:

1. Smoke detection model
2. Flood detection model

After training, the best weights are saved as:

```text
models/smoke.pt
models/flood.pt
```
## Screenshots

### Smoke Detection
![Smoke Detection](screenshots/smoke_detection.png)

### Flood Detection
![Flood Detection](screenshots/flood_detection.png)

### Dashboard
![Dashboard](screenshots/dashboard.png)
## Results

The trained smoke and flood detection models were successfully integrated into a Streamlit dashboard. The system supports uploaded video processing and webcam-based inference while providing real-time hazard alerts and detection logs.

## Notes

This project is designed as an internship assessment MVP, not a production emergency system.
For production, the system would need larger datasets, stronger validation, temporal smoothing, edge deployment optimization, and alert integration.