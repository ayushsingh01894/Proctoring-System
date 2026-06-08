# AI Exam Proctoring System

An AI-powered exam proctoring system that monitors candidates during online examinations using Computer Vision and Machine Learning techniques. The system detects suspicious activities such as head movement, mobile phone usage, multiple persons in frame, and abnormal behavior, then generates a risk score in real time.

---

## Features

* Face Detection 
* Head Pose Detection 
* Phone Detection 
* Multiple Person Detection 
* Risk Score Calculation 
* Real-Time Monitoring 
* Evidence Screenshot Storage 

---

## Technologies Used

* Python
* OpenCV
* MediaPipe
* YOLOv4-Tiny
* NumPy

---

## System Requirements

* Windows / Linux / macOS
* Python 3.10.x
* Webcam
* Minimum 4 GB RAM (8 GB Recommended)

### Python Download

Download Python 3.10.11:

https://www.python.org/downloads/release/python-31011/

During installation, enable:

* Add Python to PATH

Verify installation:

```bash
python --version
```

Expected Output:

```bash
Python 3.10.x
```
---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/your-username/AI-Exam-Proctoring-System.git
cd AI-Exam-Proctoring-System
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install opencv-python mediapipe numpy
```

### 5. Generate Requirements File

```bash
pip freeze > requirements.txt
```

---

## YOLO Model Setup

Download the following files and place them inside the `models/` directory:

* yolov4-tiny.weights
* yolov4-tiny.cfg
* coco.names

Directory:

```text
models/
├── yolov4-tiny.weights
├── yolov4-tiny.cfg
└── coco.names
```

---

## Required Imports

### main.py

```python
import cv2

from detection.face import FaceMonitor
from detection.head_pose import HeadPoseEstimator
from detection.object_detection import ObjectDetector
from analysis.behavior import BehaviorAnalyzer, draw_behavior
```

### detection/face.py

```python
import cv2
import mediapipe as mp
import time
```

### detection/head_pose.py

```python
import cv2
import mediapipe as mp
import numpy as np
import time
```

### detection/object_detection.py

```python
import cv2
import numpy as np
```

### analysis/behavior.py

```python
import cv2
import time
```

---

## Running the Project

```bash
python main.py
```

---

## Stopping the Program

* Press ESC key
* Press CTRL + C in terminal
* Close the application window

---

## Troubleshooting

### Camera Not Opening

Try:

```python
cv2.VideoCapture(1)
```

instead of:

```python
cv2.VideoCapture(0)
```

### MediaPipe Error

Ensure:

* Python version is 3.10.x
* MediaPipe is installed correctly

### YOLO Not Detecting Objects

Check:

* Correct models folder path
* Correct file names
* YOLO model files exist

---

## Output

The system can detect:

* Face Presence
* Head Orientation
* Mobile Phone Usage
* Multiple Persons
* Suspicious Activities
* Overall Risk Score

---

## Future Enhancements

* Evidence Screenshot Saving
* CSV Log Storage
* Database Integration
* Web Dashboard
* Live Monitoring Portal
* Admin Analytics Panel

---

## Conclusion

The AI Exam Proctoring System helps maintain the integrity of online examinations by detecting suspicious activities in real time using Computer Vision and Deep Learning techniques. The generated risk score provides a quantitative measure of candidate behavior during the examination process.

---

Developed using Python, OpenCV, MediaPipe, and YOLOv4-Tiny.
