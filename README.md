# Cyanora_Qingyou_desktop
This is a desktop emotion-sensing application powered by Computer Vision and Bluetooth IoT. By fusing facial expressions, remote Photoplethysmography (rPPG), and smartwatch heart rate data, it analyzes the user's emotional state in real-time and automatically plays soothing music tailored to regulate their mood.

## Features

- Real-time facial emotion recognition (TFLite model)
- Contactless heart rate detection via webcam (rPPG)
- Bluetooth smartwatch heart rate integration
- Automatic music recommendation based on emotional state

## Tech Stack

- Python 3.9+
- OpenCV, MediaPipe, TensorFlow Lite Runtime
- Bleak (BLE), CustomTkinter (GUI), SciPy, NumPy

## Installation

```bash
git clone https://github.com/Enola-Eve/Cyanora_Qingyou_desktop.git
cd Cyanora_Qingyou_desktop
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
if you get numpy errors: pip install "numpy<2,0"
```

## Usage

use (python emotion.py) to start procedure
- Connect a webcam (and optionally pair your smartwatch via Bluetooth)
- Click "Start Detection" in the GUI
- Keep your face in frame with good lighting
- Music will auto-play based on your detected emotion

## License

MIT License
