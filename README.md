# Face Access System with Anti-Spoofing

A real-time facial recognition access control system featuring a 4-layer anti-spoofing and liveness detection engine built with OpenCV, dlib, and Python.

## 🛡️ Anti-Spoofing Layers

1. **Layer 1: Texture & Frequency Analysis** — Local Binary Patterns (LBP), Laplacian focus variance, and 2D-FFT screen grid detection to prevent photo and digital screen attacks.
2. **Layer 2: Eye Blink Detection (EAR)** — Measures Eye Aspect Ratio to detect natural blinks.
3. **Layer 3: Head Motion Tracking** — Tracks natural micro-movements of the nose tip.
4. **Layer 4: Interactive Challenge-Response** — Prompts the user to turn their head in a randomized direction (LEFT / RIGHT) to block video replay attacks.

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Landmark Predictor Model
Run the automatic model downloader:
```bash
python download_model.py
```

### 3. Register Authorized Users
Capture and register face photos using the CLI:
```bash
python face_register.py --name "Your Name"
```
Or list registered users:
```bash
python face_register.py --list
```

### 4. Run the Access System
```bash
python main.py
```

### Controls
- `Q` or `ESC` — Quit application
- `R` — Reset liveness verification
- `F` — Refresh known faces database
