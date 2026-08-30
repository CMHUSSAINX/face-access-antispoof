"""
Configuration constants for the Face Access System with Anti-Spoofing.
Adjust these values to tune sensitivity for your environment.
"""

import os

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
LOG_FILE = os.path.join(LOGS_DIR, "access_log.csv")

# Ensure directories exist
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# Face Recognition
# ─────────────────────────────────────────────
# Lower = stricter matching. Default 0.6, we use 0.5 for security.
FACE_MATCH_TOLERANCE = 0.5

# Model to use: "hog" (faster, CPU) or "cnn" (more accurate, GPU)
FACE_DETECTION_MODEL = "hog"

# ─────────────────────────────────────────────
# Anti-Spoofing: Eye Blink Detection (EAR)
# ─────────────────────────────────────────────
# Eye Aspect Ratio threshold — below this value counts as "eye closed"
EAR_THRESHOLD = 0.25

# Number of consecutive frames the EAR must be below threshold to count as a blink
EAR_CONSEC_FRAMES = 2

# Minimum number of blinks required to pass liveness check
MIN_BLINKS_REQUIRED = 1

# ─────────────────────────────────────────────
# Anti-Spoofing: Texture Analysis (LBP)
# ─────────────────────────────────────────────
# LBP parameters
LBP_RADIUS = 3
LBP_N_POINTS = 8 * LBP_RADIUS  # 24 sampling points
LBP_METHOD = "uniform"

# Texture variance threshold — real faces typically have higher texture variance.
# Printed photos and screens tend to have lower variance due to uniform surfaces.
TEXTURE_VARIANCE_THRESHOLD = 8.0

# Laplacian variance threshold — measures focus/sharpness.
# Photos of photos or screens tend to have different frequency characteristics.
LAPLACIAN_THRESHOLD = 30.0

# ─────────────────────────────────────────────
# Anti-Spoofing: Head Motion Detection
# ─────────────────────────────────────────────
# Minimum pixel movement of nose tip across frames to count as "alive"
MOTION_THRESHOLD = 1.5

# Number of frames to accumulate for motion analysis
MOTION_FRAME_WINDOW = 30

# ─────────────────────────────────────────────
# Liveness Verification Window
# ─────────────────────────────────────────────
# Maximum seconds allowed to pass all liveness checks
LIVENESS_TIMEOUT_SECONDS = 15

# ─────────────────────────────────────────────
# Anti-Spoofing: Challenge-Response (Anti Video Replay)
# ─────────────────────────────────────────────
# How far the nose must shift from center to count as a head turn (0.5 = center)
# Lower = easier to pass. The nose-to-face-width ratio must go below/above this.
CHALLENGE_TURN_RATIO = 0.38

# Number of consecutive frames the user must hold the pose
CHALLENGE_HOLD_FRAMES = 4

# ─────────────────────────────────────────────
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Colors (BGR for OpenCV)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_DARK_GREEN = (0, 180, 0)
COLOR_DARK_RED = (0, 0, 180)
