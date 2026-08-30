"""
Anti-Spoofing Engine — 4-Layer Liveness Detection
==================================================
Layer 1: Texture Analysis (LBP + Laplacian + Screen Detection) — detects printed photos & screens
Layer 2: Eye Blink Detection (EAR) — detects static images
Layer 3: Head Motion Tracking — detects perfectly still spoofs
Layer 4: Challenge-Response — detects video replays (random head turn instruction)
"""

import time
import random
import numpy as np
import cv2
from scipy.spatial import distance as dist
from collections import deque
from skimage.feature import local_binary_pattern

from config import (
    EAR_THRESHOLD, EAR_CONSEC_FRAMES, MIN_BLINKS_REQUIRED,
    LBP_RADIUS, LBP_N_POINTS, LBP_METHOD,
    TEXTURE_VARIANCE_THRESHOLD, LAPLACIAN_THRESHOLD,
    MOTION_THRESHOLD, MOTION_FRAME_WINDOW,
    LIVENESS_TIMEOUT_SECONDS,
    CHALLENGE_TURN_RATIO, CHALLENGE_HOLD_FRAMES,
)


class AntiSpoofEngine:
    """
    Multi-layer anti-spoofing engine with challenge-response.
    
    Usage:
        engine = AntiSpoofEngine()
        engine.reset()  # Call when a new face appears
        
        # Each frame:
        engine.update(frame, landmarks)
        status = engine.get_status()
        
        if status["liveness_passed"]:
            # Face is real — proceed with access
    """

    # dlib 68-point landmark indices for left and right eyes
    LEFT_EYE_INDICES = list(range(42, 48))
    RIGHT_EYE_INDICES = list(range(36, 42))
    NOSE_TIP_INDEX = 30

    # Jawline endpoints (used for head turn detection)
    RIGHT_JAW_INDEX = 0   # Person's right (camera's left)
    LEFT_JAW_INDEX = 16   # Person's left (camera's right)

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all liveness state for a new verification attempt."""
        self._blink_counter = 0
        self._blink_total = 0
        self._ear_below_threshold = False

        self._texture_passed = False
        self._texture_score = 0.0
        self._laplacian_score = 0.0
        self._screen_detected = False

        self._nose_positions = deque(maxlen=MOTION_FRAME_WINDOW)
        self._motion_passed = False
        self._max_motion = 0.0

        # Layer 4: Challenge-Response
        self._challenge_direction = random.choice(["LEFT", "RIGHT"])
        self._challenge_passed = False
        self._challenge_hold_count = 0
        self._challenge_current_ratio = 0.5  # For display

        self._start_time = time.time()
        self._timed_out = False

    # ─────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────

    def update(self, frame, landmarks):
        """
        Process a single frame with detected facial landmarks.
        
        Args:
            frame: BGR image (numpy array)
            landmarks: dlib full_object_detection (68 landmarks)
        """
        # Check timeout
        elapsed = time.time() - self._start_time
        if elapsed > LIVENESS_TIMEOUT_SECONDS:
            self._timed_out = True

        # Convert landmarks to numpy array
        points = self._landmarks_to_np(landmarks)

        # Layer 1: Texture analysis
        self._analyze_texture(frame, points)

        # Layer 2: Blink detection
        self._detect_blink(points)

        # Layer 3: Motion tracking
        self._track_motion(points)

        # Layer 4: Challenge-response (head turn)
        self._check_challenge(points)

    def get_status(self):
        """
        Return current liveness status.
        
        Returns:
            dict with all check statuses including challenge info.
        """
        elapsed = time.time() - self._start_time
        blink_ok = self._blink_total >= MIN_BLINKS_REQUIRED
        
        return {
            "blink_passed": blink_ok,
            "blink_count": self._blink_total,
            "texture_passed": self._texture_passed,
            "texture_score": self._texture_score,
            "laplacian_score": self._laplacian_score,
            "screen_detected": self._screen_detected,
            "motion_passed": self._motion_passed,
            "max_motion": self._max_motion,
            "challenge_direction": self._challenge_direction,
            "challenge_passed": self._challenge_passed,
            "challenge_ratio": self._challenge_current_ratio,
            "liveness_passed": (
                blink_ok
                and self._texture_passed
                and self._motion_passed
                and self._challenge_passed
                and not self._timed_out
            ),
            "timed_out": self._timed_out,
            "elapsed": elapsed,
        }

    # ─────────────────────────────────────────
    # LAYER 1: TEXTURE ANALYSIS (LBP + Laplacian + Screen Detection)
    # ─────────────────────────────────────────

    def _analyze_texture(self, frame, points):
        """
        Analyze face texture using Local Binary Patterns, Laplacian variance,
        and high-frequency screen pixel grid detection.
        
        Real skin has organic, varied micro-textures.
        Printed photos show halftone patterns; screens show moiré/pixel grids.
        """
        # Extract face ROI using convex hull of landmarks
        hull = cv2.convexHull(points)
        x, y, w, h = cv2.boundingRect(hull)

        # Ensure ROI is within frame bounds
        x, y = max(0, x), max(0, y)
        face_roi = frame[y:y+h, x:x+w]

        if face_roi.size == 0 or w < 30 or h < 30:
            return

        # Convert to grayscale
        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        # --- LBP Texture Analysis ---
        lbp = local_binary_pattern(gray_roi, LBP_N_POINTS, LBP_RADIUS, method=LBP_METHOD)
        
        # Compute histogram of LBP values
        n_bins = int(lbp.max() + 1)
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        
        # Texture variance: real faces produce more varied textures
        self._texture_score = np.var(hist) * 10000  # Scale for readability

        # --- Laplacian (Focus/Frequency) Analysis ---
        laplacian = cv2.Laplacian(gray_roi, cv2.CV_64F)
        self._laplacian_score = laplacian.var()

        # --- Screen Detection (High-Frequency Analysis) ---
        # Screens display images through a pixel grid, creating characteristic
        # high-frequency patterns that real faces don't have. We detect this
        # by analyzing the ratio of high-frequency to mid-frequency energy
        # in the Fourier spectrum.
        self._screen_detected = self._detect_screen(gray_roi)

        # --- Color Consistency Check ---
        ycrcb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2YCrCb)
        cr_var = np.var(ycrcb[:, :, 1])
        cb_var = np.var(ycrcb[:, :, 2])
        color_variance = (cr_var + cb_var) / 2

        # Combined decision
        texture_ok = self._texture_score > TEXTURE_VARIANCE_THRESHOLD
        laplacian_ok = self._laplacian_score > LAPLACIAN_THRESHOLD
        color_ok = color_variance > 10

        # Require at least 2 of 3 sub-checks AND no screen detected
        checks_passed = sum([texture_ok, laplacian_ok, color_ok])
        self._texture_passed = checks_passed >= 2 and not self._screen_detected

    def _detect_screen(self, gray_roi):
        """
        Detect if the face is displayed on a screen by analyzing
        high-frequency energy in the Fourier domain.
        
        Screens have a pixel grid that creates periodic high-frequency
        patterns. Real faces have smoother high-frequency falloff.
        
        Returns True if a screen is likely detected.
        """
        try:
            # Resize to standard size for consistent analysis
            resized = cv2.resize(gray_roi, (128, 128))
            
            # Apply DFT
            f_transform = np.fft.fft2(resized.astype(np.float32))
            f_shift = np.fft.fftshift(f_transform)
            magnitude = np.abs(f_shift)
            
            # Avoid log(0)
            magnitude = np.log1p(magnitude)
            
            rows, cols = magnitude.shape
            cy, cx = rows // 2, cols // 2
            
            # Define frequency bands
            # Mid-frequency: 20-40% from center (natural face features)
            # High-frequency: 60-90% from center (screen pixel artifacts)
            max_radius = min(cy, cx)
            
            y_coords, x_coords = np.ogrid[:rows, :cols]
            dist_from_center = np.sqrt((x_coords - cx)**2 + (y_coords - cy)**2)
            
            mid_mask = (dist_from_center >= max_radius * 0.2) & (dist_from_center < max_radius * 0.4)
            high_mask = (dist_from_center >= max_radius * 0.6) & (dist_from_center < max_radius * 0.9)
            
            mid_energy = np.mean(magnitude[mid_mask]) if np.any(mid_mask) else 1.0
            high_energy = np.mean(magnitude[high_mask]) if np.any(high_mask) else 0.0
            
            # Screens have unusually high ratio of high-freq to mid-freq energy
            if mid_energy > 0:
                ratio = high_energy / mid_energy
                # Real faces: ratio typically 0.3-0.6
                # Screens: ratio typically > 0.75
                return ratio > 0.75
            
            return False
            
        except Exception:
            return False

    # ─────────────────────────────────────────
    # LAYER 2: EYE BLINK DETECTION (EAR)
    # ─────────────────────────────────────────

    def _detect_blink(self, points):
        """
        Detect eye blinks using Eye Aspect Ratio (EAR).
        
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
        
        When the eye is open, EAR ≈ 0.25–0.30
        When the eye is closed, EAR drops to ≈ 0.05–0.15
        A blink is a brief dip below threshold for EAR_CONSEC_FRAMES frames.
        """
        left_eye = points[self.LEFT_EYE_INDICES]
        right_eye = points[self.RIGHT_EYE_INDICES]

        left_ear = self._compute_ear(left_eye)
        right_ear = self._compute_ear(right_eye)

        # Average EAR across both eyes
        ear = (left_ear + right_ear) / 2.0

        if ear < EAR_THRESHOLD:
            self._blink_counter += 1
        else:
            # If the eyes were closed for enough frames, count it as a blink
            if self._blink_counter >= EAR_CONSEC_FRAMES:
                self._blink_total += 1
            self._blink_counter = 0

    @staticmethod
    def _compute_ear(eye):
        """
        Compute the Eye Aspect Ratio for a single eye.
        
        eye: numpy array of shape (6, 2) with the 6 landmark points of one eye.
        """
        # Vertical distances
        v1 = dist.euclidean(eye[1], eye[5])
        v2 = dist.euclidean(eye[2], eye[4])
        # Horizontal distance
        h = dist.euclidean(eye[0], eye[3])

        if h == 0:
            return 0.0

        ear = (v1 + v2) / (2.0 * h)
        return ear

    # ─────────────────────────────────────────
    # LAYER 3: HEAD MOTION TRACKING
    # ─────────────────────────────────────────

    def _track_motion(self, points):
        """
        Track the nose tip position across frames.
        
        A real person has natural micro-movements (breathing, slight swaying).
        A photo held up to the camera is either perfectly still or moves rigidly.
        We measure the standard deviation of the nose position over time.
        """
        nose_tip = points[self.NOSE_TIP_INDEX]
        self._nose_positions.append(nose_tip.copy())

        if len(self._nose_positions) >= 10:
            positions = np.array(self._nose_positions)
            
            # Compute movement range
            x_range = np.ptp(positions[:, 0])  # peak-to-peak range
            y_range = np.ptp(positions[:, 1])
            
            total_motion = np.sqrt(x_range**2 + y_range**2)
            self._max_motion = max(self._max_motion, total_motion)

            if total_motion > MOTION_THRESHOLD:
                self._motion_passed = True

    # ─────────────────────────────────────────
    # LAYER 4: CHALLENGE-RESPONSE (Anti Video Replay)
    # ─────────────────────────────────────────

    def _check_challenge(self, points):
        """
        Verify the user follows a random head-turn instruction.
        
        A pre-recorded video cannot respond to a randomly chosen direction.
        We measure the nose tip position relative to the face width to determine
        which way the head is turned.
        
        dlib landmark convention:
          - Point 0: person's right jawline (left side of image)
          - Point 16: person's left jawline (right side of image)
          - Point 30: nose tip
        
        When facing straight: nose is centered (ratio ≈ 0.5)
        When turning LEFT (their left): nose shifts toward point 16 (ratio > 0.5)
        When turning RIGHT (their right): nose shifts toward point 0 (ratio < 0.5)
        """
        if self._challenge_passed:
            return

        left_jaw_x = points[self.LEFT_JAW_INDEX][0]   # Point 16, higher X
        right_jaw_x = points[self.RIGHT_JAW_INDEX][0]  # Point 0, lower X
        nose_x = points[self.NOSE_TIP_INDEX][0]

        face_width = left_jaw_x - right_jaw_x
        if face_width <= 0:
            return

        # Ratio: 0.0 = nose at right jaw, 1.0 = nose at left jaw
        ratio = (nose_x - right_jaw_x) / face_width
        self._challenge_current_ratio = ratio

        # Check if the user is following the instruction
        if self._challenge_direction == "LEFT":
            # Turn left → nose moves toward left jaw (higher ratio)
            compliant = ratio > (1.0 - CHALLENGE_TURN_RATIO)
        else:  # RIGHT
            # Turn right → nose moves toward right jaw (lower ratio)
            compliant = ratio < CHALLENGE_TURN_RATIO

        if compliant:
            self._challenge_hold_count += 1
            if self._challenge_hold_count >= CHALLENGE_HOLD_FRAMES:
                self._challenge_passed = True
        else:
            # Reset hold counter if they move back
            self._challenge_hold_count = max(0, self._challenge_hold_count - 1)

    # ─────────────────────────────────────────
    # UTILITY
    # ─────────────────────────────────────────

    @staticmethod
    def _landmarks_to_np(landmarks):
        """Convert dlib landmarks to numpy array of shape (68, 2)."""
        coords = np.zeros((68, 2), dtype=int)
        for i in range(68):
            coords[i] = (landmarks.part(i).x, landmarks.part(i).y)
        return coords
