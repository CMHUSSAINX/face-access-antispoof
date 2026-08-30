"""
Face Access System — Main Application
======================================
Real-time face detection with 3-layer anti-spoofing.

Features:
  - Live webcam feed with face detection
  - Face recognition against registered users
  - Anti-spoofing: texture analysis, blink detection, motion tracking
  - Real-time status overlay with check indicators
  - Access logging with timestamps

Usage:
    python main.py

Controls:
    Q / ESC  — Quit
    R        — Reset liveness verification
    F        — Refresh known faces database
"""

import os
import sys
import time
import csv
from datetime import datetime

import cv2
import dlib
import numpy as np

from config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT,
    COLOR_GREEN, COLOR_RED, COLOR_YELLOW, COLOR_WHITE, COLOR_BLACK,
    COLOR_DARK_GREEN, COLOR_DARK_RED,
    LOG_FILE, LIVENESS_TIMEOUT_SECONDS,
)
from face_detector import FaceDetector
from anti_spoof import AntiSpoofEngine


class FaceAccessSystem:
    """Main application class for the Face Access System."""

    def __init__(self):
        print("\n" + "=" * 55)
        print("   FACE ACCESS SYSTEM with Anti-Spoofing Protection")
        print("=" * 55)

        # Initialize dlib face detector and landmark predictor
        print("\n[*] Loading dlib face detector...")
        self.dlib_detector = dlib.get_frontal_face_detector()

        print("[*] Loading 68-point facial landmark predictor...")
        predictor_path = self._get_predictor_path()
        self.dlib_predictor = dlib.shape_predictor(predictor_path)

        # Initialize face recognition
        print("[*] Loading known faces database...")
        self.face_detector = FaceDetector()
        self.face_detector.load_known_faces()

        # Initialize anti-spoofing engine
        self.anti_spoof = AntiSpoofEngine()

        # State
        self.current_name = None
        self.access_granted = False
        self.access_logged = False
        self.last_status = {}
        self.no_face_count = 0  # Track consecutive frames with no face
        self.NO_FACE_RESET_THRESHOLD = 15  # Reset after this many missed frames

    def _get_predictor_path(self):
        """
        Find or download the dlib 68-point landmark predictor model.
        """
        # Check common locations
        possible_paths = [
            os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat"),
            os.path.join(os.path.dirname(__file__), "models", "shape_predictor_68_face_landmarks.dat"),
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        # If not found, provide instructions
        print("\n" + "!" * 55)
        print("  REQUIRED: shape_predictor_68_face_landmarks.dat")
        print("!" * 55)
        print("\n  This model file is required for facial landmark detection.")
        print("  Download it from:")
        print("  https://github.com/itcomusic/dlib-models-1/raw/master/shape_predictor_68_face_landmarks.dat.bz2")
        print("\n  Or via dlib's official datasets:")
        print("  http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print(f"\n  Extract the .dat file and place it in:")
        print(f"  {os.path.dirname(__file__)}")
        print()

        # Attempt to auto-download
        try:
            import urllib.request
            import bz2

            url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
            bz2_path = possible_paths[0] + ".bz2"
            dat_path = possible_paths[0]

            print("[*] Attempting automatic download (~100 MB)...")
            print(f"    URL: {url}")

            urllib.request.urlretrieve(url, bz2_path)
            print("[*] Download complete. Extracting...")

            with open(bz2_path, "rb") as bz2_file:
                decompressed = bz2.decompress(bz2_file.read())
                with open(dat_path, "wb") as out_file:
                    out_file.write(decompressed)

            os.remove(bz2_path)
            print("[✓] Model extracted successfully!\n")
            return dat_path

        except Exception as e:
            print(f"[!] Auto-download failed: {e}")
            print("[!] Please download the file manually (see above).")
            sys.exit(1)

    def run(self):
        """Main application loop."""
        print(f"\n[*] Opening camera (index {CAMERA_INDEX})...")
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        if not cap.isOpened():
            print("[!] Error: Cannot open camera.")
            sys.exit(1)

        print("[*] System ready! Look at the camera.")
        print("[*] Controls: Q=Quit  R=Reset  F=Refresh faces\n")

        # Frame processing counter (process recognition every N frames for performance)
        frame_count = 0
        recognition_interval = 5  # Run face_recognition every 5 frames

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[!] Error reading from camera.")
                    break

                frame_count += 1
                display = frame.copy()

                # Convert to grayscale for dlib
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # Detect faces with dlib (fast, every frame)
                dlib_faces = self.dlib_detector(gray, 0)

                if len(dlib_faces) == 0:
                    self.no_face_count += 1
                    if self.no_face_count >= self.NO_FACE_RESET_THRESHOLD:
                        self._draw_no_face(display)
                        self.anti_spoof.reset()
                        self.current_name = None
                        self.access_granted = False
                        self.access_logged = False
                    else:
                        self._draw_no_face(display)

                elif len(dlib_faces) >= 1:
                    self.no_face_count = 0  # Reset the grace counter
                    face = dlib_faces[0]
                    
                    # Get facial landmarks
                    landmarks = self.dlib_predictor(gray, face)

                    # Run anti-spoofing checks every frame
                    self.anti_spoof.update(frame, landmarks)
                    self.last_status = self.anti_spoof.get_status()

                    # Run face recognition periodically (it's slower)
                    if frame_count % recognition_interval == 0:
                        results = self.face_detector.detect_and_recognize(frame)
                        if results:
                            name, _, confidence = results[0]
                            self.current_name = name
                        else:
                            self.current_name = "Unknown"

                    # Draw face rectangle
                    left, top = face.left(), face.top()
                    right, bottom = face.right(), face.bottom()

                    # Determine access status
                    status = self.last_status

                    if status.get("liveness_passed") and self.current_name and self.current_name != "Unknown":
                        self.access_granted = True
                        color = COLOR_GREEN
                    elif status.get("timed_out"):
                        color = COLOR_RED
                    else:
                        color = COLOR_YELLOW

                    # Draw face bounding box
                    cv2.rectangle(display, (left, top), (right, bottom), color, 2)

                    # Draw landmark points (small dots)
                    for i in range(68):
                        x = landmarks.part(i).x
                        y = landmarks.part(i).y
                        cv2.circle(display, (x, y), 1, COLOR_GREEN, -1)

                    # Draw status overlay
                    self._draw_status_overlay(display, status)

                    # Draw access result
                    if self.access_granted:
                        self._draw_access_granted(display, self.current_name)
                        if not self.access_logged:
                            self._log_access(self.current_name, True)
                            self.access_logged = True
                    elif status.get("timed_out"):
                        self._draw_access_denied(display, "SPOOF DETECTED")
                        if not self.access_logged:
                            self._log_access(self.current_name or "Unknown", False)
                            self.access_logged = True
                    else:
                        self._draw_verifying(display, self.current_name)

                else:
                    # Multiple faces
                    self._draw_multiple_faces(display, dlib_faces)

                # Draw header
                self._draw_header(display)

                cv2.imshow("Face Access System", display)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # Q or ESC
                    break
                elif key == ord('r'):  # Reset
                    self.anti_spoof.reset()
                    self.access_granted = False
                    self.access_logged = False
                    print("[*] Liveness verification reset.")
                elif key == ord('f'):  # Refresh faces
                    self.face_detector.refresh()
                    print("[*] Known faces refreshed.")

        except KeyboardInterrupt:
            print("\n[*] Interrupted by user.")

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("[*] System shut down.")

    # ─────────────────────────────────────────
    # DRAWING HELPERS
    # ─────────────────────────────────────────

    def _draw_header(self, display):
        """Draw the top header bar."""
        h, w = display.shape[:2]
        # Semi-transparent dark bar
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), COLOR_BLACK, -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)
        
        cv2.putText(display, "FACE ACCESS SYSTEM | Anti-Spoofing Active",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WHITE, 1)
        
        # Controls hint on the right
        cv2.putText(display, "Q:Quit  R:Reset  F:Refresh",
                    (w - 280, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    def _draw_status_overlay(self, display, status):
        """Draw the anti-spoofing status panel."""
        h, w = display.shape[:2]
        
        # Background panel on the left
        panel_x, panel_y = 10, 50
        panel_w, panel_h = 310, 215
        overlay = display.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h),
                      COLOR_BLACK, -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

        # Title
        cv2.putText(display, "LIVENESS CHECKS", (panel_x + 10, panel_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

        y_offset = panel_y + 48

        # Check 1: Texture
        tex_icon = "[PASS]" if status.get("texture_passed") else "[....]"
        tex_color = COLOR_GREEN if status.get("texture_passed") else COLOR_YELLOW
        if status.get("screen_detected"):
            tex_icon = "[FAIL]"
            tex_color = COLOR_RED
        cv2.putText(display, f"{tex_icon} Texture Analysis",
                    (panel_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.46, tex_color, 1)
        score_text = f"  LBP: {status.get('texture_score', 0):.1f}  Lap: {status.get('laplacian_score', 0):.0f}"
        if status.get("screen_detected"):
            score_text += "  [SCREEN!]"
        cv2.putText(display, score_text,
                    (panel_x + 10, y_offset + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        y_offset += 36

        # Check 2: Blink
        blink_count = status.get("blink_count", 0)
        blink_ok = status.get("blink_passed", False)
        blink_icon = "[PASS]" if blink_ok else "[....]"
        blink_color = COLOR_GREEN if blink_ok else COLOR_YELLOW
        cv2.putText(display, f"{blink_icon} Eye Blink ({blink_count}/1)",
                    (panel_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.46, blink_color, 1)

        y_offset += 28

        # Check 3: Motion
        motion_ok = status.get("motion_passed", False)
        motion_icon = "[PASS]" if motion_ok else "[....]"
        motion_color = COLOR_GREEN if motion_ok else COLOR_YELLOW
        cv2.putText(display, f"{motion_icon} Head Motion",
                    (panel_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.46, motion_color, 1)
        cv2.putText(display, f"  Movement: {status.get('max_motion', 0):.1f}px",
                    (panel_x + 10, y_offset + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

        y_offset += 36

        # Check 4: Challenge-Response
        challenge_ok = status.get("challenge_passed", False)
        challenge_dir = status.get("challenge_direction", "?")
        challenge_icon = "[PASS]" if challenge_ok else "[....]"
        
        if challenge_ok:
            challenge_color = COLOR_GREEN
            challenge_text = f"{challenge_icon} Head Turn: Done"
        else:
            flash = int(time.time() * 3) % 2 == 0
            challenge_color = (255, 255, 0) if flash else (200, 200, 0)
            arrow = "<<<" if challenge_dir == "LEFT" else ">>>"
            challenge_text = f"{challenge_icon} Turn head {challenge_dir} {arrow}"
        
        cv2.putText(display, challenge_text,
                    (panel_x + 10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.46, challenge_color, 1)

        # Timer bar at the bottom of the panel
        elapsed = status.get("elapsed", 0)
        progress = min(elapsed / LIVENESS_TIMEOUT_SECONDS, 1.0)
        bar_y = panel_y + panel_h - 10
        bar_width = int((panel_w - 20) * progress)
        bar_color = COLOR_GREEN if progress < 0.7 else (COLOR_YELLOW if progress < 0.9 else COLOR_RED)
        cv2.rectangle(display, (panel_x + 10, bar_y), (panel_x + 10 + bar_width, bar_y + 5), bar_color, -1)
        cv2.rectangle(display, (panel_x + 10, bar_y), (panel_x + panel_w - 10, bar_y + 5), (80, 80, 80), 1)

    def _draw_access_granted(self, display, name):
        """Draw ACCESS GRANTED overlay."""
        h, w = display.shape[:2]
        
        # Green banner at the bottom
        overlay = display.copy()
        cv2.rectangle(overlay, (0, h - 80), (w, h), COLOR_DARK_GREEN, -1)
        cv2.addWeighted(overlay, 0.8, display, 0.2, 0, display)

        cv2.putText(display, "ACCESS GRANTED", (w // 2 - 140, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_WHITE, 3)
        cv2.putText(display, f"Welcome, {name}!", (w // 2 - 80, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)

    def _draw_access_denied(self, display, reason=""):
        """Draw ACCESS DENIED / SPOOF DETECTED overlay."""
        h, w = display.shape[:2]

        # Red banner at the bottom
        overlay = display.copy()
        cv2.rectangle(overlay, (0, h - 80), (w, h), COLOR_DARK_RED, -1)
        cv2.addWeighted(overlay, 0.8, display, 0.2, 0, display)

        cv2.putText(display, "ACCESS DENIED", (w // 2 - 130, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOR_WHITE, 3)
        if reason:
            cv2.putText(display, reason, (w // 2 - 90, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 200), 1)

    def _draw_verifying(self, display, name):
        """Draw VERIFYING status."""
        h, w = display.shape[:2]

        overlay = display.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), COLOR_BLACK, -1)
        cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

        label = f"Verifying: {name}..." if name else "Verifying liveness..."
        cv2.putText(display, label, (w // 2 - 120, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_YELLOW, 2)

    def _draw_no_face(self, display):
        """Draw 'no face detected' message."""
        h, w = display.shape[:2]
        cv2.putText(display, "No face detected — look at the camera",
                    (w // 2 - 200, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)

    def _draw_multiple_faces(self, display, faces):
        """Draw warning for multiple faces."""
        h, w = display.shape[:2]
        for face in faces:
            cv2.rectangle(display, (face.left(), face.top()),
                          (face.right(), face.bottom()), COLOR_RED, 2)
        cv2.putText(display, "Multiple faces detected — only one allowed",
                    (w // 2 - 220, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_RED, 2)

    # ─────────────────────────────────────────
    # LOGGING
    # ─────────────────────────────────────────

    def _log_access(self, name, granted):
        """Log an access attempt to CSV."""
        try:
            file_exists = os.path.exists(LOG_FILE)
            with open(LOG_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["Timestamp", "Name", "Access", "Details"])
                
                status_details = ""
                if self.last_status:
                    s = self.last_status
                    status_details = (
                        f"Texture:{'PASS' if s.get('texture_passed') else 'FAIL'} "
                        f"Blink:{s.get('blink_count', 0)} "
                        f"Motion:{'PASS' if s.get('motion_passed') else 'FAIL'}"
                    )
                
                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    name,
                    "GRANTED" if granted else "DENIED",
                    status_details,
                ])

            result = "GRANTED" if granted else "DENIED"
            print(f"[LOG] {datetime.now().strftime('%H:%M:%S')} | {name} | {result}")

        except Exception as e:
            print(f"[!] Logging error: {e}")


def main():
    system = FaceAccessSystem()
    system.run()


if __name__ == "__main__":
    main()
