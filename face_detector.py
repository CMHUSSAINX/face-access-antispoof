"""
Face Detector & Recognizer
==========================
Handles loading known face encodings and matching detected faces
against the registered database.
"""

import os
import pickle
import numpy as np
import face_recognition
import cv2

from config import KNOWN_FACES_DIR, FACE_MATCH_TOLERANCE, FACE_DETECTION_MODEL


class FaceDetector:
    """
    Manages face detection, encoding, and recognition against known faces.
    
    Usage:
        detector = FaceDetector()
        detector.load_known_faces()
        
        # Each frame:
        results = detector.detect_and_recognize(frame)
        for name, location, confidence in results:
            ...
    """

    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self._encodings_cache_path = os.path.join(KNOWN_FACES_DIR, "_encodings_cache.pkl")

    def load_known_faces(self):
        """
        Load all registered faces from the known_faces directory.
        
        First tries to load from cache. If cache is stale or missing,
        re-encodes all images and rebuilds the cache.
        """
        # Check if cache exists and is up-to-date
        if self._load_cache():
            print(f"[FaceDetector] Loaded {len(self.known_names)} faces from cache.")
            return

        self.known_encodings = []
        self.known_names = []

        if not os.path.exists(KNOWN_FACES_DIR):
            print("[FaceDetector] No known_faces directory found.")
            return

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for filename in os.listdir(KNOWN_FACES_DIR):
            name, ext = os.path.splitext(filename)
            if ext.lower() not in image_extensions:
                continue

            filepath = os.path.join(KNOWN_FACES_DIR, filename)
            
            try:
                image = face_recognition.load_image_file(filepath)
                encodings = face_recognition.face_encodings(image)

                if len(encodings) > 0:
                    self.known_encodings.append(encodings[0])
                    self.known_names.append(name)
                    print(f"  [+] Registered: {name}")
                else:
                    print(f"  [!] No face found in: {filename}")
            except Exception as e:
                print(f"  [!] Error loading {filename}: {e}")

        # Save cache
        self._save_cache()
        print(f"[FaceDetector] Loaded {len(self.known_names)} known faces.")

    def detect_and_recognize(self, frame, scale=0.5):
        """
        Detect faces in a frame and match against known faces.
        
        Args:
            frame: BGR image (numpy array)
            scale: Downscale factor for faster processing (default 0.5)
            
        Returns:
            List of tuples: (name, (top, right, bottom, left), confidence)
            - name: Matched person's name, or "Unknown"
            - location: Face bounding box in ORIGINAL frame coordinates
            - confidence: Match confidence (0.0 = perfect match, 1.0 = no match)
        """
        # Downscale for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect face locations and compute encodings
        face_locations = face_recognition.face_locations(rgb_small, model=FACE_DETECTION_MODEL)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        results = []

        for encoding, location in zip(face_encodings, face_locations):
            name = "Unknown"
            confidence = 1.0

            if len(self.known_encodings) > 0:
                # Compare against all known faces
                distances = face_recognition.face_distance(self.known_encodings, encoding)
                best_match_idx = np.argmin(distances)
                best_distance = distances[best_match_idx]

                if best_distance <= FACE_MATCH_TOLERANCE:
                    name = self.known_names[best_match_idx]
                    confidence = best_distance

            # Scale location back to original frame size
            top, right, bottom, left = location
            inv_scale = int(1 / scale)
            scaled_location = (
                top * inv_scale,
                right * inv_scale,
                bottom * inv_scale,
                left * inv_scale
            )

            results.append((name, scaled_location, confidence))

        return results

    def get_registered_names(self):
        """Return list of all registered face names."""
        return list(self.known_names)

    def refresh(self):
        """Force reload all known faces (ignore cache)."""
        if os.path.exists(self._encodings_cache_path):
            os.remove(self._encodings_cache_path)
        self.load_known_faces()

    # ─────────────────────────────────────────
    # Cache Management
    # ─────────────────────────────────────────

    def _save_cache(self):
        """Save encodings to a pickle cache for fast loading."""
        data = {
            "encodings": self.known_encodings,
            "names": self.known_names,
            "files": self._get_image_files(),
        }
        try:
            with open(self._encodings_cache_path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"[FaceDetector] Warning: Could not save cache: {e}")

    def _load_cache(self):
        """
        Load encodings from cache if it exists and is current.
        Returns True if cache was loaded successfully.
        """
        if not os.path.exists(self._encodings_cache_path):
            return False

        try:
            with open(self._encodings_cache_path, "rb") as f:
                data = pickle.load(f)

            # Verify cache is still valid (same set of image files)
            current_files = self._get_image_files()
            if set(data.get("files", [])) != set(current_files):
                return False

            self.known_encodings = data["encodings"]
            self.known_names = data["names"]
            return True

        except Exception:
            return False

    def _get_image_files(self):
        """Get sorted list of image filenames in known_faces dir."""
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = []
        if os.path.exists(KNOWN_FACES_DIR):
            for f in os.listdir(KNOWN_FACES_DIR):
                if os.path.splitext(f)[1].lower() in image_extensions:
                    files.append(f)
        return sorted(files)
