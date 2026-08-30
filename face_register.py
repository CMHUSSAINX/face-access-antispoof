"""
Face Registration Tool
======================
CLI tool to register new users into the face access system.
Captures a photo from the webcam and saves it to the known_faces directory.

Usage:
    python face_register.py
    python face_register.py --name "John Doe"
"""

import os
import sys
import argparse
import cv2
import face_recognition

from config import KNOWN_FACES_DIR, CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


def register_face(name=None):
    """
    Register a new face by capturing from the webcam.
    
    Args:
        name: Person's name. If None, will prompt for input.
    """
    if name is None:
        name = input("\n  Enter the person's name: ").strip()
    
    if not name:
        print("[!] Name cannot be empty. Aborting.")
        return False

    # Sanitize filename
    safe_name = "".join(c for c in name if c.isalnum() or c in " _-").strip()
    if not safe_name:
        print("[!] Invalid name. Use alphanumeric characters.")
        return False

    save_path = os.path.join(KNOWN_FACES_DIR, f"{safe_name}.jpg")
    
    if os.path.exists(save_path):
        overwrite = input(f"  [?] '{safe_name}' is already registered. Overwrite? (y/n): ").strip().lower()
        if overwrite != 'y':
            print("  [i] Registration cancelled.")
            return False

    # Open camera
    print(f"\n  [*] Opening camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("[!] Error: Cannot open camera.")
        return False

    print("  [*] Position your face in the frame.")
    print("  [*] Press SPACE to capture, or Q to cancel.\n")

    captured_frame = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Error reading from camera.")
            break

        # Detect faces for preview
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb, model="hog")

        display = frame.copy()

        if len(face_locations) == 0:
            cv2.putText(display, "No face detected - adjust position",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        elif len(face_locations) > 1:
            cv2.putText(display, "Multiple faces - only one person please",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            for (top, right, bottom, left) in face_locations:
                cv2.rectangle(display, (left, top), (right, bottom), (0, 165, 255), 2)
        else:
            top, right, bottom, left = face_locations[0]
            cv2.rectangle(display, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(display, f"Face detected! Press SPACE to register as '{safe_name}'",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Bottom instructions
        cv2.putText(display, "SPACE: Capture  |  Q: Cancel",
                    (10, display.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Face Registration", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:  # Q or ESC
            print("  [i] Registration cancelled.")
            break

        if key == ord(' '):  # SPACE
            if len(face_locations) == 1:
                captured_frame = frame.copy()
                break
            else:
                print("  [!] Exactly one face must be visible. Try again.")

    cap.release()
    cv2.destroyAllWindows()

    if captured_frame is None:
        return False

    # Verify face encoding can be computed
    rgb = cv2.cvtColor(captured_frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)

    if len(encodings) == 0:
        print("  [!] Could not encode face. Please try again with better lighting.")
        return False

    # Save the image
    cv2.imwrite(save_path, captured_frame)
    print(f"\n  [✓] Successfully registered '{safe_name}'!")
    print(f"  [i] Image saved to: {save_path}")

    # Delete encoding cache so it gets rebuilt
    cache_path = os.path.join(KNOWN_FACES_DIR, "_encodings_cache.pkl")
    if os.path.exists(cache_path):
        os.remove(cache_path)
        print("  [i] Encoding cache cleared (will rebuild on next run).")

    return True


def list_registered():
    """List all currently registered faces."""
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    
    print("\n  ┌─────────────────────────────────────┐")
    print("  │       REGISTERED USERS              │")
    print("  ├─────────────────────────────────────┤")
    
    count = 0
    if os.path.exists(KNOWN_FACES_DIR):
        for f in sorted(os.listdir(KNOWN_FACES_DIR)):
            name, ext = os.path.splitext(f)
            if ext.lower() in image_extensions:
                count += 1
                print(f"  │  {count}. {name:<30} │")
    
    if count == 0:
        print("  │  (no users registered)            │")
    
    print("  └─────────────────────────────────────┘")
    print(f"  Total: {count} user(s)\n")


def delete_face(name):
    """Delete a registered face by name."""
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    
    for ext in image_extensions:
        path = os.path.join(KNOWN_FACES_DIR, f"{name}{ext}")
        if os.path.exists(path):
            os.remove(path)
            # Clear cache
            cache_path = os.path.join(KNOWN_FACES_DIR, "_encodings_cache.pkl")
            if os.path.exists(cache_path):
                os.remove(cache_path)
            print(f"  [✓] Deleted '{name}' from registered faces.")
            return True
    
    print(f"  [!] No registered face found with name '{name}'.")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Registration Tool")
    parser.add_argument("--name", "-n", type=str, help="Person's name to register")
    parser.add_argument("--list", "-l", action="store_true", help="List all registered faces")
    parser.add_argument("--delete", "-d", type=str, help="Delete a registered face by name")

    args = parser.parse_args()

    print("\n" + "=" * 45)
    print("   FACE ACCESS SYSTEM — Registration Tool")
    print("=" * 45)

    if args.list:
        list_registered()
    elif args.delete:
        delete_face(args.delete)
    else:
        register_face(args.name)
