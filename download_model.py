"""Download the dlib 68-point facial landmark predictor model."""
import urllib.request
import bz2
import os
import sys

MODEL_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
BZ2_PATH = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat.bz2")
DAT_PATH = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")

if os.path.exists(DAT_PATH):
    print(f"Model already exists at {DAT_PATH}")
    sys.exit(0)

# Clean up partial downloads
if os.path.exists(BZ2_PATH):
    os.remove(BZ2_PATH)

print(f"Downloading from: {MODEL_URL}")
print("This is ~100 MB, please wait...")

def progress_hook(count, block_size, total_size):
    percent = int(count * block_size * 100 / total_size) if total_size > 0 else 0
    mb_done = count * block_size / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    sys.stdout.write(f"\r  Progress: {percent}% ({mb_done:.1f}/{mb_total:.1f} MB)")
    sys.stdout.flush()

try:
    urllib.request.urlretrieve(MODEL_URL, BZ2_PATH, reporthook=progress_hook)
    print("\nDownload complete! Extracting...")
    
    with open(BZ2_PATH, "rb") as bz2_file:
        data = bz2.decompress(bz2_file.read())
        with open(DAT_PATH, "wb") as out:
            out.write(data)
    
    os.remove(BZ2_PATH)
    size_mb = os.path.getsize(DAT_PATH) / (1024 * 1024)
    print(f"Model extracted: {DAT_PATH} ({size_mb:.1f} MB)")
    
except Exception as e:
    print(f"\nError: {e}")
    print("\nManual download instructions:")
    print("1. Download from: https://github.com/itcomusic/dlib-models-1/raw/master/shape_predictor_68_face_landmarks.dat.bz2")
    print(f"2. Extract the .dat file to: {os.path.dirname(__file__)}")
    sys.exit(1)
