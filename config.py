"""
Safe Talk — Configuration Settings
Centralized configuration for the entire application.
"""

import os

# ──────────────────────────────────────────────
# Paths & Environment
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass
    
# Add BASE_DIR to PATH so ffmpeg.exe can be found (fallback)
os.environ["PATH"] = f"{BASE_DIR}{os.pathsep}{os.environ.get('PATH', '')}"

MODEL_DIR = os.path.join(BASE_DIR, "model")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
OUTPUT_AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")
OUTPUT_VIDEO_DIR = os.path.join(OUTPUT_DIR, "video")

# Create output directories if they don't exist
for d in [OUTPUT_DIR, OUTPUT_AUDIO_DIR, OUTPUT_VIDEO_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# ML Model
# ──────────────────────────────────────────────
MODEL_PATH = os.path.join(MODEL_DIR, "offensive_classifier.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

# Dataset URL (Davidson et al. — Hate Speech and Offensive Language)
DATASET_URL = "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"

# Classification labels
CLASS_LABELS = {0: "Hate Speech", 1: "Offensive Language", 2: "Clean"}
SEVERITY_MAP = {0: "severe", 1: "moderate", 2: "clean"}

# ──────────────────────────────────────────────
# Audio / Beep Settings
# ──────────────────────────────────────────────
BEEP_FREQUENCY = 1000     # Hz — standard censor beep frequency
BEEP_VOLUME = -6          # dB adjustment for beep loudness
SAMPLE_RATE = 44100       # Audio sample rate
BEEP_PADDING_MS = 50      # Extra padding around offensive word (ms)

# ──────────────────────────────────────────────
# Whisper (Speech-to-Text)
# ──────────────────────────────────────────────
WHISPER_MODEL = "base"    # Options: tiny, base, small, medium, large

# ──────────────────────────────────────────────
# Supported File Formats
# ──────────────────────────────────────────────
AUDIO_FORMATS = ["wav", "mp3", "ogg", "flac", "m4a"]
VIDEO_FORMATS = ["mp4", "avi", "mov", "mkv", "webm"]

# ──────────────────────────────────────────────
# File Size Limits (MB)
# ──────────────────────────────────────────────
MAX_AUDIO_SIZE_MB = 50
MAX_VIDEO_SIZE_MB = 200

# ──────────────────────────────────────────────
# App Settings
# ──────────────────────────────────────────────
APP_TITLE = "Safe Talk"
APP_SUBTITLE = "Real-Time Offensive Language Filter"
APP_ICON = "🛡️"
APP_VERSION = "1.0.0"
