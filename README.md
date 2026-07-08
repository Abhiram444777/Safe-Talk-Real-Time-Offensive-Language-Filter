# 🛡️ Safe Talk — Real-Time Offensive Language Filter

A comprehensive ML-powered system that identifies and automatically mutes offensive or inappropriate words during live communication. Supports **text**, **audio**, and **video** content filtering.

> **Promotes respectful digital interactions and safer conversations by maintaining clean communication standards.**

---

## 📸 Features

| Feature | Description |
|---------|-------------|
| 📝 **Text Filter** | Real-time offensive word detection with ML classification and instant censoring |
| 🎵 **Audio Filter** | Upload audio → transcribe with AI → detect offensive words → replace with beep sounds → download clean audio |
| 🎬 **Video Filter** | Upload video → extract audio → process → merge cleaned audio back → download clean video |
| 📊 **Analytics Dashboard** | Visual analytics with severity breakdowns, word frequency charts, and session reports |
| 📥 **Report Generation** | Download detailed CSV analysis reports for any processed content |
| 🔒 **Severity Levels** | Three-tier severity classification: Mild, Moderate, Severe |

---

## 🛠️ Technology Stack

| Tool | Purpose |
|------|---------|
| **Python** | Core programming language |
| **Pandas** | Data manipulation & analysis |
| **NumPy** | Numerical operations, audio signal generation |
| **Scikit-learn** | TF-IDF Vectorization + Logistic Regression classifier |
| **Matplotlib & Seaborn** | Analytics visualizations & charts |
| **Streamlit** | Interactive web application UI |
| **Whisper (OpenAI)** | Speech-to-text transcription with word-level timestamps |
| **pydub** | Audio manipulation (beep overlay) |
| **MoviePy** | Video audio extraction & merging |

---

## 📁 Project Structure

```
SAFE TALK/
├── app.py                          # Main Streamlit application
├── config.py                       # Centralized configuration
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── model/
│   ├── __init__.py
│   ├── train_model.py              # ML model training pipeline
│   ├── offensive_words.py          # Offensive word dictionary with severity levels
│   └── offensive_classifier.pkl    # Saved trained model (generated)
│
├── utils/
│   ├── __init__.py
│   ├── text_filter.py              # Text classification & censoring
│   ├── audio_processor.py          # Audio transcription & beep replacement
│   ├── video_processor.py          # Video processing pipeline
│   └── report_generator.py         # Analysis report generation
│
├── assets/
│   └── style.css                   # Premium dark theme CSS
│
└── outputs/                        # Processed files (auto-generated)
    ├── audio/                      # Cleaned audio files
    └── video/                      # Cleaned video files
```

---

## 🚀 Installation & Setup

### Prerequisites

- **Python 3.8+**
- **FFmpeg** (required for audio/video processing)

### Step 1: Install FFmpeg

**Windows:**
```bash
# Using Chocolatey
choco install ffmpeg

# Or download from: https://ffmpeg.org/download.html
# Add to system PATH
```

**macOS:**
```bash
brew install ffmpeg
```

**Linux:**
```bash
sudo apt-get install ffmpeg
```

### Step 2: Install Python Dependencies

```bash
cd "SAFE TALK"
pip install -r requirements.txt
```

### Step 3: Train the ML Model

```bash
python model/train_model.py
```

This will:
- Download the Davidson Hate Speech dataset
- Train a TF-IDF + Logistic Regression classifier
- Save the model as `model/offensive_classifier.pkl`
- Generate training visualizations

### Step 4: Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📖 How It Works

### 1. Text Filter
- Enter or paste text in the text area
- The ML model classifies the entire text (Clean / Offensive / Hate Speech)
- Individual offensive words are detected using dictionary + ML approaches
- Offensive words are censored with configurable characters (*, #, █, etc.)
- Before/after comparison with highlighted offensive words

### 2. Audio Filter
1. **Upload** an audio file (WAV, MP3, OGG, FLAC, M4A)
2. **Whisper AI** transcribes the audio with word-level timestamps
3. **Detection engine** identifies offensive words in the transcript
4. **Beep generator** creates 1000Hz tones matching each word's duration
5. **Audio processor** replaces offensive segments with beep sounds
6. **Download** the cleaned audio file

### 3. Video Filter
1. **Upload** a video file (MP4, AVI, MOV, MKV, WebM)
2. **MoviePy** extracts the audio track
3. Audio goes through the same pipeline as Audio Filter
4. Cleaned audio is **merged back** with the original video
5. **Download** the cleaned video file

### 4. Analytics Dashboard
- Session-wide statistics and metrics
- Severity distribution (pie/donut chart)
- File type breakdown (bar chart)
- Most frequent offensive words (horizontal bar chart)
- Complete processing history table
- Downloadable session reports

---

## 🧠 ML Model Details

### Dataset
- **Davidson et al. "Hate Speech and Offensive Language" dataset**
- ~25,000 labeled tweets
- 3 classes: Hate Speech (0), Offensive Language (1), Clean (2)

### Pipeline
```
Text → Preprocessing → TF-IDF Vectorization → Logistic Regression → Classification
```

### Preprocessing
- Lowercase conversion
- URL/mention/hashtag removal
- Special character removal
- Whitespace normalization

### Model
- **TF-IDF Vectorizer**: max_features=15000, ngram_range=(1,3)
- **Logistic Regression**: balanced class weights, multinomial, L-BFGS solver

---

## ⚙️ Configuration

Edit `config.py` to customize:

```python
WHISPER_MODEL = "base"        # tiny, base, small, medium, large
BEEP_FREQUENCY = 1000         # Hz (standard censor beep)
BEEP_VOLUME = -6              # dB adjustment
MAX_AUDIO_SIZE_MB = 50        # Upload limit
MAX_VIDEO_SIZE_MB = 200       # Upload limit
```

---

## 📝 License

This project is for educational purposes.

---

## 👤 Author

**Dadi Abhiram** — B.Tech Project

---

<p align="center">
  🛡️ <strong>Safe Talk</strong> — Promoting respectful digital interactions and safer conversations.
</p>
