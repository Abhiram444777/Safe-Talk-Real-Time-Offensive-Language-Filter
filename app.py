"""
Safe Talk — Real-Time Offensive Language Filter
Main Streamlit Application

A comprehensive ML-powered system that identifies and mutes offensive
or inappropriate words in text, audio, and video content.
"""

import os
import sys
import tempfile
import time
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    APP_TITLE, APP_SUBTITLE, APP_ICON, APP_VERSION,
    ASSETS_DIR, AUDIO_FORMATS, VIDEO_FORMATS,
    MAX_AUDIO_SIZE_MB, MAX_VIDEO_SIZE_MB, OUTPUT_AUDIO_DIR, OUTPUT_VIDEO_DIR
)
from utils.text_filter import (
    analyze_text, censor_text, classify_text, detect_offensive_words,
    generate_highlighted_html, load_model
)
from model.offensive_words import (
    SEVERITY_COLORS, SEVERITY_LABELS, MILD, MODERATE, SEVERE,
    OFFENSIVE_WORDS_DB
)
from utils.report_generator import (
    generate_csv_report, generate_text_report, generate_session_summary
)


# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ──────────────────────────────────────────────
# Load Custom CSS
# ──────────────────────────────────────────────
def load_css():
    """Load custom CSS stylesheet."""
    css_path = os.path.join(ASSETS_DIR, "style.css")
    if os.path.exists(css_path):
        with open(css_path, 'r', encoding='utf-8') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

load_css()


# ──────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────
if 'session_history' not in st.session_state:
    st.session_state.session_history = []
if 'total_processed' not in st.session_state:
    st.session_state.total_processed = 0
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


# ──────────────────────────────────────────────
# Load ML Model (cached)
# ──────────────────────────────────────────────
@st.cache_resource
def init_model():
    """Initialize the ML model."""
    return load_model()


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────
def render_severity_meter(score, label="Content Safety Score"):
    """Render a visual severity meter."""
    # Invert: 0 = dangerous, 100 = safe
    safety_score = 100 - score
    
    if safety_score >= 70:
        color_class = "severity-low"
        status = "✅ Clean"
        color = "#10B981"
    elif safety_score >= 40:
        color_class = "severity-medium"
        status = "⚠️ Moderate"
        color = "#F59E0B"
    else:
        color_class = "severity-high"
        status = "🔴 Offensive"
        color = "#EF4444"
    
    st.markdown(f"""
    <div style="margin: 1rem 0;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-weight: 600; color: #F0F0FF; font-size: 0.95rem;">{label}</span>
            <span style="font-weight: 700; color: {color}; font-size: 1.1rem;">{safety_score:.0f}% Safe — {status}</span>
        </div>
        <div class="severity-meter">
            <div class="severity-fill {color_class}" style="width: {safety_score}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(icon, value, label, color="#7C3AED"):
    """Render a styled metric card."""
    return f"""
    <div class="metric-card">
        <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
        <div class="metric-value" style="background: linear-gradient(135deg, {color} 0%, {color}88 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def render_step_card(number, title, description, icon):
    """Render a how-it-works step card."""
    return f"""
    <div class="step-card">
        <div style="font-size: 2rem; margin-bottom: 0.5rem;">{icon}</div>
        <div class="step-number">{number}</div>
        <div class="step-title">{title}</div>
        <div class="step-desc">{description}</div>
    </div>
    """


def save_uploaded_file(uploaded_file):
    """Save an uploaded file to a temp location and return the path."""
    suffix = os.path.splitext(uploaded_file.name)[1]
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.getbuffer())
    temp_file.close()
    return temp_file.name


# ──────────────────────────────────────────────
# TAB: Home
# ──────────────────────────────────────────────
def render_home():
    """Render the Home/Dashboard page."""
    
    # Hero Section
    st.markdown("""
    <div class="hero-container">
        <div class="hero-badge">🛡️ AI-POWERED CONTENT SAFETY</div>
        <h1 class="hero-title">Safe Talk</h1>
        <p class="hero-subtitle">
            Real-Time Offensive Language Filter — Automatically detects and mutes 
            inappropriate content in text, audio, and video using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Stats overview
    session_summary = generate_session_summary(st.session_state.session_history)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("📄", session_summary['total_files'], "Files Processed", "#7C3AED"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("📝", session_summary['total_words'], "Words Analyzed", "#06B6D4"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("🚫", session_summary['total_offensive'], "Words Flagged", "#F43F5E"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("✅", f"{session_summary['avg_clean_pct']}%", "Avg Clean Rate", "#10B981"), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Features Section
    st.markdown("""
    <div class="results-header">✨ Features</div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <span class="feature-icon">📝</span>
            <div class="feature-title">Text Filter</div>
            <div class="feature-desc">Real-time offensive word detection with ML-powered classification and instant censoring.</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <span class="feature-icon">🎵</span>
            <div class="feature-title">Audio Filter</div>
            <div class="feature-desc">Upload audio files — offensive words are automatically detected and replaced with beep sounds.</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <span class="feature-icon">🎬</span>
            <div class="feature-title">Video Filter</div>
            <div class="feature-desc">Process video files — extract audio, filter offensive content, and get a clean video.</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="feature-card">
            <span class="feature-icon">📊</span>
            <div class="feature-title">Analytics</div>
            <div class="feature-desc">Visual analytics dashboard with charts, severity breakdowns, and session reports.</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # How It Works
    st.markdown("""
    <div class="results-header">⚙️ How It Works</div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(render_step_card(1, "Upload Content", "Upload text, audio, or video files through our intuitive interface.", "📤"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_step_card(2, "AI Analysis", "Our ML model (TF-IDF + Logistic Regression) analyzes the content for offensive language.", "🤖"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_step_card(3, "Filter & Beep", "Offensive words are censored in text or replaced with beep sounds in audio/video.", "🔇"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_step_card(4, "Download Clean", "Download the cleaned content and detailed analysis reports.", "⬇️"), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tech Stack
    st.markdown("""
    <div class="results-header">🛠️ Technology Stack</div>
    """, unsafe_allow_html=True)
    
    tech_data = {
        'Technology': ['Python', 'Pandas', 'NumPy', 'Scikit-learn', 'Matplotlib & Seaborn', 'Streamlit', 'Whisper (OpenAI)', 'pydub', 'MoviePy'],
        'Purpose': [
            'Core programming language',
            'Data manipulation & analysis',
            'Numerical operations & audio signal generation',
            'TF-IDF Vectorization + Logistic Regression classifier',
            'Analytics visualizations & charts',
            'Interactive web application framework',
            'Speech-to-text transcription with word timestamps',
            'Audio manipulation & beep overlay',
            'Video audio extraction & merging'
        ]
    }
    
    df_tech = pd.DataFrame(tech_data)
    st.dataframe(df_tech, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────
# TAB: Text Filter
# ──────────────────────────────────────────────
def render_text_filter():
    """Render the Text Filter page."""
    
    st.markdown("""
    <div class="results-header">📝 Text Filter — Real-Time Offensive Language Detection</div>
    <p style="color: #A0A0C0; margin-bottom: 1.5rem;">
        Type or paste text below to instantly detect and censor offensive language using our ML model and dictionary filter.
    </p>
    """, unsafe_allow_html=True)
    
    # Input section
    col_input, col_settings = st.columns([3, 1])
    
    with col_settings:
        st.markdown("""
        <div class="glass-card">
            <div style="font-weight: 700; color: #F0F0FF; margin-bottom: 0.75rem;">⚙️ Settings</div>
        </div>
        """, unsafe_allow_html=True)
        
        censor_char = st.selectbox("Censor Character", ['*', '#', '█', '•', '?'], index=0)
        show_first_letter = st.checkbox("Show first letter", value=False, help="e.g., f*** instead of ****")
    
    with col_input:
        input_text = st.text_area(
            "Enter text to analyze",
            height=180,
            placeholder="Type or paste your text here...\n\nExample: This is a sample text with some words that might be offensive.",
            key="text_input"
        )
    
    # Analyze button
    col_btn, _ = st.columns([1, 3])
    with col_btn:
        analyze_btn = st.button("🔍 Analyze Text", use_container_width=True, type="primary")
    
    if analyze_btn and input_text:
        with st.spinner("🔄 Analyzing text..."):
            # Perform analysis
            analysis = analyze_text(input_text)
            censor_result = censor_text(input_text, censor_char=censor_char, show_first=show_first_letter)
            
            # Store in session
            entry = {
                'source_type': 'text',
                'source_name': 'Text Input',
                'timestamp': datetime.now().isoformat(),
                'stats': {
                    'total_words': censor_result['total_words'],
                    'offensive_count': censor_result['offensive_count'],
                    'clean_count': censor_result['total_words'] - censor_result['offensive_count'],
                    'clean_percentage': censor_result['clean_percentage'],
                },
                'classification': analysis['classification'],
                'offensive_words': censor_result.get('flagged_details', []),
                'censor_result': censor_result,
            }
            st.session_state.session_history.append(entry)
            st.session_state.total_processed += 1
        
        # Results
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""<div class="results-header">📋 Analysis Results</div>""", unsafe_allow_html=True)
        
        # Severity Meter
        render_severity_meter(censor_result['severity_score'])
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(render_metric_card("📝", censor_result['total_words'], "Total Words", "#06B6D4"), unsafe_allow_html=True)
        with col2:
            st.markdown(render_metric_card("🚫", censor_result['offensive_count'], "Offensive Words", "#F43F5E"), unsafe_allow_html=True)
        with col3:
            st.markdown(render_metric_card("✅", f"{censor_result['clean_percentage']}%", "Clean Rate", "#10B981"), unsafe_allow_html=True)
        with col4:
            label = analysis['classification']['label']
            icon = "✅" if label == "Clean" else ("🔶" if label == "Offensive Language" else "🔴")
            confidence = analysis['classification']['confidence'] * 100
            st.markdown(render_metric_card(icon, f"{confidence:.0f}%", f"ML: {label}", "#7C3AED"), unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Before/After Comparison
        col_orig, col_clean = st.columns(2)
        
        with col_orig:
            st.markdown("""
            <div class="comparison-label label-original">📌 Original (Flagged)</div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="transcript-container">
                {analysis['original_html']}
            </div>
            """, unsafe_allow_html=True)
        
        with col_clean:
            st.markdown("""
            <div class="comparison-label label-cleaned">✅ Censored</div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="transcript-container" style="border-color: rgba(16, 185, 129, 0.3);">
                {censor_result['censored']}
            </div>
            """, unsafe_allow_html=True)
        
        # Flagged Words Table
        if censor_result['flagged_details']:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""<div class="results-header">🚩 Flagged Words Detail</div>""", unsafe_allow_html=True)
            
            flagged_df = pd.DataFrame([{
                'Word': d['word'],
                'Severity': SEVERITY_LABELS.get(d['severity'], d['severity']),
                'Position': f"Word #{d['index'] + 1}"
            } for d in censor_result['flagged_details']])
            
            st.dataframe(flagged_df, use_container_width=True, hide_index=True)
        
        # ML Classification Details
        with st.expander("🤖 ML Classification Details"):
            probs = analysis['classification']['probabilities']
            
            prob_df = pd.DataFrame({
                'Category': list(probs.keys()),
                'Probability': [f"{v*100:.2f}%" for v in probs.values()],
                'Score': list(probs.values())
            })
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
        
        # Download report
        st.markdown("<br>", unsafe_allow_html=True)
        report_data = {
            'source_type': 'Text',
            'source_name': 'Text Input',
            'stats': entry['stats'],
            'classification': analysis['classification'],
            'offensive_words': censor_result.get('flagged_details', []),
            'censor_result': censor_result,
        }
        csv_report = generate_csv_report(report_data)
        
        st.download_button(
            label="📥 Download Analysis Report (CSV)",
            data=csv_report,
            file_name=f"safetalk_text_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    elif analyze_btn and not input_text:
        st.warning("⚠️ Please enter some text to analyze.")


# ──────────────────────────────────────────────
# TAB: Audio Filter
# ──────────────────────────────────────────────
def render_audio_filter():
    """Render the Audio Filter page."""
    
    st.markdown("""
    <div class="results-header">🎵 Audio Filter — Upload & Clean Audio Files</div>
    <p style="color: #A0A0C0; margin-bottom: 1.5rem;">
        Upload an audio file to automatically detect offensive words and replace them with beep sounds.
        Powered by OpenAI Whisper for accurate speech-to-text transcription.
    </p>
    """, unsafe_allow_html=True)
    
    # File uploader
    uploaded_audio = st.file_uploader(
        "Upload Audio File",
        type=AUDIO_FORMATS,
        help=f"Supported formats: {', '.join(AUDIO_FORMATS)} | Max size: {MAX_AUDIO_SIZE_MB}MB",
        key="audio_uploader"
    )
    
    if uploaded_audio:
        # Show file info
        file_size_mb = len(uploaded_audio.getbuffer()) / (1024 * 1024)
        
        st.markdown(f"""
        <div class="glass-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-weight: 700; color: #F0F0FF;">📁 {uploaded_audio.name}</span>
                    <span class="stat-pill">{file_size_mb:.1f} MB</span>
                    <span class="stat-pill">{uploaded_audio.type}</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Play original audio
        st.markdown("""
        <div class="comparison-label label-original">🔊 Original Audio</div>
        """, unsafe_allow_html=True)
        st.audio(uploaded_audio, format=uploaded_audio.type)
        
        # Process button
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            process_btn = st.button("🔧 Process Audio", use_container_width=True, type="primary")
        
        if process_btn:
            if file_size_mb > MAX_AUDIO_SIZE_MB:
                st.error(f"❌ File too large! Maximum size: {MAX_AUDIO_SIZE_MB}MB")
                return
            
            # Save uploaded file
            temp_path = save_uploaded_file(uploaded_audio)
            
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(progress, message):
                progress_bar.progress(min(int(progress), 100))
                status_text.markdown(f"""
                <div class="processing-animation">
                    <div class="pulse-dot"></div>
                    <span>{message}</span>
                </div>
                """, unsafe_allow_html=True)
            
            # Import and process
            try:
                from utils.audio_processor import process_audio, generate_transcript_html
                
                result = process_audio(temp_path, progress_callback=update_progress)
                
                # Clean up temp file
                try:
                    os.unlink(temp_path)
                except Exception as e:
                    print(f"Warning: Could not delete temp file {temp_path}: {e}")
                
                if result['success']:
                    progress_bar.progress(100)
                    status_text.success("✅ Audio processing complete!")
                    
                    # Store in session
                    entry = {
                        'source_type': 'audio',
                        'source_name': uploaded_audio.name,
                        'timestamp': datetime.now().isoformat(),
                        'stats': result['stats'],
                        'offensive_words': result['offensive_words'],
                        'transcript': result.get('transcript'),
                    }
                    st.session_state.session_history.append(entry)
                    st.session_state.total_processed += 1
                    
                    # Results
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("""<div class="results-header">📋 Processing Results</div>""", unsafe_allow_html=True)
                    
                    # Severity Meter
                    severity_score = 0
                    total = result['stats'].get('total_words', 1)
                    off = result['stats'].get('offensive_count', 0)
                    if total > 0:
                        severity_score = (off / total) * 100
                    render_severity_meter(severity_score)
                    
                    # Metrics
                    stats = result['stats']
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown(render_metric_card("📝", stats.get('total_words', 0), "Total Words", "#06B6D4"), unsafe_allow_html=True)
                    with col2:
                        st.markdown(render_metric_card("🚫", stats.get('offensive_count', 0), "Offensive Words", "#F43F5E"), unsafe_allow_html=True)
                    with col3:
                        st.markdown(render_metric_card("🔊", stats.get('beeps_inserted', 0), "Beeps Inserted", "#7C3AED"), unsafe_allow_html=True)
                    with col4:
                        st.markdown(render_metric_card("⏱️", f"{stats.get('duration_seconds', 0):.1f}s", "Duration", "#F59E0B"), unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Before/After Audio
                    col_orig, col_clean = st.columns(2)
                    
                    with col_orig:
                        st.markdown("""
                        <div class="comparison-label label-original">🔊 Original Audio</div>
                        """, unsafe_allow_html=True)
                        st.audio(uploaded_audio, format=uploaded_audio.type)
                    
                    with col_clean:
                        st.markdown("""
                        <div class="comparison-label label-cleaned">✅ Cleaned Audio (with Beeps)</div>
                        """, unsafe_allow_html=True)
                        if os.path.exists(result['output_path']):
                            st.audio(result['output_path'], format="audio/wav")
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Transcript comparison
                    if result.get('transcript'):
                        st.markdown("""<div class="results-header">📜 Transcript</div>""", unsafe_allow_html=True)
                        
                        col_t1, col_t2 = st.columns(2)
                        
                        with col_t1:
                            st.markdown("""
                            <div class="comparison-label label-original">Original Transcript</div>
                            """, unsafe_allow_html=True)
                            
                            original_html = generate_transcript_html(
                                result['transcript'], result['offensive_words'], mode='original'
                            )
                            st.markdown(f"""
                            <div class="transcript-container">{original_html}</div>
                            """, unsafe_allow_html=True)
                        
                        with col_t2:
                            st.markdown("""
                            <div class="comparison-label label-cleaned">Cleaned Transcript</div>
                            """, unsafe_allow_html=True)
                            
                            censored_html = generate_transcript_html(
                                result['transcript'], result['offensive_words'], mode='censored'
                            )
                            st.markdown(f"""
                            <div class="transcript-container" style="border-color: rgba(16, 185, 129, 0.3);">{censored_html}</div>
                            """, unsafe_allow_html=True)
                    
                    # Flagged words table
                    if result['offensive_words']:
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown("""<div class="results-header">🚩 Flagged Words</div>""", unsafe_allow_html=True)
                        
                        flagged_df = pd.DataFrame([{
                            'Word': w['word'],
                            'Severity': SEVERITY_LABELS.get(w['severity'], w['severity']),
                            'Start Time': f"{w['start']:.2f}s",
                            'End Time': f"{w['end']:.2f}s",
                        } for w in result['offensive_words']])
                        
                        st.dataframe(flagged_df, use_container_width=True, hide_index=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Download buttons
                    col_dl1, col_dl2 = st.columns(2)
                    
                    with col_dl1:
                        if os.path.exists(result['output_path']):
                            with open(result['output_path'], 'rb') as f:
                                st.download_button(
                                    label="⬇️ Download Cleaned Audio",
                                    data=f.read(),
                                    file_name=os.path.basename(result['output_path']),
                                    mime="audio/wav",
                                    use_container_width=True
                                )
                    
                    with col_dl2:
                        report_data = {
                            'source_type': 'Audio',
                            'source_name': uploaded_audio.name,
                            'stats': result['stats'],
                            'offensive_words': result['offensive_words'],
                            'transcript': result.get('transcript'),
                        }
                        csv_report = generate_csv_report(report_data)
                        st.download_button(
                            label="📥 Download Report (CSV)",
                            data=csv_report,
                            file_name=f"safetalk_audio_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                
                else:
                    progress_bar.empty()
                    status_text.error(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
                    
                    st.info("💡 **Troubleshooting Tips:**\n"
                            "- Make sure Whisper is installed: `pip install openai-whisper`\n"
                            "- Make sure FFmpeg is installed and in your PATH\n"
                            "- Try a smaller audio file first")
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("💡 Make sure all dependencies are installed:\n"
                        "```\npip install openai-whisper pydub\n```")


# ──────────────────────────────────────────────
# TAB: Video Filter
# ──────────────────────────────────────────────
def render_video_filter():
    """Render the Video Filter page."""
    
    st.markdown("""
    <div class="results-header">🎬 Video Filter — Upload & Clean Video Files</div>
    <p style="color: #A0A0C0; margin-bottom: 1.5rem;">
        Upload a video file to extract its audio, detect offensive words, replace them with beep sounds,
        and get a cleaned video with the filtered audio track.
    </p>
    """, unsafe_allow_html=True)
    
    # File uploader
    uploaded_video = st.file_uploader(
        "Upload Video File",
        type=VIDEO_FORMATS,
        help=f"Supported formats: {', '.join(VIDEO_FORMATS)} | Max size: {MAX_VIDEO_SIZE_MB}MB",
        key="video_uploader"
    )
    
    if uploaded_video:
        file_size_mb = len(uploaded_video.getbuffer()) / (1024 * 1024)
        
        st.markdown(f"""
        <div class="glass-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <span style="font-weight: 700; color: #F0F0FF;">🎬 {uploaded_video.name}</span>
                    <span class="stat-pill">{file_size_mb:.1f} MB</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Play original video
        st.markdown("""
        <div class="comparison-label label-original">🎬 Original Video</div>
        """, unsafe_allow_html=True)
        st.video(uploaded_video)
        
        # Process button
        col_btn, _ = st.columns([1, 3])
        with col_btn:
            process_btn = st.button("🔧 Process Video", use_container_width=True, type="primary")
        
        if process_btn:
            if file_size_mb > MAX_VIDEO_SIZE_MB:
                st.error(f"❌ File too large! Maximum size: {MAX_VIDEO_SIZE_MB}MB")
                return
            
            # Save uploaded file
            temp_path = save_uploaded_file(uploaded_video)
            
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(progress, message):
                progress_bar.progress(min(int(progress), 100))
                status_text.markdown(f"""
                <div class="processing-animation">
                    <div class="pulse-dot"></div>
                    <span>{message}</span>
                </div>
                """, unsafe_allow_html=True)
            
            try:
                from utils.video_processor import process_video
                from utils.audio_processor import generate_transcript_html
                
                result = process_video(temp_path, progress_callback=update_progress)
                
                # Clean up temp file
                try:
                    os.unlink(temp_path)
                except Exception as e:
                    print(f"Warning: Could not delete temp file {temp_path}: {e}")
                
                if result['success']:
                    progress_bar.progress(100)
                    status_text.success("✅ Video processing complete!")
                    
                    # Store in session
                    entry = {
                        'source_type': 'video',
                        'source_name': uploaded_video.name,
                        'timestamp': datetime.now().isoformat(),
                        'stats': result['stats'],
                        'offensive_words': result['offensive_words'],
                        'transcript': result.get('transcript'),
                    }
                    st.session_state.session_history.append(entry)
                    st.session_state.total_processed += 1
                    
                    # Results
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("""<div class="results-header">📋 Processing Results</div>""", unsafe_allow_html=True)
                    
                    # Metrics
                    stats = result['stats']
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.markdown(render_metric_card("📝", stats.get('total_words', 0), "Total Words", "#06B6D4"), unsafe_allow_html=True)
                    with col2:
                        st.markdown(render_metric_card("🚫", stats.get('offensive_count', 0), "Offensive Words", "#F43F5E"), unsafe_allow_html=True)
                    with col3:
                        st.markdown(render_metric_card("🔊", stats.get('beeps_inserted', 0), "Beeps Inserted", "#7C3AED"), unsafe_allow_html=True)
                    with col4:
                        st.markdown(render_metric_card("⏱️", f"{stats.get('video_duration', 0):.1f}s", "Duration", "#F59E0B"), unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Before/After Video
                    col_orig, col_clean = st.columns(2)
                    
                    with col_orig:
                        st.markdown("""
                        <div class="comparison-label label-original">🎬 Original Video</div>
                        """, unsafe_allow_html=True)
                        st.video(uploaded_video)
                    
                    with col_clean:
                        st.markdown("""
                        <div class="comparison-label label-cleaned">✅ Cleaned Video</div>
                        """, unsafe_allow_html=True)
                        if os.path.exists(result['output_path']):
                            st.video(result['output_path'])
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Transcript
                    if result.get('transcript'):
                        st.markdown("""<div class="results-header">📜 Transcript</div>""", unsafe_allow_html=True)
                        
                        col_t1, col_t2 = st.columns(2)
                        
                        with col_t1:
                            st.markdown("""
                            <div class="comparison-label label-original">Original Transcript</div>
                            """, unsafe_allow_html=True)
                            original_html = generate_transcript_html(
                                result['transcript'], result['offensive_words'], mode='original'
                            )
                            st.markdown(f"""
                            <div class="transcript-container">{original_html}</div>
                            """, unsafe_allow_html=True)
                        
                        with col_t2:
                            st.markdown("""
                            <div class="comparison-label label-cleaned">Cleaned Transcript</div>
                            """, unsafe_allow_html=True)
                            censored_html = generate_transcript_html(
                                result['transcript'], result['offensive_words'], mode='censored'
                            )
                            st.markdown(f"""
                            <div class="transcript-container" style="border-color: rgba(16, 185, 129, 0.3);">{censored_html}</div>
                            """, unsafe_allow_html=True)
                    
                    # Flagged words
                    if result['offensive_words']:
                        st.markdown("<br>", unsafe_allow_html=True)
                        st.markdown("""<div class="results-header">🚩 Flagged Words</div>""", unsafe_allow_html=True)
                        
                        flagged_df = pd.DataFrame([{
                            'Word': w['word'],
                            'Severity': SEVERITY_LABELS.get(w['severity'], w['severity']),
                            'Start': f"{w['start']:.2f}s",
                            'End': f"{w['end']:.2f}s",
                        } for w in result['offensive_words']])
                        
                        st.dataframe(flagged_df, use_container_width=True, hide_index=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Downloads
                    col_dl1, col_dl2 = st.columns(2)
                    
                    with col_dl1:
                        if os.path.exists(result['output_path']):
                            with open(result['output_path'], 'rb') as f:
                                st.download_button(
                                    label="⬇️ Download Cleaned Video",
                                    data=f.read(),
                                    file_name=os.path.basename(result['output_path']),
                                    mime="video/mp4",
                                    use_container_width=True
                                )
                    
                    with col_dl2:
                        report_data = {
                            'source_type': 'Video',
                            'source_name': uploaded_video.name,
                            'stats': result['stats'],
                            'offensive_words': result['offensive_words'],
                            'transcript': result.get('transcript'),
                        }
                        csv_report = generate_csv_report(report_data)
                        st.download_button(
                            label="📥 Download Report (CSV)",
                            data=csv_report,
                            file_name=f"safetalk_video_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                
                else:
                    progress_bar.empty()
                    status_text.error(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
                    
                    st.info("💡 **Troubleshooting Tips:**\n"
                            "- Make sure MoviePy is installed: `pip install moviepy`\n"
                            "- Make sure FFmpeg is installed and in your PATH\n"
                            "- Ensure the video has an audio track")
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")


# ──────────────────────────────────────────────
# TAB: Analytics
# ──────────────────────────────────────────────
def render_analytics():
    """Render the Analytics Dashboard page."""
    
    st.markdown("""
    <div class="results-header">📊 Analytics Dashboard</div>
    <p style="color: #A0A0C0; margin-bottom: 1.5rem;">
        Visual analytics of your content filtering session. Process files in the other tabs to populate this dashboard.
    </p>
    """, unsafe_allow_html=True)
    
    session_summary = generate_session_summary(st.session_state.session_history)
    
    # Overview Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(render_metric_card("📄", session_summary['total_files'], "Files Processed", "#7C3AED"), unsafe_allow_html=True)
    with col2:
        st.markdown(render_metric_card("📝", session_summary['total_words'], "Words Analyzed", "#06B6D4"), unsafe_allow_html=True)
    with col3:
        st.markdown(render_metric_card("🚫", session_summary['total_offensive'], "Words Flagged", "#F43F5E"), unsafe_allow_html=True)
    with col4:
        st.markdown(render_metric_card("✅", f"{session_summary['avg_clean_pct']}%", "Avg Clean Rate", "#10B981"), unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    if not st.session_state.session_history:
        st.info("📭 No data yet! Process some text, audio, or video files to see analytics here.")
        
        # Show demo/sample analytics
        st.markdown("""<div class="results-header">📈 Sample Analytics (Demo)</div>""", unsafe_allow_html=True)
        render_demo_analytics()
        return
    
    # Charts
    col_chart1, col_chart2 = st.columns(2)
    
    # Set dark theme for matplotlib
    plt.rcParams.update({
        'figure.facecolor': '#0A0A1A',
        'axes.facecolor': '#111128',
        'text.color': '#F0F0FF',
        'axes.labelcolor': '#A0A0C0',
        'xtick.color': '#A0A0C0',
        'ytick.color': '#A0A0C0',
        'axes.edgecolor': '#2A2A4E',
        'grid.color': '#1A1A3E',
    })
    
    with col_chart1:
        st.markdown("""<div class="results-header">🔴 Severity Distribution</div>""", unsafe_allow_html=True)
        
        sev_counts = session_summary['severity_counts']
        if sum(sev_counts.values()) > 0:
            fig, ax = plt.subplots(figsize=(6, 4))
            
            labels = ['Mild', 'Moderate', 'Severe']
            values = [sev_counts.get('mild', 0), sev_counts.get('moderate', 0), sev_counts.get('severe', 0)]
            colors = ['#FBBF24', '#F97316', '#EF4444']
            
            # Only include non-zero values
            filtered = [(l, v, c) for l, v, c in zip(labels, values, colors) if v > 0]
            if filtered:
                labels, values, colors = zip(*filtered)
                
                wedges, texts, autotexts = ax.pie(
                    values, labels=labels, colors=colors, autopct='%1.1f%%',
                    startangle=90, pctdistance=0.85,
                    textprops={'color': '#F0F0FF', 'fontweight': 'bold'}
                )
                
                # Draw center circle for donut chart
                centre = plt.Circle((0, 0), 0.60, fc='#111128')
                ax.add_artist(centre)
                ax.set_title('Severity Breakdown', fontsize=14, fontweight='bold', pad=15, color='#F0F0FF')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        else:
            st.info("No offensive words detected in this session.")
    
    with col_chart2:
        st.markdown("""<div class="results-header">📁 Files by Type</div>""", unsafe_allow_html=True)
        
        files_by_type = session_summary['files_by_type']
        if files_by_type:
            fig, ax = plt.subplots(figsize=(6, 4))
            
            type_labels = list(files_by_type.keys())
            type_values = list(files_by_type.values())
            type_colors = {'text': '#7C3AED', 'audio': '#06B6D4', 'video': '#F43F5E'}
            colors = [type_colors.get(t, '#888') for t in type_labels]
            
            bars = ax.bar(
                [t.capitalize() for t in type_labels],
                type_values,
                color=colors,
                edgecolor='white',
                linewidth=0.5,
                alpha=0.85,
                width=0.5
            )
            
            for bar, val in zip(bars, type_values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        str(val), ha='center', va='bottom', fontweight='bold',
                        fontsize=12, color='#F0F0FF')
            
            ax.set_title('Files Processed by Type', fontsize=14, fontweight='bold', pad=15, color='#F0F0FF')
            ax.set_ylabel('Count', fontsize=11)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Word frequency chart
    if session_summary['all_offensive_words']:
        st.markdown("""<div class="results-header">📊 Most Frequent Offensive Words</div>""", unsafe_allow_html=True)
        
        word_freq = pd.Series(session_summary['all_offensive_words']).value_counts().head(15)
        
        fig, ax = plt.subplots(figsize=(12, 5))
        
        colors_grad = sns.color_palette("RdPu_r", len(word_freq))
        bars = ax.barh(word_freq.index[::-1], word_freq.values[::-1],
                       color=colors_grad, edgecolor='white', linewidth=0.5, alpha=0.85)
        
        for bar, val in zip(bars, word_freq.values[::-1]):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                    str(val), ha='left', va='center', fontweight='bold',
                    fontsize=10, color='#F0F0FF')
        
        ax.set_title('Top Flagged Words', fontsize=14, fontweight='bold', pad=15, color='#F0F0FF')
        ax.set_xlabel('Frequency', fontsize=11)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Processing History Table
    st.markdown("""<div class="results-header">📋 Processing History</div>""", unsafe_allow_html=True)
    
    history_df = pd.DataFrame([{
        'Type': entry.get('source_type', 'N/A').capitalize(),
        'Source': entry.get('source_name', 'N/A'),
        'Words': entry.get('stats', {}).get('total_words', 0),
        'Flagged': entry.get('stats', {}).get('offensive_count', 0),
        'Clean %': f"{entry.get('stats', {}).get('clean_percentage', 100)}%",
        'Time': entry.get('timestamp', 'N/A')[:19]
    } for entry in st.session_state.session_history])
    
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    
    # Export session report
    st.markdown("<br>", unsafe_allow_html=True)
    
    full_report = generate_csv_report({
        'source_type': 'Session Summary',
        'source_name': f"{session_summary['total_files']} files",
        'stats': {
            'total_words': session_summary['total_words'],
            'offensive_count': session_summary['total_offensive'],
            'clean_count': session_summary.get('total_clean', 0),
            'clean_percentage': session_summary['avg_clean_pct'],
        },
        'offensive_words': [{'word': w, 'severity': 'N/A', 'start': 'N/A', 'end': 'N/A'} 
                           for w in session_summary['all_offensive_words']],
    })
    
    st.download_button(
        label="📥 Download Full Session Report (CSV)",
        data=full_report,
        file_name=f"safetalk_session_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True
    )


def render_demo_analytics():
    """Render demo analytics charts for when no session data exists."""
    
    plt.rcParams.update({
        'figure.facecolor': '#0A0A1A',
        'axes.facecolor': '#111128',
        'text.color': '#F0F0FF',
        'axes.labelcolor': '#A0A0C0',
        'xtick.color': '#A0A0C0',
        'ytick.color': '#A0A0C0',
        'axes.edgecolor': '#2A2A4E',
        'grid.color': '#1A1A3E',
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Sample severity distribution
        fig, ax = plt.subplots(figsize=(6, 4))
        
        labels = ['Clean', 'Mild', 'Moderate', 'Severe']
        values = [65, 15, 12, 8]
        colors = ['#10B981', '#FBBF24', '#F97316', '#EF4444']
        explode = (0.05, 0, 0, 0)
        
        wedges, texts, autotexts = ax.pie(
            values, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, explode=explode, pctdistance=0.85,
            textprops={'color': '#F0F0FF', 'fontweight': 'bold'}
        )
        
        centre = plt.Circle((0, 0), 0.60, fc='#111128')
        ax.add_artist(centre)
        ax.set_title('Sample Content Distribution', fontsize=14, fontweight='bold', pad=15, color='#F0F0FF')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    with col2:
        # Sample classification performance
        fig, ax = plt.subplots(figsize=(6, 4))
        
        categories = ['Hate Speech', 'Offensive', 'Clean']
        precision = [0.85, 0.92, 0.95]
        recall = [0.78, 0.88, 0.96]
        
        x = np.arange(len(categories))
        width = 0.3
        
        bars1 = ax.bar(x - width/2, precision, width, label='Precision',
                       color='#7C3AED', alpha=0.85, edgecolor='white', linewidth=0.5)
        bars2 = ax.bar(x + width/2, recall, width, label='Recall',
                       color='#06B6D4', alpha=0.85, edgecolor='white', linewidth=0.5)
        
        ax.set_title('Model Performance (Sample)', fontsize=14, fontweight='bold', pad=15, color='#F0F0FF')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel('Score', fontsize=11)
        ax.legend(facecolor='#111128', edgecolor='#2A2A4E')
        
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color='#A78BFA')
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color='#67E8F9')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Sample word cloud info
    st.markdown("""
    <div class="glass-card">
        <div style="text-align: center; padding: 1rem;">
            <span style="font-size: 2rem;">📊</span>
            <p style="color: #A0A0C0; margin-top: 0.5rem;">
                Process some content to see your personalized analytics here!
                The charts above are sample data for demonstration.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Main App Layout
# ──────────────────────────────────────────────
def main():
    """Main application entry point."""
    
    # Try to load the ML model
    try:
        init_model()
        st.session_state.model_loaded = True
    except:
        st.session_state.model_loaded = False
    
    # Tab navigation
    tab_home, tab_text, tab_audio, tab_video, tab_analytics = st.tabs([
        "🏠 Home",
        "📝 Text Filter",
        "🎵 Audio Filter",
        "🎬 Video Filter",
        "📊 Analytics"
    ])
    
    with tab_home:
        render_home()
    
    with tab_text:
        render_text_filter()
    
    with tab_audio:
        render_audio_filter()
    
    with tab_video:
        render_video_filter()
    
    with tab_analytics:
        render_analytics()
    
    # Footer
    st.markdown("""
    <br><br>
    <div style="text-align: center; padding: 2rem 0; border-top: 1px solid rgba(255,255,255,0.08);">
        <p style="color: #6B6B8D; font-size: 0.85rem;">
            🛡️ <strong>Safe Talk</strong> v{version} — Real-Time Offensive Language Filter<br>
            Built with Python, Scikit-learn, Whisper, Streamlit & ❤️<br>
            Promoting respectful digital interactions and safer conversations.
        </p>
    </div>
    """.format(version=APP_VERSION), unsafe_allow_html=True)


main()
