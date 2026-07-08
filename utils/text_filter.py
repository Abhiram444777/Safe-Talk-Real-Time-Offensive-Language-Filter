"""
Safe Talk — Text Filter Module
Provides text classification, offensive word detection, and text censoring.
Combines ML model predictions with dictionary-based filtering for robust detection.
"""

import os
import re
import pickle
import sys

import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_DIR, CLASS_LABELS, SEVERITY_MAP
from model.offensive_words import (
    OFFENSIVE_WORDS_DB, get_severity, is_offensive,
    get_severity_score, SEVERITY_COLORS, SEVERITY_LABELS,
    MILD, MODERATE, SEVERE
)


# ──────────────────────────────────────────────
# Load ML Model
# ──────────────────────────────────────────────
_model = None

def load_model():
    """Load the trained ML model pipeline."""
    global _model
    
    model_path = os.path.join(MODEL_DIR, "offensive_classifier.pkl")
    
    if not os.path.exists(model_path):
        print("[WARN] Model not found. Please run 'python model/train_model.py' first.")
        return None
    
    if _model is None:
        with open(model_path, 'rb') as f:
            _model = pickle.load(f)
        print("[OK] ML model loaded successfully.")
    
    return _model


def preprocess_text(text):
    """Clean text for model prediction (same as training preprocessing)."""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'\brt\b', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# ──────────────────────────────────────────────
# Text Classification (ML Model)
# ──────────────────────────────────────────────
def classify_text(text):
    """
    Classify text using the trained ML model.
    
    Returns:
        dict: {
            'label': str (class label),
            'class_id': int,
            'confidence': float (0-1),
            'probabilities': dict (class -> probability),
            'severity': str
        }
    """
    model = load_model()
    
    if model is None:
        # Fallback: dictionary-based classification
        return classify_text_fallback(text)
    
    clean_text = preprocess_text(text)
    
    if not clean_text:
        return {
            'label': 'Clean',
            'class_id': 2,
            'confidence': 1.0,
            'probabilities': {'Hate Speech': 0.0, 'Offensive Language': 0.0, 'Clean': 1.0},
            'severity': 'clean'
        }
    
    pred = model.predict([clean_text])[0]
    proba = model.predict_proba([clean_text])[0]
    
    probabilities = {}
    for i, p in enumerate(proba):
        probabilities[CLASS_LABELS[i]] = round(float(p), 4)
    
    return {
        'label': CLASS_LABELS[pred],
        'class_id': int(pred),
        'confidence': round(float(max(proba)), 4),
        'probabilities': probabilities,
        'severity': SEVERITY_MAP[pred]
    }


def classify_text_fallback(text):
    """Fallback classification using dictionary-based approach."""
    words = text.lower().split()
    offensive_found = [w for w in words if is_offensive(w)]
    
    if not offensive_found:
        return {
            'label': 'Clean',
            'class_id': 2,
            'confidence': 0.8,
            'probabilities': {'Hate Speech': 0.0, 'Offensive Language': 0.1, 'Clean': 0.9},
            'severity': 'clean'
        }
    
    # Check severity of found words
    severities = [get_severity(w) for w in offensive_found]
    
    if SEVERE in severities:
        return {
            'label': 'Offensive Language',
            'class_id': 1,
            'confidence': 0.85,
            'probabilities': {'Hate Speech': 0.1, 'Offensive Language': 0.85, 'Clean': 0.05},
            'severity': 'severe'
        }
    elif MODERATE in severities:
        return {
            'label': 'Offensive Language',
            'class_id': 1,
            'confidence': 0.7,
            'probabilities': {'Hate Speech': 0.05, 'Offensive Language': 0.7, 'Clean': 0.25},
            'severity': 'moderate'
        }
    else:
        return {
            'label': 'Offensive Language',
            'class_id': 1,
            'confidence': 0.55,
            'probabilities': {'Hate Speech': 0.0, 'Offensive Language': 0.55, 'Clean': 0.45},
            'severity': 'mild'
        }


# ──────────────────────────────────────────────
# Word-Level Offensive Detection
# ──────────────────────────────────────────────
def detect_offensive_words(text):
    """
    Detect offensive words in text with their positions and severity.
    Uses dictionary-based detection for word-level accuracy.
    
    Returns:
        list[dict]: [{
            'word': str,
            'severity': str,
            'start': int (char position),
            'end': int (char position),
            'index': int (word index)
        }]
    """
    if not text:
        return []
    
    detected = []
    words = text.split()
    
    # Use better_profanity as additional detection layer
    try:
        from better_profanity import profanity
        profanity.load_censor_words()
        use_bp = True
    except ImportError:
        use_bp = False
    
    char_pos = 0
    for i, word in enumerate(words):
        # Clean word for matching (remove punctuation)
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        
        # Check against our dictionary
        is_dict_offensive = is_offensive(clean_word)
        
        # Check against better_profanity
        is_bp_offensive = False
        if use_bp:
            try:
                is_bp_offensive = profanity.contains_profanity(clean_word)
            except:
                pass
        
        if is_dict_offensive or is_bp_offensive:
            severity = get_severity(clean_word) or MODERATE
            
            # Find actual position in text
            start = text.find(word, char_pos)
            if start == -1:
                start = char_pos
            end = start + len(word)
            
            detected.append({
                'word': word,
                'clean_word': clean_word,
                'severity': severity,
                'start': start,
                'end': end,
                'index': i
            })
        
        char_pos += len(word) + 1  # +1 for space
    
    return detected


# ──────────────────────────────────────────────
# Text Censoring
# ──────────────────────────────────────────────
def censor_text(text, censor_char='*', show_first=False):
    """
    Replace offensive words with censored versions.
    
    Args:
        text: Input text
        censor_char: Character to use for censoring (default: *)
        show_first: If True, show first letter (e.g., f***)
    
    Returns:
        dict: {
            'original': str,
            'censored': str,
            'flagged_words': list,
            'total_words': int,
            'offensive_count': int,
            'severity_score': float
        }
    """
    if not text:
        return {
            'original': '',
            'censored': '',
            'flagged_words': [],
            'total_words': 0,
            'offensive_count': 0,
            'severity_score': 0.0
        }
    
    detected = detect_offensive_words(text)
    censored = text
    
    # Replace from end to beginning to preserve positions
    for item in reversed(detected):
        word = item['word']
        if show_first and len(word) > 1:
            replacement = word[0] + censor_char * (len(word) - 1)
        else:
            replacement = censor_char * len(word)
        
        censored = censored[:item['start']] + replacement + censored[item['end']:]
    
    flagged_words = [d['word'] for d in detected]
    total_words = len(text.split())
    
    return {
        'original': text,
        'censored': censored,
        'flagged_words': flagged_words,
        'flagged_details': detected,
        'total_words': total_words,
        'offensive_count': len(detected),
        'clean_percentage': round(((total_words - len(detected)) / total_words * 100) if total_words > 0 else 100, 1),
        'severity_score': get_severity_score(flagged_words)
    }


# ──────────────────────────────────────────────
# Highlighted Text Generation (HTML)
# ──────────────────────────────────────────────
def generate_highlighted_html(text, mode='original'):
    """
    Generate HTML with offensive words highlighted.
    
    Args:
        text: Input text
        mode: 'original' (show strikethrough) or 'censored' (show beep replacement)
    
    Returns:
        str: HTML string
    """
    if not text:
        return ""
    
    detected = detect_offensive_words(text)
    
    if not detected:
        return f'<span class="word-clean">{text}</span>'
    
    html_parts = []
    last_end = 0
    
    for item in detected:
        # Add clean text before this word
        if item['start'] > last_end:
            clean_segment = text[last_end:item['start']]
            html_parts.append(f'<span class="word-clean">{clean_segment}</span>')
        
        # Add offensive word with highlighting
        word = text[item['start']:item['end']]
        if mode == 'original':
            html_parts.append(f'<span class="word-offensive" title="Severity: {item["severity"]}">{word}</span>')
        else:
            html_parts.append(f'<span class="word-beeped" title="Censored: {item["severity"]}">🔇 [BEEPED]</span>')
        
        last_end = item['end']
    
    # Add remaining text
    if last_end < len(text):
        html_parts.append(f'<span class="word-clean">{text[last_end:]}</span>')
    
    return ''.join(html_parts)


# ──────────────────────────────────────────────
# Analysis Summary
# ──────────────────────────────────────────────
def analyze_text(text):
    """
    Perform complete text analysis combining ML classification and word detection.
    
    Returns:
        dict: Complete analysis results
    """
    # ML classification
    classification = classify_text(text)
    
    # Word-level detection
    censor_result = censor_text(text)
    
    # Generate highlighted HTML
    original_html = generate_highlighted_html(text, mode='original')
    censored_html = generate_highlighted_html(text, mode='censored')
    
    # Severity breakdown
    severity_counts = {MILD: 0, MODERATE: 0, SEVERE: 0}
    for detail in censor_result.get('flagged_details', []):
        sev = detail.get('severity', MILD)
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
    
    return {
        'classification': classification,
        'censor_result': censor_result,
        'original_html': original_html,
        'censored_html': censored_html,
        'severity_breakdown': severity_counts,
        'is_clean': classification['class_id'] == 2 and censor_result['offensive_count'] == 0,
        'overall_severity': classification['severity'],
    }
