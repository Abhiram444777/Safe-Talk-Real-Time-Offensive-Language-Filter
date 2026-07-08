"""
Safe Talk — Audio Processor Module
Transcribes audio using Whisper, detects offensive words, and replaces them with beep sounds.
"""

import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    BEEP_FREQUENCY, BEEP_VOLUME, SAMPLE_RATE, BEEP_PADDING_MS,
    WHISPER_MODEL, OUTPUT_AUDIO_DIR
)
from utils.text_filter import detect_offensive_words, censor_text, classify_text
from model.offensive_words import is_offensive, get_severity, MODERATE


# ──────────────────────────────────────────────
# Whisper Model Loader
# ──────────────────────────────────────────────
_whisper_model = None

def load_whisper_model(model_name=None):
    """Load the Whisper model for speech-to-text."""
    global _whisper_model
    
    if _whisper_model is not None:
        return _whisper_model
    
    model_name = model_name or WHISPER_MODEL
    
    try:
        import whisper
        print(f"[WHISPER] Loading Whisper '{model_name}' model...")
        _whisper_model = whisper.load_model(model_name)
        print("[OK] Whisper model loaded successfully.")
        return _whisper_model
    except ImportError:
        print("[ERROR] Whisper not installed. Install with: pip install openai-whisper")
        return None
    except Exception as e:
        print(f"[ERROR] Error loading Whisper model: {e}")
        return None


# ──────────────────────────────────────────────
# Beep Sound Generation
# ──────────────────────────────────────────────
def generate_beep(duration_ms, frequency=BEEP_FREQUENCY, sample_rate=SAMPLE_RATE, volume=BEEP_VOLUME):
    """
    Generate a beep/tone sound of specified duration.
    
    Args:
        duration_ms: Duration in milliseconds
        frequency: Tone frequency in Hz (default: 1000Hz)
        sample_rate: Audio sample rate
        volume: Volume adjustment in dB
    
    Returns:
        pydub.AudioSegment: The beep sound
    """
    from pydub import AudioSegment
    
    # Minimum beep duration (100ms for audibility)
    duration_ms = max(duration_ms, 100)
    
    # Generate sine wave
    num_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, num_samples, False)
    tone = np.sin(2 * np.pi * frequency * t)
    
    # Apply fade in/out to avoid clicks (10ms fade)
    fade_samples = min(int(sample_rate * 0.01), num_samples // 4)
    if fade_samples > 0:
        fade_in = np.linspace(0, 1, fade_samples)
        fade_out = np.linspace(1, 0, fade_samples)
        tone[:fade_samples] *= fade_in
        tone[-fade_samples:] *= fade_out
    
    # Convert to 16-bit PCM
    audio_array = (tone * 32767 * 0.7).astype(np.int16)
    
    # Create AudioSegment
    beep = AudioSegment(
        audio_array.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,  # 16-bit
        channels=1       # Mono
    )
    
    # Adjust volume
    beep = beep + volume
    
    return beep


# ──────────────────────────────────────────────
# Audio Transcription
# ──────────────────────────────────────────────
def transcribe_audio(file_path, model_name=None):
    """
    Transcribe audio file using Whisper with word-level timestamps.
    
    Args:
        file_path: Path to the audio file
        model_name: Whisper model size (tiny, base, small, medium, large)
    
    Returns:
        dict: {
            'text': str (full transcript),
            'words': list[dict] (word-level data with timestamps),
            'segments': list[dict] (segment-level data),
            'language': str,
            'duration': float (seconds)
        }
    """
    model = load_whisper_model(model_name)
    
    if model is None:
        return None
    
    print(f"[TRANSCRIBE] Transcribing: {os.path.basename(file_path)}...")
    
    try:
        # Transcribe with word-level timestamps
        result = model.transcribe(
            file_path,
            word_timestamps=True,
            verbose=False
        )
        
        # Extract word-level data
        words = []
        for segment in result.get('segments', []):
            for word_data in segment.get('words', []):
                words.append({
                    'word': word_data.get('word', '').strip(),
                    'start': float(word_data.get('start', 0)),
                    'end': float(word_data.get('end', 0)),
                    'probability': float(word_data.get('probability', 0))
                })
        
        # Calculate duration
        duration = 0
        if words:
            duration = words[-1]['end']
        elif result.get('segments'):
            duration = result['segments'][-1].get('end', 0)
        
        transcript = {
            'text': result.get('text', '').strip(),
            'words': words,
            'segments': result.get('segments', []),
            'language': result.get('language', 'en'),
            'duration': duration
        }
        
        print(f"   [OK] Transcription complete: {len(words)} words, {duration:.1f}s")
        return transcript
        
    except Exception as e:
        print(f"   [ERROR] Transcription error: {e}")
        return None


# ──────────────────────────────────────────────
# Offensive Word Detection in Transcript
# ──────────────────────────────────────────────
def find_offensive_in_transcript(transcript):
    """
    Identify offensive words in the transcript with their timestamps.
    
    Args:
        transcript: Transcript dict from transcribe_audio()
    
    Returns:
        list[dict]: Offensive words with timestamps and severity
    """
    if not transcript or not transcript.get('words'):
        return []
    
    offensive_segments = []
    
    # Also load better_profanity if available
    try:
        from better_profanity import profanity
        profanity.load_censor_words()
        use_bp = True
    except ImportError:
        use_bp = False
    
    import re
    
    for word_data in transcript['words']:
        word = word_data['word']
        # Clean word for checking
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        
        if not clean_word:
            continue
        
        # Check with our dictionary
        dict_offensive = is_offensive(clean_word)
        
        # Check with better_profanity
        bp_offensive = False
        if use_bp:
            try:
                bp_offensive = profanity.contains_profanity(clean_word)
            except:
                pass
        
        if dict_offensive or bp_offensive:
            severity = get_severity(clean_word) or MODERATE
            
            offensive_segments.append({
                'word': word,
                'clean_word': clean_word,
                'start': word_data['start'],
                'end': word_data['end'],
                'severity': severity,
                'probability': word_data.get('probability', 0)
            })
    
    return offensive_segments


# ──────────────────────────────────────────────
# Audio Processing Pipeline
# ──────────────────────────────────────────────
def process_audio(file_path, output_filename=None, progress_callback=None):
    """
    Complete audio processing pipeline:
    1. Transcribe audio with word timestamps
    2. Detect offensive words
    3. Replace offensive segments with beep sounds
    4. Export cleaned audio
    
    Args:
        file_path: Path to the input audio file
        output_filename: Custom output filename (optional)
        progress_callback: Function(progress, message) for progress updates
    
    Returns:
        dict: {
            'success': bool,
            'output_path': str,
            'transcript': dict,
            'offensive_words': list,
            'stats': dict
        }
    """
    from pydub import AudioSegment
    
    def update_progress(progress, message):
        if progress_callback:
            progress_callback(progress, message)
        print(f"   [{progress:3.0f}%] {message}")
    
    update_progress(0, "Loading audio file...")
    
    try:
        # 1. Load audio
        audio = AudioSegment.from_file(file_path)
        original_duration = len(audio) / 1000  # seconds
        update_progress(10, f"Audio loaded: {original_duration:.1f}s, {audio.channels}ch, {audio.frame_rate}Hz")
        
        # 2. Transcribe
        update_progress(15, "Transcribing audio with Whisper...")
        transcript = transcribe_audio(file_path)
        
        if transcript is None:
            return {
                'success': False,
                'error': 'Transcription failed. Make sure Whisper is installed.',
                'output_path': None,
                'transcript': None,
                'offensive_words': [],
                'stats': {}
            }
        
        update_progress(50, f"Transcription complete: {len(transcript['words'])} words")
        
        # 3. Find offensive words
        update_progress(55, "Detecting offensive content...")
        offensive_segments = find_offensive_in_transcript(transcript)
        update_progress(60, f"Found {len(offensive_segments)} offensive word(s)")
        
        # 4. Replace with beeps
        if offensive_segments:
            update_progress(65, "Generating beep replacements...")
            processed_audio = replace_segments_with_beep(audio, offensive_segments)
            update_progress(85, "Audio processing complete")
        else:
            processed_audio = audio
            update_progress(85, "No offensive content detected — audio is clean!")
        
        # 5. Export
        update_progress(90, "Exporting cleaned audio...")
        
        if output_filename is None:
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_filename = f"{base_name}_cleaned.wav"
        
        output_path = os.path.join(OUTPUT_AUDIO_DIR, output_filename)
        processed_audio.export(output_path, format="wav")
        
        update_progress(100, f"Saved: {output_filename}")
        
        # 6. Build stats
        total_words = len(transcript['words'])
        offensive_count = len(offensive_segments)
        
        stats = {
            'total_words': total_words,
            'offensive_count': offensive_count,
            'clean_count': total_words - offensive_count,
            'clean_percentage': round(((total_words - offensive_count) / total_words * 100) if total_words > 0 else 100, 1),
            'duration_seconds': original_duration,
            'offensive_words_list': [s['word'] for s in offensive_segments],
            'beeps_inserted': offensive_count,
        }
        
        # Text classification of full transcript
        if transcript['text']:
            classification = classify_text(transcript['text'])
            stats['classification'] = classification
        
        return {
            'success': True,
            'output_path': output_path,
            'transcript': transcript,
            'offensive_words': offensive_segments,
            'stats': stats
        }
        
    except Exception as e:
        update_progress(0, f"Error: {str(e)}")
        return {
            'success': False,
            'error': str(e),
            'output_path': None,
            'transcript': None,
            'offensive_words': [],
            'stats': {}
        }


# ──────────────────────────────────────────────
# Beep Replacement
# ──────────────────────────────────────────────
def replace_segments_with_beep(audio, offensive_segments):
    """
    Replace offensive word segments in audio with beep sounds.
    
    Args:
        audio: pydub.AudioSegment — original audio
        offensive_segments: list of dicts with 'start' and 'end' times (seconds)
    
    Returns:
        pydub.AudioSegment: Processed audio with beeps
    """
    from pydub import AudioSegment
    
    if not offensive_segments:
        return audio
    
    # Sort by start time
    segments = sorted(offensive_segments, key=lambda x: x['start'])
    
    # Build the processed audio by concatenating clean segments + beeps
    result = AudioSegment.empty()
    current_pos_ms = 0
    
    for seg in segments:
        start_ms = max(0, int(seg['start'] * 1000) - BEEP_PADDING_MS)
        end_ms = min(len(audio), int(seg['end'] * 1000) + BEEP_PADDING_MS)
        
        # Ensure we don't go backwards
        if start_ms < current_pos_ms:
            start_ms = current_pos_ms
        
        if end_ms <= start_ms:
            continue
        
        # Add clean audio before this offensive segment
        if start_ms > current_pos_ms:
            result += audio[current_pos_ms:start_ms]
        
        # Generate and add beep
        beep_duration = end_ms - start_ms
        beep = generate_beep(beep_duration, BEEP_FREQUENCY)
        
        # Match audio properties
        if audio.channels == 2:
            beep = beep.set_channels(2)
        beep = beep.set_frame_rate(audio.frame_rate)
        beep = beep.set_sample_width(audio.sample_width)
        
        result += beep
        current_pos_ms = end_ms
    
    # Add remaining clean audio
    if current_pos_ms < len(audio):
        result += audio[current_pos_ms:]
    
    return result


# ──────────────────────────────────────────────
# Generate Transcript HTML
# ──────────────────────────────────────────────
def generate_transcript_html(transcript, offensive_segments, mode='original'):
    """
    Generate styled HTML transcript with offensive words highlighted.
    
    Args:
        transcript: Transcript dict from transcribe_audio()
        offensive_segments: List of offensive word dicts
        mode: 'original' (show words with strikethrough) or 'censored' (show [BEEPED])
    
    Returns:
        str: HTML string
    """
    if not transcript or not transcript.get('words'):
        return "<p>No transcript available</p>"
    
    offensive_times = {(s['start'], s['end']): s for s in offensive_segments}
    html_parts = []
    
    for word_data in transcript['words']:
        word = word_data['word']
        
        # Check if this word is offensive (match by time)
        is_off = False
        for (start, end), seg in offensive_times.items():
            if abs(word_data['start'] - start) < 0.05 and abs(word_data['end'] - end) < 0.05:
                is_off = True
                break
        
        if is_off:
            if mode == 'original':
                html_parts.append(
                    f'<span class="word-offensive" title="Time: {word_data["start"]:.1f}s">{word}</span>'
                )
            else:
                html_parts.append(
                    f'<span class="word-beeped" title="Time: {word_data["start"]:.1f}s">🔇[BEEP]</span>'
                )
        else:
            html_parts.append(f'<span class="word-clean">{word}</span>')
    
    return ' '.join(html_parts)
