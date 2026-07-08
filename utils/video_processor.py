"""
Safe Talk — Video Processor Module
Extracts audio from video, processes it through the audio pipeline,
and merges the cleaned audio back into the video.
"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import OUTPUT_VIDEO_DIR
from utils.audio_processor import process_audio, transcribe_audio, find_offensive_in_transcript


# ──────────────────────────────────────────────
# Video Processing Pipeline
# ──────────────────────────────────────────────
def process_video(file_path, output_filename=None, progress_callback=None):
    """
    Complete video processing pipeline:
    1. Extract audio track from video
    2. Transcribe and detect offensive words
    3. Replace offensive segments with beep sounds
    4. Merge cleaned audio back with video
    5. Export the cleaned video
    
    Args:
        file_path: Path to the input video file
        output_filename: Custom output filename (optional)
        progress_callback: Function(progress, message) for progress updates
    
    Returns:
        dict: {
            'success': bool,
            'output_path': str,
            'transcript': dict,
            'offensive_words': list,
            'stats': dict,
            'error': str (if failed)
        }
    """
    def update_progress(progress, message):
        if progress_callback:
            progress_callback(progress, message)
        print(f"   [{progress:3.0f}%] {message}")
    
    temp_dir = None
    video = None
    cleaned_audio = None
    final_video = None
    
    try:
        from moviepy.editor import VideoFileClip, AudioFileClip
    except ImportError:
        try:
            from moviepy import VideoFileClip, AudioFileClip
        except ImportError:
            return {
                'success': False,
                'error': 'MoviePy not installed. Install with: pip install moviepy',
                'output_path': None,
                'transcript': None,
                'offensive_words': [],
                'stats': {}
            }
    
    try:
        # Create temp directory for intermediate files
        temp_dir = tempfile.mkdtemp(prefix="safetalk_")
        
        # 1. Load video
        update_progress(5, "Loading video file...")
        video = VideoFileClip(file_path)
        video_duration = video.duration
        update_progress(10, f"Video loaded: {video_duration:.1f}s, {video.size[0]}x{video.size[1]}")
        
        # 2. Check if video has audio
        if video.audio is None:
            video.close()
            return {
                'success': False,
                'error': 'Video has no audio track.',
                'output_path': None,
                'transcript': None,
                'offensive_words': [],
                'stats': {}
            }
        
        # 3. Extract audio
        update_progress(15, "Extracting audio track...")
        temp_audio_path = os.path.join(temp_dir, "extracted_audio.wav")
        video.audio.write_audiofile(temp_audio_path, logger=None)
        update_progress(25, "Audio extracted successfully")
        
        # 4. Process audio through our pipeline
        def audio_progress(progress, message):
            # Scale audio progress (25% to 75% of total)
            scaled = 25 + (progress * 0.5)
            update_progress(scaled, message)
        
        audio_result = process_audio(
            temp_audio_path,
            output_filename="temp_cleaned_audio.wav",
            progress_callback=audio_progress
        )
        
        if not audio_result['success']:
            video.close()
            return {
                'success': False,
                'error': f"Audio processing failed: {audio_result.get('error', 'Unknown error')}",
                'output_path': None,
                'transcript': audio_result.get('transcript'),
                'offensive_words': audio_result.get('offensive_words', []),
                'stats': {}
            }
        
        # 5. Merge cleaned audio with video
        update_progress(80, "Merging cleaned audio with video...")
        
        cleaned_audio = AudioFileClip(audio_result['output_path'])
        try:
            final_video = video.with_audio(cleaned_audio)
        except AttributeError:
            # Fallback for MoviePy < 2.0.0
            final_video = video.set_audio(cleaned_audio)
        
        # 6. Export
        update_progress(85, "Exporting cleaned video...")
        
        if output_filename is None:
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_filename = f"{base_name}_cleaned.mp4"
        
        output_path = os.path.join(OUTPUT_VIDEO_DIR, output_filename)
        
        final_video.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            logger=None
        )
        
        # We'll close these in the finally block
        
        update_progress(95, "Video export complete")
        
        # 7. Build stats
        stats = audio_result.get('stats', {})
        stats['video_duration'] = video_duration
        stats['video_size'] = f"{os.path.getsize(file_path) / (1024*1024):.1f} MB"
        stats['output_size'] = f"{os.path.getsize(output_path) / (1024*1024):.1f} MB"
        
        update_progress(100, f"Done! Saved: {output_filename}")
        
        return {
            'success': True,
            'output_path': output_path,
            'transcript': audio_result.get('transcript'),
            'offensive_words': audio_result.get('offensive_words', []),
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
    
    finally:
        # Close moviepy clips to release file handles
        for clip in [cleaned_audio, final_video, video]:
            if clip is not None:
                try:
                    clip.close()
                except:
                    pass
                    
        # Clean up temp directory
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except:
                pass


# ──────────────────────────────────────────────
# Extract Audio Only (utility)
# ──────────────────────────────────────────────
def extract_audio_from_video(video_path, output_path=None):
    """
    Extract just the audio track from a video file.
    
    Args:
        video_path: Path to the video file
        output_path: Output audio file path (optional)
    
    Returns:
        str: Path to the extracted audio file, or None on failure
    """
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        try:
            from moviepy import VideoFileClip
        except ImportError:
            print("[ERROR] MoviePy not installed.")
            return None
    
    try:
        video = VideoFileClip(video_path)
        
        if video.audio is None:
            video.close()
            return None
        
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            output_path = os.path.join(OUTPUT_VIDEO_DIR, f"{base_name}_audio.wav")
        
        video.audio.write_audiofile(output_path, logger=None)
        video.close()
        
        return output_path
        
    except Exception as e:
        print(f"[ERROR] Error extracting audio: {e}")
        return None


# ──────────────────────────────────────────────
# Get Video Info
# ──────────────────────────────────────────────
def get_video_info(video_path):
    """
    Get basic video information.
    
    Returns:
        dict: Video metadata (duration, resolution, fps, etc.)
    """
    try:
        from moviepy.editor import VideoFileClip
    except ImportError:
        try:
            from moviepy import VideoFileClip
        except ImportError:
            return None
    
    try:
        video = VideoFileClip(video_path)
        
        info = {
            'duration': video.duration,
            'width': video.size[0],
            'height': video.size[1],
            'fps': video.fps,
            'has_audio': video.audio is not None,
            'resolution': f"{video.size[0]}x{video.size[1]}",
            'file_size_mb': round(os.path.getsize(video_path) / (1024 * 1024), 2)
        }
        
        video.close()
        return info
        
    except Exception as e:
        return {'error': str(e)}
