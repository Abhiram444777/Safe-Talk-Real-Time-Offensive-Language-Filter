"""
Safe Talk — Report Generator Module
Generates downloadable analysis reports in CSV format.
"""

import os
import sys
import csv
import io
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ──────────────────────────────────────────────
# CSV Report Generation
# ──────────────────────────────────────────────
def generate_csv_report(analysis_data, filename=None):
    """
    Generate a CSV analysis report.
    
    Args:
        analysis_data: dict with analysis results
        filename: Optional filename
    
    Returns:
        str: CSV content as string
    """
    output = io.StringIO()
    writer = csv.writer(output)
    
    # Header section
    writer.writerow(['Safe Talk — Analysis Report'])
    writer.writerow(['Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
    writer.writerow([])
    
    # Summary
    writer.writerow(['=== SUMMARY ==='])
    
    if 'source_type' in analysis_data:
        writer.writerow(['Source Type', analysis_data['source_type']])
    if 'source_name' in analysis_data:
        writer.writerow(['Source File', analysis_data['source_name']])
    
    stats = analysis_data.get('stats', {})
    
    writer.writerow(['Total Words', stats.get('total_words', 'N/A')])
    writer.writerow(['Offensive Words Found', stats.get('offensive_count', 0)])
    writer.writerow(['Clean Words', stats.get('clean_count', 'N/A')])
    writer.writerow(['Clean Percentage', f"{stats.get('clean_percentage', 100)}%"])
    
    if 'duration_seconds' in stats:
        writer.writerow(['Audio Duration', f"{stats['duration_seconds']:.1f}s"])
    if 'beeps_inserted' in stats:
        writer.writerow(['Beeps Inserted', stats['beeps_inserted']])
    
    # Classification
    classification = stats.get('classification', analysis_data.get('classification', {}))
    if classification:
        writer.writerow([])
        writer.writerow(['=== ML CLASSIFICATION ==='])
        writer.writerow(['Label', classification.get('label', 'N/A')])
        writer.writerow(['Confidence', f"{classification.get('confidence', 0) * 100:.1f}%"])
        writer.writerow(['Severity', classification.get('severity', 'N/A')])
        
        probs = classification.get('probabilities', {})
        for label, prob in probs.items():
            writer.writerow([f'  P({label})', f"{prob * 100:.2f}%"])
    
    # Offensive words detail
    offensive_words = analysis_data.get('offensive_words', [])
    if offensive_words:
        writer.writerow([])
        writer.writerow(['=== OFFENSIVE WORDS DETECTED ==='])
        writer.writerow(['Word', 'Severity', 'Start Time (s)', 'End Time (s)'])
        
        for word in offensive_words:
            writer.writerow([
                word.get('word', word.get('clean_word', 'N/A')),
                word.get('severity', 'N/A'),
                f"{word.get('start', 'N/A')}",
                f"{word.get('end', 'N/A')}"
            ])
    
    # Transcript
    transcript = analysis_data.get('transcript', {})
    if transcript and transcript.get('text'):
        writer.writerow([])
        writer.writerow(['=== FULL TRANSCRIPT ==='])
        writer.writerow([transcript['text']])
    
    # Censored text
    censor_result = analysis_data.get('censor_result', {})
    if censor_result and censor_result.get('censored'):
        writer.writerow([])
        writer.writerow(['=== CENSORED TEXT ==='])
        writer.writerow([censor_result['censored']])
    
    writer.writerow([])
    writer.writerow(['--- End of Report ---'])
    
    return output.getvalue()


# ──────────────────────────────────────────────
# Text Report Generation
# ──────────────────────────────────────────────
def generate_text_report(analysis_data):
    """
    Generate a formatted text analysis report.
    
    Returns:
        str: Formatted report text
    """
    lines = []
    lines.append("=" * 60)
    lines.append("  🛡️  SAFE TALK — Analysis Report")
    lines.append("=" * 60)
    lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    
    # Source info
    if 'source_type' in analysis_data:
        lines.append(f"  Source Type : {analysis_data['source_type']}")
    if 'source_name' in analysis_data:
        lines.append(f"  Source File : {analysis_data['source_name']}")
    
    lines.append("")
    lines.append("─" * 60)
    lines.append("  SUMMARY")
    lines.append("─" * 60)
    
    stats = analysis_data.get('stats', {})
    lines.append(f"  Total Words        : {stats.get('total_words', 'N/A')}")
    lines.append(f"  Offensive Words    : {stats.get('offensive_count', 0)}")
    lines.append(f"  Clean Percentage   : {stats.get('clean_percentage', 100)}%")
    
    if 'duration_seconds' in stats:
        lines.append(f"  Audio Duration     : {stats['duration_seconds']:.1f}s")
    if 'beeps_inserted' in stats:
        lines.append(f"  Beeps Inserted     : {stats['beeps_inserted']}")
    
    # Classification
    classification = stats.get('classification', analysis_data.get('classification', {}))
    if classification:
        lines.append("")
        lines.append("─" * 60)
        lines.append("  ML CLASSIFICATION")
        lines.append("─" * 60)
        
        label = classification.get('label', 'N/A')
        confidence = classification.get('confidence', 0) * 100
        severity = classification.get('severity', 'N/A')
        
        icon = "✅" if label == "Clean" else ("🔶" if severity == "moderate" else "🔴")
        lines.append(f"  {icon} Label      : {label}")
        lines.append(f"     Confidence : {confidence:.1f}%")
        lines.append(f"     Severity   : {severity}")
    
    # Offensive words
    offensive_words = analysis_data.get('offensive_words', [])
    if offensive_words:
        lines.append("")
        lines.append("─" * 60)
        lines.append("  FLAGGED WORDS")
        lines.append("─" * 60)
        
        for i, word in enumerate(offensive_words, 1):
            w = word.get('word', word.get('clean_word', 'N/A'))
            sev = word.get('severity', 'N/A')
            lines.append(f"  {i:2d}. {w:<20s} [{sev}]")
    
    lines.append("")
    lines.append("=" * 60)
    lines.append("  End of Report")
    lines.append("=" * 60)
    
    return '\n'.join(lines)


# ──────────────────────────────────────────────
# Session Analytics Summary
# ──────────────────────────────────────────────
def generate_session_summary(session_history):
    """
    Generate a summary of all processing done in the current session.
    
    Args:
        session_history: list of analysis results from the session
    
    Returns:
        dict: Aggregated session statistics
    """
    if not session_history:
        return {
            'total_files': 0,
            'total_words': 0,
            'total_offensive': 0,
            'avg_clean_pct': 100.0,
            'files_by_type': {},
            'all_offensive_words': [],
            'severity_counts': {'mild': 0, 'moderate': 0, 'severe': 0}
        }
    
    total_words = 0
    total_offensive = 0
    clean_pcts = []
    files_by_type = {}
    all_offensive_words = []
    severity_counts = {'mild': 0, 'moderate': 0, 'severe': 0}
    
    for entry in session_history:
        stats = entry.get('stats', {})
        
        # Counts
        total_words += stats.get('total_words', 0)
        total_offensive += stats.get('offensive_count', 0)
        
        if 'clean_percentage' in stats:
            clean_pcts.append(stats['clean_percentage'])
        
        # File type tracking
        source_type = entry.get('source_type', 'text')
        files_by_type[source_type] = files_by_type.get(source_type, 0) + 1
        
        # Offensive words collection
        for word in entry.get('offensive_words', []):
            all_offensive_words.append(word.get('word', word.get('clean_word', '')))
            sev = word.get('severity', 'moderate')
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
    
    return {
        'total_files': len(session_history),
        'total_words': total_words,
        'total_offensive': total_offensive,
        'total_clean': total_words - total_offensive,
        'avg_clean_pct': round(sum(clean_pcts) / len(clean_pcts), 1) if clean_pcts else 100.0,
        'files_by_type': files_by_type,
        'all_offensive_words': all_offensive_words,
        'severity_counts': severity_counts
    }
