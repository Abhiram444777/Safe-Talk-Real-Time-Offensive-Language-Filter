"""
Safe Talk — Offensive Word Dictionary
Curated list of offensive/profane words organized by severity level.
Used in combination with better_profanity and ML model for robust detection.
"""

# ──────────────────────────────────────────────
# Severity Levels
# ──────────────────────────────────────────────
MILD = "mild"
MODERATE = "moderate"
SEVERE = "severe"

# ──────────────────────────────────────────────
# Severity Colors (for UI display)
# ──────────────────────────────────────────────
SEVERITY_COLORS = {
    MILD: "#FBBF24",       # Amber/Yellow
    MODERATE: "#F97316",   # Orange
    SEVERE: "#EF4444",     # Red
}

SEVERITY_LABELS = {
    MILD: "⚠️ Mild",
    MODERATE: "🔶 Moderate",
    SEVERE: "🔴 Severe",
}

# ──────────────────────────────────────────────
# Offensive Words Database with Severity
# Categories: profanity, slurs, insults, vulgar
# ──────────────────────────────────────────────
OFFENSIVE_WORDS_DB = {
    # ── Severe (Hate speech, slurs, extreme profanity) ──
    "fuck": SEVERE,
    "fucking": SEVERE,
    "fucker": SEVERE,
    "motherfucker": SEVERE,
    "shit": SEVERE,
    "bullshit": SEVERE,
    "shitty": SEVERE,
    "asshole": SEVERE,
    "bitch": SEVERE,
    "nigger": SEVERE,
    "nigga": SEVERE,
    "faggot": SEVERE,
    "fag": SEVERE,
    "cunt": SEVERE,
    "dick": SEVERE,
    "cock": SEVERE,
    "pussy": SEVERE,
    "retard": SEVERE,
    "retarded": SEVERE,
    "whore": SEVERE,
    "slut": SEVERE,
    "bastard": SEVERE,
    "piss": MODERATE,
    "wanker": SEVERE,
    "twat": SEVERE,

    # ── Moderate (Strong insults, offensive terms) ──
    "ass": MODERATE,
    "damn": MODERATE,
    "damned": MODERATE,
    "crap": MODERATE,
    "crappy": MODERATE,
    "hell": MODERATE,
    "idiot": MODERATE,
    "stupid": MODERATE,
    "dumb": MODERATE,
    "moron": MODERATE,
    "loser": MODERATE,
    "jerk": MODERATE,
    "suck": MODERATE,
    "sucks": MODERATE,
    "screw": MODERATE,
    "screwed": MODERATE,
    "douche": MODERATE,
    "douchebag": MODERATE,
    "trashy": MODERATE,
    "pervert": MODERATE,
    "freak": MODERATE,
    "psycho": MODERATE,

    # ── Mild (Mildly inappropriate, rude) ──
    "butt": MILD,
    "shut up": MILD,
    "lame": MILD,
    "ugly": MILD,
    "weird": MILD,
    "fool": MILD,
    "foolish": MILD,
    "dork": MILD,
    "nerd": MILD,
    "noob": MILD,
    "pathetic": MILD,
    "useless": MILD,
    "disgusting": MILD,
    "gross": MILD,
}


def get_severity(word: str) -> str:
    """Get the severity level of a word. Returns None if not found."""
    word_lower = word.lower().strip()
    return OFFENSIVE_WORDS_DB.get(word_lower, None)


def is_offensive(word: str) -> bool:
    """Check if a word is in our offensive dictionary."""
    return word.lower().strip() in OFFENSIVE_WORDS_DB


def get_all_offensive_words() -> list:
    """Get all offensive words in the dictionary."""
    return list(OFFENSIVE_WORDS_DB.keys())


def get_words_by_severity(severity: str) -> list:
    """Get all words of a specific severity level."""
    return [word for word, sev in OFFENSIVE_WORDS_DB.items() if sev == severity]


def get_severity_score(words: list) -> float:
    """
    Calculate an overall severity score (0-100) based on detected offensive words.
    """
    if not words:
        return 0.0

    severity_weights = {MILD: 20, MODERATE: 50, SEVERE: 100}
    total_score = 0

    for word in words:
        severity = get_severity(word)
        if severity:
            total_score += severity_weights.get(severity, 0)

    # Normalize to 0-100 range
    max_possible = len(words) * 100
    return min((total_score / max_possible) * 100, 100.0) if max_possible > 0 else 0.0
