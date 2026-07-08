"""
Safe Talk -- ML Model Training Pipeline
Trains a TF-IDF + Logistic Regression classifier for offensive language detection.
Uses the Davidson et al. "Hate Speech and Offensive Language" dataset.
"""

import os
import sys
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_DIR, DATASET_URL, CLASS_LABELS


# ──────────────────────────────────────────────
# Text Preprocessing
# ──────────────────────────────────────────────
def preprocess_text(text):
    """Clean and preprocess text for model training."""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove user mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags symbol (keep the word)
    text = re.sub(r'#', '', text)
    
    # Remove RT (retweet indicator)
    text = re.sub(r'\brt\b', '', text)
    
    # Remove special characters and numbers (keep letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


# ──────────────────────────────────────────────
# Load Dataset
# ──────────────────────────────────────────────
def load_dataset():
    """Download and load the Davidson hate speech dataset."""
    print("[LOAD] Loading dataset...")
    
    # Try to load from local file first
    local_path = os.path.join(MODEL_DIR, "labeled_data.csv")
    
    if os.path.exists(local_path):
        print(f"   Found local dataset: {local_path}")
        df = pd.read_csv(local_path)
    else:
        print(f"   Downloading from: {DATASET_URL}")
        try:
            df = pd.read_csv(DATASET_URL)
            # Save locally for future use
            df.to_csv(local_path, index=False)
            print(f"   Saved locally to: {local_path}")
        except Exception as e:
            print(f"   [ERROR] Error downloading dataset: {e}")
            print("   Creating a sample dataset for demonstration...")
            df = create_sample_dataset()
    
    print(f"   Dataset shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    
    return df


def create_sample_dataset():
    """Create a small sample dataset if download fails."""
    data = {
        'class': [2, 2, 2, 1, 1, 1, 0, 0, 2, 2, 1, 1, 2, 2, 0, 1, 2, 2, 1, 2],
        'tweet': [
            "Have a wonderful day everyone! Spreading love and positivity.",
            "Just finished reading a great book about machine learning.",
            "The weather is beautiful today, perfect for a walk in the park.",
            "This is so stupid, what a dumb idea from these idiots.",
            "That movie was absolute crap, waste of my time.",
            "You are such a loser, nobody likes you at all.",
            "I hate those people, they should all go away forever.",
            "These people are the worst kind of trash in society.",
            "Looking forward to the weekend! Family time is the best.",
            "Congratulations on your graduation, so proud of you!",
            "Shut your damn mouth you stupid fool.",
            "This is the crappiest product I have ever used in my life.",
            "Thank you for your kindness, it means the world to me.",
            "Science and technology are advancing at an incredible pace.",
            "Those people are disgusting and should not be allowed here.",
            "What the hell is wrong with these morons running things.",
            "Happy birthday to my best friend, wishing you all the joy!",
            "The new restaurant downtown serves amazing Italian food.",
            "You are so freaking pathetic and useless at everything.",
            "Education is the key to a better future for everyone.",
        ]
    }
    return pd.DataFrame(data)


# ──────────────────────────────────────────────
# Train Model
# ──────────────────────────────────────────────
def train_model(df):
    """Train TF-IDF + Logistic Regression pipeline."""
    print("\n[STEP] Preprocessing text...")
    df['clean_tweet'] = df['tweet'].apply(preprocess_text)
    
    # Remove empty texts
    df = df[df['clean_tweet'].str.len() > 0].copy()
    
    X = df['clean_tweet']
    y = df['class']
    
    print(f"   Total samples: {len(X)}")
    print(f"   Class distribution:")
    for cls, label in CLASS_LABELS.items():
        count = (y == cls).sum()
        pct = count / len(y) * 100
        print(f"     {label}: {count} ({pct:.1f}%)")
    
    # Split data
    print("\n[STEP] Splitting data (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    
    # Create pipeline
    print("\n[BUILD] Building TF-IDF + Logistic Regression pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=15000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents='unicode'
        )),
        ('classifier', LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight='balanced',
            solver='lbfgs',
            multi_class='multinomial',
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    # Train
    print("[TRAIN] Training model...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    print("\n[EVAL] Evaluating model...")
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n   [OK] Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\n   Classification Report:")
    
    target_names = [CLASS_LABELS[i] for i in sorted(CLASS_LABELS.keys())]
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)
    
    return pipeline, X_test, y_test, y_pred, df


# ──────────────────────────────────────────────
# Generate Visualizations
# ──────────────────────────────────────────────
def generate_visualizations(df, y_test, y_pred):
    """Generate and save training visualizations."""
    print("\n[VIZ] Generating visualizations...")
    
    # Set style
    sns.set_style("darkgrid")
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
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Class Distribution
    target_names = [CLASS_LABELS[i] for i in sorted(CLASS_LABELS.keys())]
    class_counts = df['class'].value_counts().sort_index()
    colors = ['#EF4444', '#F97316', '#10B981']
    
    bars = axes[0].bar(target_names, class_counts.values, color=colors, 
                       edgecolor='white', linewidth=0.5, alpha=0.85)
    axes[0].set_title('Dataset Class Distribution', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_ylabel('Count', fontsize=11)
    
    for bar, count in zip(bars, class_counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                     f'{count:,}', ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu', ax=axes[1],
                xticklabels=target_names, yticklabels=target_names,
                linewidths=0.5, linecolor='#2A2A4E',
                cbar_kws={'shrink': 0.8})
    axes[1].set_title('Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_ylabel('Actual', fontsize=11)
    axes[1].set_xlabel('Predicted', fontsize=11)
    
    # 3. Text Length Distribution
    df['text_length'] = df['clean_tweet'].str.len()
    for cls in sorted(CLASS_LABELS.keys()):
        subset = df[df['class'] == cls]['text_length']
        axes[2].hist(subset, bins=30, alpha=0.6, label=CLASS_LABELS[cls],
                     color=colors[cls], edgecolor='white', linewidth=0.3)
    
    axes[2].set_title('Text Length Distribution by Class', fontsize=14, fontweight='bold', pad=15)
    axes[2].set_xlabel('Character Count', fontsize=11)
    axes[2].set_ylabel('Frequency', fontsize=11)
    axes[2].legend(fontsize=10, facecolor='#111128', edgecolor='#2A2A4E')
    
    plt.tight_layout(pad=2.0)
    
    # Save
    viz_path = os.path.join(MODEL_DIR, "training_results.png")
    plt.savefig(viz_path, dpi=150, bbox_inches='tight', 
                facecolor='#0A0A1A', edgecolor='none')
    plt.close()
    print(f"   Saved: {viz_path}")
    
    return viz_path


# ──────────────────────────────────────────────
# Save Model
# ──────────────────────────────────────────────
def save_model(pipeline):
    """Save the trained pipeline to disk."""
    model_path = os.path.join(MODEL_DIR, "offensive_classifier.pkl")
    
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    print(f"\n[SAVE] Model saved to: {model_path}")
    print(f"   File size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    
    return model_path


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    """Run the complete training pipeline."""
    print("=" * 60)
    print("  Safe Talk -- Model Training Pipeline")
    print("=" * 60)
    
    # Load data
    df = load_dataset()
    
    # Train model
    pipeline, X_test, y_test, y_pred, df = train_model(df)
    
    # Generate visualizations
    generate_visualizations(df, y_test, y_pred)
    
    # Save model
    save_model(pipeline)
    
    # Quick test
    print("\n[TEST] Quick Test Predictions:")
    test_texts = [
        "Have a wonderful day! You are amazing.",
        "This is such a stupid and dumb idea.",
        "I hate those people, they are terrible.",
        "Let's work together and build something great.",
        "You are such an idiot, go away loser.",
    ]
    
    for text in test_texts:
        clean = preprocess_text(text)
        pred = pipeline.predict([clean])[0]
        proba = pipeline.predict_proba([clean])[0]
        confidence = max(proba) * 100
        label = CLASS_LABELS[pred]
        
        icon = "[CLEAN]" if pred == 2 else ("[WARN]" if pred == 1 else "[HATE]")
        print(f"   {icon} [{label:18s}] ({confidence:5.1f}%) → \"{text}\"")
    
    print("\n" + "=" * 60)
    print("  [DONE] Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
