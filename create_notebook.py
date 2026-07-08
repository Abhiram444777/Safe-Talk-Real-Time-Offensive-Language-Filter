import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell("# Safe Talk - ML Model Training\nThis notebook demonstrates how the text classification model was trained using the Davidson et al. dataset."),

    nbf.v4.new_markdown_cell("## 1. Setup & Imports"),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.feature_extraction.text import TfidfVectorizer\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix\nimport pickle\nimport re"),

    nbf.v4.new_markdown_cell("## 2. Load Dataset\nDownloading and loading the labeled data."),
    nbf.v4.new_code_cell("url = 'https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv'\ndf = pd.read_csv(url)\n\n# Map classes: 0=Hate Speech, 1=Offensive Language, 2=Clean\ndf.head()"),

    nbf.v4.new_markdown_cell("## 3. Preprocessing\nClean the text data by removing URLs, mentions, and special characters."),
    nbf.v4.new_code_cell("def preprocess_text(text):\n    text = text.lower()\n    text = re.sub(r'http\\S+', '', text)\n    text = re.sub(r'@\\w+', '', text)\n    text = re.sub(r'#\\w+', '', text)\n    text = re.sub(r'[^a-zA-Z\\s]', '', text)\n    text = re.sub(r'\\s+', ' ', text).strip()\n    return text\n\ndf['clean_tweet'] = df['tweet'].apply(preprocess_text)\ndf[['tweet', 'clean_tweet']].head()"),

    nbf.v4.new_markdown_cell("## 4. Train/Test Split"),
    nbf.v4.new_code_cell("X = df['clean_tweet']\ny = df['class']\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\nprint(f'Training set: {len(X_train)} samples')\nprint(f'Testing set: {len(X_test)} samples')"),

    nbf.v4.new_markdown_cell("## 5. Model Pipeline\nWe use TF-IDF vectorization and Logistic Regression."),
    nbf.v4.new_code_cell("pipeline = Pipeline([\n    ('tfidf', TfidfVectorizer(max_features=15000, ngram_range=(1, 3))),\n    ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, multi_class='multinomial'))\n])\n\npipeline.fit(X_train, y_train)\nprint('Model training complete!')"),

    nbf.v4.new_markdown_cell("## 6. Evaluation"),
    nbf.v4.new_code_cell("y_pred = pipeline.predict(X_test)\nacc = accuracy_score(y_test, y_pred)\nprint(f'Accuracy: {acc:.4f}')\nprint('\\nClassification Report:')\nprint(classification_report(y_test, y_pred))"),

    nbf.v4.new_markdown_cell("## 7. Confusion Matrix\nA cleaner confusion matrix with raw counts and row-wise percentages."),
    nbf.v4.new_code_cell("labels = ['Hate Speech', 'Offensive Language', 'Clean']\ncm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])\ncm_percent = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100\n\nannot = np.empty_like(cm).astype(str)\nfor i in range(cm.shape[0]):\n    for j in range(cm.shape[1]):\n        annot[i, j] = f'{cm[i, j]}\\n{cm_percent[i, j]:.1f}%'\n\nplt.figure(figsize=(9, 7))\nsns.heatmap(\n    cm_percent,\n    annot=annot,\n    fmt='',\n    cmap='YlGnBu',\n    vmin=0, vmax=100,\n    linewidths=1,\n    linecolor='white',\n    square=True,\n    cbar_kws={'label': 'Row-wise %'},\n    xticklabels=labels,\n    yticklabels=labels\n)\nplt.title('Confusion Matrix (Counts + Row-wise %)')\nplt.xlabel('Predicted Label')\nplt.ylabel('True Label')\nplt.tight_layout()\nplt.show()"),

    nbf.v4.new_markdown_cell("## 8. Quick Test"),
    nbf.v4.new_code_cell("test_phrases = [\n    \"Have a wonderful day!\",\n    \"You are an idiot.\",\n    \"I hate those people.\"\n]\n\nfor phrase in test_phrases:\n    pred = pipeline.predict([preprocess_text(phrase)])[0]\n    label = 'Clean' if pred == 2 else ('Offensive' if pred == 1 else 'Hate Speech')\n    print(f'\"{phrase}\" -> {label}')")
]

nb['cells'] = cells

with open('model_training.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Notebook created successfully!")
