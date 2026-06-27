import os
import urllib.request
import zipfile
import pandas as pd
import json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import joblib

# Import utility functions
try:
    from utils import clean_text
except ImportError:
    from src.utils import clean_text

DATA_DIR = "data"
ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip"
ZIP_PATH = os.path.join(DATA_DIR, "sentiment_labelled_sentences.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "sentiment labelled sentences")

def download_and_extract_data():
    """
    Downloads the Sentiment Labelled Sentences dataset from the UCI repository
    and extracts the zip file content.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(ZIP_PATH):
        print(f"Downloading dataset from {ZIP_URL}...")
        # Use urllib.request with a custom User-Agent to avoid getting blocked
        req = urllib.request.Request(
            ZIP_URL, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(ZIP_PATH, 'wb') as out_file:
            out_file.write(response.read())
        print("Download complete.")
        
    if not os.path.exists(EXTRACT_DIR):
        print("Extracting zip file...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        print("Extraction complete.")

def load_data():
    """
    Loads and combines the IMDb, Yelp, and Amazon review datasets.
    """
    files = {
        'imdb': os.path.join(EXTRACT_DIR, 'imdb_labelled.txt'),
        'amazon': os.path.join(EXTRACT_DIR, 'amazon_cells_labelled.txt'),
        'yelp': os.path.join(EXTRACT_DIR, 'yelp_labelled.txt')
    }
    
    dfs = []
    for source, path in files.items():
        if os.path.exists(path):
            # Using quoting=3 (QUOTE_NONE) to handle text with unclosed quotes properly
            df = pd.read_csv(path, sep='\t', header=None, names=['sentence', 'sentiment'], quoting=3)
            df['source'] = source
            dfs.append(df)
            print(f"Loaded {len(df)} reviews from {source}")
        else:
            raise FileNotFoundError(f"Expected data file not found: {path}")
            
    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df

def train_model(df):
    """
    Preprocesses reviews, builds a TF-IDF + Logistic Regression pipeline,
    trains and evaluates the model, and saves the pipeline and metrics.
    """
    print("Preprocessing review texts...")
    df['cleaned_sentence'] = df['sentence'].apply(clean_text)
    
    # Filter out empty or whitespace-only entries
    df = df[df['cleaned_sentence'].str.strip() != '']
    
    X = df['cleaned_sentence']
    y = df['sentiment']
    
    # Split into train/test (80/20 split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # Build Scikit-learn Pipeline
    # Logistic Regression with TF-IDF Vectorizer (1-grams & 2-grams)
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=5000,
            stop_words='english'
        )),
        ('clf', LogisticRegression(C=1.0, random_state=42, max_iter=1000))
    ])
    
    print("\nRunning 5-fold cross-validation...")
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\nFitting model on full training data...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate on test set
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\n=== Test Set Evaluation ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, output_dict=True)
    print(classification_report(y_test, y_pred))
    
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the pipeline
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "sentiment_pipeline.joblib")
    joblib.dump(pipeline, model_path)
    print(f"\nTrained model pipeline saved to: {model_path}")
    
    # Save comprehensive metrics for Streamlit reporting
    metrics = {
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'accuracy': float(accuracy),
        'roc_auc': float(roc_auc),
        'train_size': int(len(X_train)),
        'test_size': int(len(X_test)),
        'confusion_matrix': conf_matrix,
        'classification_report': report
    }
    
    metrics_path = os.path.join("models", "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to: {metrics_path}")

def main():
    print("=== NLP Sentiment Classifier Training Pipeline ===")
    download_and_extract_data()
    df = load_data()
    print(f"Loaded {len(df)} total reviews.")
    train_model(df)
    print("Training pipeline finished successfully!")

if __name__ == "__main__":
    main()
