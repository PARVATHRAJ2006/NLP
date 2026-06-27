# NLP Sentiment Classifier

A complete machine learning solution for binary sentiment classification of movie or product reviews, built using **Scikit-learn** and a interactive, premium-quality **Streamlit** dashboard.

The model is trained on the classic **UCI Sentiment Labelled Sentences** dataset, combining 3,000 sentences from **IMDb**, **Amazon**, and **Yelp** reviews.

---

## ✨ Features

- **Robust ML Pipeline**: Cleans, preprocesses, and tokenizes text, performs TF-IDF vectorization (unigrams + bigrams), and fits a regularized Logistic Regression classifier.
- **Interactive Sandbox**: Write custom reviews, see real-time classification (positive/negative sentiment) along with a confidence progress indicator.
- **Local Feature Importance (Explainability)**: Highlight words in the input text in real-time, coloring positive sentiment drivers in green and negative drivers in red based on classifier coefficients.
- **Bulk CSV Processor**: Upload a CSV file of reviews, select the text column, run batch inference, view distribution metrics (with interactive charts), and download the processed CSV with predictions.
- **Model Insights & Analytics**: Live visualization of the model's overall performance including Test Accuracy, 5-Fold Cross-Validation, Confusion Matrix, and Global Word Coefficients.

---

## 📁 Project Structure

```
nlp/
├── data/                               # Downloaded raw and extracted datasets
│   ├── sentiment labelled sentences/   # Extracted reviews from IMDb, Amazon, Yelp
│   └── sentiment_labelled_sentences.zip
├── models/                             # Saved training artifacts
│   ├── sentiment_pipeline.joblib       # Serialized Scikit-learn Pipeline
│   └── metrics.json                    # Saved training evaluation metrics
├── src/                                # Source module code
│   ├── __init__.py                     # Module initialization
│   ├── utils.py                        # Text cleaning & standardization utilities
│   └── train.py                        # Dataset download & model training pipeline
├── app.py                              # Streamlit interactive dashboard
└── requirements.txt                    # Project dependencies
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation

Ensure you have Python 3.8+ installed. Install dependencies using `pip`:

```bash
pip install -r requirements.txt
```

### 2. Train the Model

To run the training pipeline, run:

```bash
python src/train.py
```

This will automatically:
1. Download the Sentiment Labelled Sentences zip from UCI repository.
2. Extract the dataset text files.
3. Load, combine, and clean the reviews.
4. Perform 5-fold cross-validation.
5. Train the final model and print evaluation metrics on a holdout test set (e.g. Accuracy ~80%).
6. Save the trained pipeline (`models/sentiment_pipeline.joblib`) and metrics metadata (`models/metrics.json`).

### 3. Launch the Streamlit Web Application

To run the interactive web interface:

```bash
streamlit run app.py
```

This will launch a local server and open the web dashboard in your browser. (If the model is not trained yet, the application allows you to train the pipeline directly from the UI with a single click!)

---

## 📊 Model Evaluation Details

- **Feature Engineering**: TF-IDF Vectorizer with unigrams & bigrams, max 5,000 features, and English stopword filtering.
- **Classification Model**: Logistic Regression (`C=1.0`, `max_iter=1000`).
- **Validation**:
  - 5-Fold Cross Validation Accuracy: ~80.7%
  - Test Set Accuracy: ~78.2% (can vary slightly based on splits)
  - ROC-AUC Score: ~0.87
