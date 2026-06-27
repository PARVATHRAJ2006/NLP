import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import re
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config with high quality aesthetics
st.set_page_config(
    page_title="Sentiment AI Classifier",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern typography, gradients, glassmorphism card styling
st.markdown("""
<style>
    /* Main Layout Styling */
    .reportview-container {
        background: #f8fafc;
    }
    
    /* Header Gradient Banner */
    .header-banner {
        background: linear-gradient(135deg, #4f46e5 0%, #06b6d4 100%);
        padding: 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
    
    /* Card containers for clean layout */
    .custom-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        border: 1px solid #f1f5f9;
    }
    
    /* Sentiment Badges */
    .badge-pos {
        background-color: #dcfce7;
        color: #16a34a;
        padding: 6px 12px;
        border-radius: 9999px;
        font-weight: bold;
        display: inline-block;
        border: 1px solid #bbf7d0;
    }
    .badge-neg {
        background-color: #fee2e2;
        color: #dc2626;
        padding: 6px 12px;
        border-radius: 9999px;
        font-weight: bold;
        display: inline-block;
        border: 1px solid #fecaca;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to clean text locally in the app
def clean_text_local(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<[^>]*>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Caching model and metrics loading for speed
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "sentiment_pipeline.joblib")
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

@st.cache_data
def load_metrics():
    metrics_path = os.path.join("models", "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None

# Explain sentiment locally using coefficients
def explain_sentiment(pipeline, text):
    vectorizer = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['clf']
    
    coefficients = classifier.coef_[0]
    
    # Split text into words and punctuation
    words = re.findall(r'\b\w+\b', text)
    punctuation_and_spaces = re.split(r'\b\w+\b', text)
    
    word_weights = {}
    cleaned = clean_text_local(text)
    tfidf_vector = vectorizer.transform([cleaned]).toarray()[0]
    
    for word in set(w.lower() for w in words):
        if word in vectorizer.vocabulary_:
            idx = vectorizer.vocabulary_[word]
            tfidf_val = tfidf_vector[idx]
            coef = coefficients[idx]
            word_weights[word] = tfidf_val * coef
        else:
            word_weights[word] = 0.0
            
    html_segments = []
    for i, word in enumerate(words):
        if i < len(punctuation_and_spaces):
            html_segments.append(punctuation_and_spaces[i])
            
        word_lower = word.lower()
        weight = word_weights.get(word_lower, 0.0)
        
        if weight > 0.005:
            # Positive
            alpha = min(0.15 + (weight * 2.5), 0.8)
            html_segments.append(
                f'<span style="background-color: rgba(34, 197, 94, {alpha:.2f}); '
                f'border-radius: 4px; padding: 2px 4px; margin: 0 1px; '
                f'font-weight: 600; color: #166534; border-bottom: 2px solid #22c55e;" '
                f'title="Contribution: +{weight:.3f}">{word}</span>'
            )
        elif weight < -0.005:
            # Negative
            alpha = min(0.15 + (abs(weight) * 2.5), 0.8)
            html_segments.append(
                f'<span style="background-color: rgba(239, 68, 68, {alpha:.2f}); '
                f'border-radius: 4px; padding: 2px 4px; margin: 0 1px; '
                f'font-weight: 600; color: #991b1b; border-bottom: 2px solid #ef4444;" '
                f'title="Contribution: {weight:.3f}">{word}</span>'
            )
        else:
            html_segments.append(word)
            
    if len(punctuation_and_spaces) > len(words):
        html_segments.append(punctuation_and_spaces[-1])
        
    highlighted_text = "".join(html_segments)
    
    # Filter features that have non-zero contributions for this sentence
    sorted_weights = sorted(word_weights.items(), key=lambda x: abs(x[1]), reverse=True)
    top_indicators = [item for item in sorted_weights if abs(item[1]) > 0.005][:10]
    
    return highlighted_text, top_indicators

# Main application code
def main():
    # Load model and metrics
    pipeline = load_model()
    metrics = load_metrics()
    
    # Sidebar
    st.sidebar.markdown("## 🔮 Sentiment AI Dashboard")
    
    if pipeline is not None:
        st.sidebar.success("✅ Model Loaded Successfully")
        if metrics:
            st.sidebar.markdown(f"**Model Accuracy:** {metrics['accuracy']*100:.2f}%")
            st.sidebar.markdown(f"**ROC-AUC Score:** {metrics['roc_auc']:.3f}")
            st.sidebar.markdown(f"**Dataset Size:** {metrics['train_size'] + metrics['test_size']} reviews")
    else:
        st.sidebar.error("❌ Model Not Trained Yet")
        
    # Re-train option in sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model Controls")
    if st.sidebar.button("🔄 Retrain ML Model", use_container_width=True):
        with st.spinner("Downloading dataset & training model... This may take a minute."):
            import subprocess
            result = subprocess.run(["python", "src/train.py"], capture_output=True, text=True)
            if result.returncode == 0:
                st.sidebar.success("Training completed successfully!")
                # Clear st.cache to reload model
                st.cache_resource.clear()
                st.cache_data.clear()
                st.rerun()
            else:
                st.sidebar.error("Training failed!")
                st.sidebar.text(result.stderr)
                
    st.sidebar.markdown("---")
    st.sidebar.info(
        "Built using Scikit-Learn (TF-IDF + Logistic Regression) on reviews from IMDb, Yelp, and Amazon."
    )
    
    # Header Banner
    st.markdown("""
        <div class="header-banner">
            <h1 style="margin: 0; font-size: 2.5rem; font-weight: 800;">🔮 NLP Sentiment AI Classifier</h1>
            <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
                Classify movie, product, or service reviews as positive or negative with explainable word importance highlights.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    if pipeline is None:
        # Prompt user to train the model first if not available
        st.warning("⚠️ Model pipeline not found. Please click the button below to download the UCI Sentiment Labelled Sentences dataset and train the model.")
        if st.button("🚀 Train Model Pipeline Now", type="primary", use_container_width=True):
            with st.spinner("Downloading dataset & training model..."):
                import subprocess
                result = subprocess.run(["python", "src/train.py"], capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("Trained successfully!")
                    st.cache_resource.clear()
                    st.cache_data.clear()
                    st.rerun()
                else:
                    st.error("Training pipeline failed.")
                    st.code(result.stderr)
        return

    # Tabs
    tab_sandbox, tab_bulk, tab_metrics = st.tabs([
        "🔍 Interactive Sandbox", 
        "📁 Bulk CSV Processing", 
        "📈 Model Insights & Analytics"
    ])
    
    # TAB 1: SANDBOX
    with tab_sandbox:
        st.subheader("Analyze Custom Review")
        
        # Presets columns
        st.markdown("##### Try sample reviews:")
        col_p1, col_p2, col_n1, col_n2 = st.columns(4)
        
        preset_text = ""
        if col_p1.button("🎬 IMDb Positive", use_container_width=True):
            preset_text = "The cinematography was absolutely breathtaking and the acting was top-notch. Truly a masterpiece of modern cinema!"
        if col_p2.button("📦 Amazon Positive", use_container_width=True):
            preset_text = "Super fast shipping! The battery life is incredible and it fits perfectly in my pocket. Highly recommend."
        if col_n1.button("🎬 IMDb Negative", use_container_width=True):
            preset_text = "An absolute disaster. The plot makes no sense, the dialogue is painful to listen to, and I wanted to walk out after 20 minutes."
        if col_n2.button("📦 Amazon Negative", use_container_width=True):
            preset_text = "Total waste of money. The build quality feels cheap and it stopped working after just three days of normal use."
            
        # Text input
        user_input = st.text_area(
            "Enter a movie or product review to classify:",
            value=preset_text if preset_text else "Write your own review here...",
            height=150
        )
        
        if user_input and user_input != "Write your own review here...":
            # Preprocess and predict
            cleaned = clean_text_local(user_input)
            
            if cleaned == "":
                st.warning("Please enter some text containing letters.")
            else:
                prob = pipeline.predict_proba([cleaned])[0]
                prediction = pipeline.predict([cleaned])[0]
                
                pos_prob = prob[1]
                neg_prob = prob[0]
                
                # Show results in card layout
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                
                col_res1, col_res2 = st.columns([1, 2])
                
                with col_res1:
                    st.markdown("### Prediction")
                    if prediction == 1:
                        st.markdown('<span class="badge-pos">POSITIVE SENTIMENT</span>', unsafe_allow_html=True)
                        st.markdown(f"#### Confidence: **{pos_prob*100:.1f}%**")
                    else:
                        st.markdown('<span class="badge-neg">NEGATIVE SENTIMENT</span>', unsafe_allow_html=True)
                        st.markdown(f"#### Confidence: **{neg_prob*100:.1f}%**")
                        
                with col_res2:
                    st.markdown("### Confidence Meter")
                    # Progress bar where 0.0 is pure negative and 1.0 is pure positive
                    st.progress(pos_prob)
                    st.markdown(
                        f"<div style='display: flex; justify-content: space-between;'>"
                        f"<span>Negative ({neg_prob*100:.1f}%)</span>"
                        f"<span>Positive ({pos_prob*100:.1f}%)</span>"
                        f"</div>", 
                        unsafe_allow_html=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Explainability Highlights
                st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                st.subheader("💡 Explainable Sentiment Highlights")
                st.markdown(
                    "This section highlights the specific words that contributed to the model's prediction. "
                    "Hover over highlighted words to see their contribution strength. "
                    "**Green** indicates positive sentiment drivers, **Red** indicates negative drivers."
                )
                
                highlighted_text, top_indicators = explain_sentiment(pipeline, user_input)
                
                # Render the HTML
                st.markdown(
                    f'<div style="font-size: 1.25rem; line-height: 1.8; background-color: #f8fafc; '
                    f'padding: 1.5rem; border-radius: 8px; border: 1px solid #e2e8f0; margin: 1.5rem 0;">'
                    f'{highlighted_text}</div>', 
                    unsafe_allow_html=True
                )
                
                # Local word contributions plot
                if top_indicators:
                    st.markdown("#### Top Word Contributions")
                    words, weights = zip(*top_indicators)
                    
                    # Create a horizontal bar chart
                    fig, ax = plt.subplots(figsize=(8, len(words) * 0.4 + 1))
                    colors = ['#22c55e' if w > 0 else '#ef4444' for w in weights]
                    
                    # Plot
                    bars = ax.barh(words, weights, color=colors, height=0.6)
                    ax.axvline(0, color='#64748b', linewidth=1, linestyle='--')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_visible(False)
                    ax.spines['bottom'].set_visible(False)
                    ax.xaxis.grid(True, linestyle=':', alpha=0.6)
                    ax.set_xlabel("Contribution Weight (TF-IDF × Coefficient)")
                    
                    # Invert y-axis to read top-to-bottom
                    ax.invert_yaxis()
                    
                    st.pyplot(fig)
                st.markdown('</div>', unsafe_allow_html=True)
                
    # TAB 2: BULK CSV PROCESSING
    with tab_bulk:
        st.subheader("Bulk Review Processor")
        st.write("Upload a CSV file containing reviews to predict sentiments in bulk. Download the classified outputs.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        
        if uploaded_file is not None:
            df_uploaded = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            # Select column dropdown
            col_opts = df_uploaded.columns.tolist()
            selected_col = st.selectbox("Select the column containing the text reviews:", col_opts)
            
            if st.button("🚀 Process & Classify Reviews", type="primary"):
                with st.spinner("Processing reviews..."):
                    # Preprocess and predict
                    # We copy the dataframe to prevent setting-with-copy warnings
                    df_res = df_uploaded.copy()
                    
                    # Clean text
                    cleaned_texts = df_res[selected_col].astype(str).apply(clean_text_local)
                    
                    # Predict
                    preds = pipeline.predict(cleaned_texts)
                    probs = pipeline.predict_proba(cleaned_texts)
                    
                    df_res['Predicted_Sentiment'] = np.where(preds == 1, 'Positive', 'Negative')
                    df_res['Confidence_Score'] = np.where(preds == 1, probs[:, 1], probs[:, 0])
                    
                    # Display results summaries
                    pos_count = (df_res['Predicted_Sentiment'] == 'Positive').sum()
                    neg_count = (df_res['Predicted_Sentiment'] == 'Negative').sum()
                    total = len(df_res)
                    pos_pct = (pos_count / total) * 100
                    
                    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
                    st.markdown("### Bulk Prediction Summary")
                    col_b1, col_b2, col_b3 = st.columns(3)
                    col_b1.metric("Total Reviews Processed", total)
                    col_b1.metric("Positive Reviews", f"{pos_count} ({pos_pct:.1f}%)")
                    col_b1.metric("Negative Reviews", f"{neg_count} ({100 - pos_pct:.1f}%)")
                    
                    # Pie chart
                    with col_b2:
                        fig_pie, ax_pie = plt.subplots(figsize=(4, 4))
                        ax_pie.pie(
                            [pos_count, neg_count], 
                            labels=['Positive', 'Negative'], 
                            colors=['#22c55e', '#ef4444'],
                            autopct='%1.1f%%',
                            startangle=90,
                            wedgeprops=dict(width=0.4, edgecolor='w')
                        )
                        st.pyplot(fig_pie)
                        
                    with col_b3:
                        # Top positive/negative sample
                        st.markdown("##### Quick Sample Positive")
                        sample_pos = df_res[df_res['Predicted_Sentiment'] == 'Positive'].head(1)
                        if not sample_pos.empty:
                            st.write(f'"{sample_pos[selected_col].values[0][:150]}..."')
                        
                        st.markdown("##### Quick Sample Negative")
                        sample_neg = df_res[df_res['Predicted_Sentiment'] == 'Negative'].head(1)
                        if not sample_neg.empty:
                            st.write(f'"{sample_neg[selected_col].values[0][:150]}..."')
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Table view
                    st.markdown("### Detailed Predictions Table")
                    st.dataframe(df_res[[selected_col, 'Predicted_Sentiment', 'Confidence_Score']].head(100))
                    
                    # Download button
                    csv_data = df_res.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Classified CSV Output",
                        data=csv_data,
                        file_name="classified_reviews.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                    
    # TAB 3: MODEL INSIGHTS
    with tab_metrics:
        st.subheader("Model Performance & Global Feature Importance")
        
        if metrics:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Test Accuracy", f"{metrics['accuracy']*100:.2f}%")
            col_m2.metric("Cross-Validation Accuracy", f"{metrics['cv_mean']*100:.2f}%")
            col_m3.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
            col_m4.metric("Total Sample Reviews", metrics['train_size'] + metrics['test_size'])
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Confusion Matrix and ROC plots
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            col_plot1, col_plot2 = st.columns(2)
            
            with col_plot1:
                st.subheader("Confusion Matrix")
                conf = np.array(metrics['confusion_matrix'])
                fig_conf, ax_conf = plt.subplots(figsize=(5, 4))
                sns.heatmap(
                    conf, 
                    annot=True, 
                    fmt="d", 
                    cmap="Blues", 
                    xticklabels=["Negative", "Positive"], 
                    yticklabels=["Negative", "Positive"],
                    cbar=False,
                    ax=ax_conf
                )
                ax_conf.set_xlabel("Predicted Label")
                ax_conf.set_ylabel("True Label")
                st.pyplot(fig_conf)
                st.write(
                    "The Confusion Matrix shows how well the model predicts each class. "
                    "The diagonals show correct predictions, and off-diagonals show errors."
                )
                
            with col_plot2:
                st.subheader("Global Feature Importance")
                st.write(
                    "These are the top words in the vocabulary that have the strongest influence "
                    "on the classification decisions. Higher magnitudes mean stronger indicators."
                )
                
                # Fetch top coefficients
                vectorizer = pipeline.named_steps['tfidf']
                classifier = pipeline.named_steps['clf']
                
                feature_names = vectorizer.get_feature_names_out()
                coefs = classifier.coef_[0]
                
                features_coefs = list(zip(feature_names, coefs))
                sorted_features = sorted(features_coefs, key=lambda x: x[1])
                
                # Get top 10 positive and top 10 negative
                top_neg = sorted_features[:10]
                top_pos = sorted_features[-10:][::-1]
                
                # Combine for display
                words_all = [item[0] for item in top_pos] + [item[0] for item in top_neg]
                coefs_all = [item[1] for item in top_pos] + [item[1] for item in top_neg]
                colors_all = ['#22c55e'] * 10 + ['#ef4444'] * 10
                
                fig_feats, ax_feats = plt.subplots(figsize=(6, 5))
                ax_feats.barh(words_all, coefs_all, color=colors_all)
                ax_feats.invert_yaxis()
                ax_feats.axvline(0, color='#64748b', linewidth=1, linestyle='--')
                ax_feats.spines['top'].set_visible(False)
                ax_feats.spines['right'].set_visible(False)
                ax_feats.spines['left'].set_visible(False)
                ax_feats.spines['bottom'].set_visible(False)
                ax_feats.set_xlabel("Model Coefficient (Log-Odds Ratio)")
                st.pyplot(fig_feats)
                
            st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()
