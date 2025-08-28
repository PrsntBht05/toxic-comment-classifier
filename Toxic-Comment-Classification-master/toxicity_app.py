import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load your trained model and vectorizer (export these from your notebook first)
model = joblib.load("toxicity_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Toxic Comment Classifier", layout="wide")
st.title("💬 Toxic Comment Detection App")

# Sidebar Navigation
menu = ["Single Prediction", "Bulk Prediction", "Model Insights"]
choice = st.sidebar.radio("Navigation", menu)

# --- Single Prediction ---
if choice == "Single Prediction":
    st.subheader("🔎 Test a Single Comment")
    user_input = st.text_area("Enter a comment:")
    if st.button("Predict"):
        if user_input.strip() != "":
            X = vectorizer.transform([user_input])
            pred = model.predict(X)[0]
            prob = model.predict_proba(X)[0]
            st.write(f"**Prediction:** {'Toxic' if pred==1 else 'Non-toxic'}")
            st.progress(int(prob[pred]*100))
        else:
            st.warning("Please enter a comment before predicting.")

# --- Bulk Prediction ---
elif choice == "Bulk Prediction":
    st.subheader("📂 Upload CSV for Bulk Predictions")
    uploaded_file = st.file_uploader("Upload a CSV with a 'comment' column", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if 'comment' not in df.columns:
            st.error("CSV must contain a 'comment' column")
        else:
            X = vectorizer.transform(df['comment'].astype(str))
            df['prediction'] = model.predict(X)
            df['prediction'] = df['prediction'].map({0: "Non-toxic", 1: "Toxic"})
            st.dataframe(df.head(20))

            # Download option
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")

# --- Model Insights ---
elif choice == "Model Insights":
    st.subheader("📊 Model Performance & Insights")

    # Load metrics (export them from notebook beforehand)
    try:
        metrics = joblib.load("metrics.pkl")
        st.write("### Performance Metrics")
        st.json(metrics)
    except:
        st.info("No metrics.pkl found. Save metrics from training notebook.")

    # Example class distribution plot
    try:
        data_sample = pd.read_csv("sample_test_cases.csv")
        sns.countplot(x='label', data=data_sample)
        plt.title("Label Distribution in Test Set")
        st.pyplot(plt)
    except:
        st.info("Upload sample_test_cases.csv to visualize class distribution.")
