import joblib

# Save model
joblib.dump(model, "toxicity_model.pkl")

# Save vectorizer (CountVectorizer or TfidfVectorizer)
joblib.dump(vectorizer, "vectorizer.pkl")

# (Optional) Save metrics
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred)
}
joblib.dump(metrics, "metrics.pkl")
