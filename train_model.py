
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent

# Load dataset
data_path = ROOT / "data" / "questions.csv"
df = pd.read_csv(data_path)

X = df["question"].astype(str)
y = df["difficulty"].astype(str)

# Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("MODEL ACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Train using the complete dataset
model.fit(X, y)

# Save trained model
model_path = ROOT / "difficulty_model.joblib"

joblib.dump(model, model_path)

print("\nMODEL TRAINED SUCCESSFULLY!")
print("MODEL SAVED SUCCESSFULLY!")
