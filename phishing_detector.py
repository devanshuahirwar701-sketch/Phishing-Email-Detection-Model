
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# URL feature extraction
def extract_url_features(emails):
    features = []

    for email in emails:
        urls = len(re.findall(r'https?://|www\.', email.lower()))
        suspicious_words = len(re.findall(
            r'urgent|verify|password|winner|prize|'
            r'bank|suspended|click here|login',
            email.lower()
        ))

        features.append([urls, suspicious_words])

    return features


class URLFeatureExtractor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return extract_url_features(X)


print("=" * 50)
print("       PHISHING EMAIL DETECTION MODEL")
print("=" * 50)


# Load dataset
data = pd.read_csv("dataset.csv")

data = data.dropna(subset=["email", "label"])

X = data["email"].astype(str)
y = data["label"].astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError("Dataset must contain both labels 0 and 1.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Combine text and URL features
features = FeatureUnion([
    ("text", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("url", URLFeatureExtractor())
])


# Create ML pipeline
model = Pipeline([
    ("features", features),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])


# Train model
print("\n[+] Training Machine Learning Model...")

model.fit(X_train, y_train)

print("[+] Model Training Completed!")


# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY:",
      round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Safe", "Phishing"],
    zero_division=0
))


# Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.title("Phishing Email Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.savefig("confusion_matrix.png")

print("[+] Confusion Matrix Saved!")


# Email prediction
print("\n" + "=" * 50)
print("          TEST YOUR EMAIL")
print("=" * 50)

while True:

    email = input(
        "\nEnter email text (or type exit): "
    ).strip()

    if email.lower() == "exit":
        print("Thank you for using the detector!")
        break

    if not email:
        print("Please enter some email text.")
        continue

    result = model.predict([email])[0]

    probabilities = model.predict_proba([email])[0]

    confidence = max(probabilities) * 100

    if result == 1:
        print("\nRESULT: PHISHING EMAIL")
    else:
        print("\nRESULT: SAFE EMAIL")

    print("Model confidence:",
          round(confidence, 2), "%")

    print("Note: This is a prediction, not a security guarantee.")
