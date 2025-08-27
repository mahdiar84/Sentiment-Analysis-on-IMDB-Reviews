import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ===============================
# Download NLTK resources (only once)
# ===============================
try:
    stopwords.words("english")
except LookupError:
    nltk.download("stopwords")
    nltk.download("punkt")
    nltk.download("wordnet")

# ===============================
# Load dataset
# ===============================
df = pd.read_csv(r"C:\Users\saraye tel\OneDrive\Desktop\ARCH_Roadmap\Datasets\IMDB Dataset.csv")

# ===============================
# Text Preprocessing Function
# ===============================
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)                 # keep only letters
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(tokens)

# Apply preprocessing
df["cleaned_reviews"] = df["review"].apply(preprocess_text)

# ===============================
# Feature Extraction with TF-IDF
# ===============================
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["cleaned_reviews"])

# Encode target variable (0 = Negative, 1 = Positive)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["sentiment"])

# ===============================
# Train/Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Define Models
# ===============================
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,      # more trees for stability
        max_depth=10,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42
    ),
    "MLP Classifier": MLPClassifier(
        hidden_layer_sizes=(100,),
        max_iter=1000,
        random_state=42
    )
}

accuracy_scores = {}

# ===============================
# Train & Evaluate Models
# ===============================
for name, model in models.items():
    print("=" * 50)
    print(f"Model: {name}")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, pred)
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, pred, target_names=["Negative", "Positive"]))

    accuracy_scores[name] = acc

    # Confusion Matrix
    cm = confusion_matrix(y_test, pred)
    print("Confusion Matrix:")
    print(cm)

    # Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, fmt="d", annot=True, cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"])
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

# ===============================
# Accuracy Comparison Bar Plot
# ===============================
plt.figure(figsize=(8, 5))
sns.barplot(x=list(accuracy_scores.keys()), y=list(accuracy_scores.values()), palette="viridis")
plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

# Add % labels on top of bars
for i, v in enumerate(accuracy_scores.values()):
    plt.text(i, v + 0.01, f"{v:.2%}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("model_accuracy_comparison.png", dpi=300)
plt.show()