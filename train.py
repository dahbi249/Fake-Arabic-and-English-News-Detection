import pandas as pd
import numpy as np
import re
import string
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


# --------------------------
# TEXT CLEANING FUNCTION
# --------------------------

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    return text


# --------------------------
# LOAD DATA
# --------------------------

true_df = pd.read_csv("Dataset/true.csv")
fake_df = pd.read_csv("Dataset/fake.csv")

true_df["label"] = 0
fake_df["label"] = 1

df = pd.concat([true_df, fake_df], ignore_index=True)

# Clean text
df["text_clean"] = df["text"].apply(clean_text)

X = df["text_clean"]
y = df["label"]


# --------------------------
# TF-IDF
# --------------------------

vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1,2))
X_vec = vectorizer.fit_transform(X)


# --------------------------
# TRAIN MODEL
# --------------------------

model = LogisticRegression(max_iter=300)
model.fit(X_vec, y)

# --------------------------
# EVALUATE
# --------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

print("\nClassification Report:\n")
print(classification_report(y_test, model.predict(X_test)))


# --------------------------
# SAVE MODEL
# --------------------------

with open("saved/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("saved/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel + Vectorizer Saved Successfully!")
