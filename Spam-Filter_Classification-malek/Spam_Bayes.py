# ============================================
# SPAM EMAIL DETECTION USING NAIVE BAYES
# ============================================

import pandas as pd
import numpy as np
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================
# STEP 1: LOAD THE DATASET
# ============================================

data = pd.read_csv("spam_assassin.csv")   # 👈 Make sure this file is in your working directory
print("✅ Dataset loaded successfully!")
print(data.head())
print(data.describe)


# Detect text and label columns automatically
if 'text' in data.columns:
    text_col = 'text'
elif 'email' in data.columns:
    text_col = 'email'
elif 'message' in data.columns:
    text_col = 'message'
else:
    raise KeyError("❌ Could not find a valid text column (expected 'text', 'email', or 'message').")

if 'target' in data.columns:
    label_col = 'target'
elif 'label' in data.columns:
    label_col = 'label'
elif 'spam' in data.columns:
    label_col = 'spam'
else:
    raise KeyError("❌ Could not find a valid label column (expected 'target', 'label', or 'spam').")

print(f"\n📄 Using '{text_col}' as text column and '{label_col}' as label column.")

# ============================================
# STEP 2: CLEAN AND PREPROCESS TEXT
# ============================================

nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

print("\n🧹 Cleaning text data...")
data['cleaned'] = data[text_col].apply(clean_text)

# ============================================
# STEP 3: FEATURE EXTRACTION (TF-IDF)
# ============================================

print("\n🔠 Extracting features with TF-IDF...")
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(data['cleaned']).toarray()
y = data[label_col]

# ============================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📊 Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# ============================================
# STEP 5: TRAIN NAIVE BAYES MODEL
# ============================================

print("\n🤖 Training Multinomial Naive Bayes model...")
model = MultinomialNB()
model.fit(X_train, y_train)

# ============================================
# STEP 6: EVALUATE MODEL
# ============================================

y_pred = model.predict(X_test)

print("\n📈 Model Evaluation Results:")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ============================================
# STEP 7: TEST ON A NEW EMAIL
# ============================================

def predict_spam(email_text):
    cleaned = clean_text(email_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return "🚨 Spam" if prediction == 1 else "✅ Not Spam"

# Example test
test_email = """Congratulations! You’ve been selected for a free vacation! Click here to claim now."""
print("\n🔍 Example test email prediction:")
print(predict_spam(test_email))
