import joblib
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer

# ============================================
# STEP 1: SETUP
# ============================================


print("✅ Model and vectorizer saved successfully!")


# Load stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# Load saved model and vectorizer
model = joblib.load("Logistic spam model.pkl")
vectorizer = joblib.load("vectorizer.pkl") 

# Save model and vectorizer
joblib.dump(model, "Logistic spam model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")


# ============================================
# STEP 2: TEXT CLEANING FUNCTION
# ============================================

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # remove URLs
    text = re.sub(r'\S+@\S+', '', text)         # remove email addresses
    text = re.sub(r'[^a-z\s]', '', text)        # remove punctuation/numbers
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

# ============================================
# STEP 3: PREDICTION FUNCTION
# ============================================

def predict_spam(email_text):
    cleaned = clean_text(email_text)
    vectorized = vectorizer.transform([cleaned])  # ✅ Transform the text
    prediction = model.predict(vectorized)[0]     # ✅ Predict on the vectorized data
    return "🚨 Spam" if prediction == 1 else "✅ Not Spam"

# ============================================
# STEP 4: TEST EXAMPLE
# ============================================

test_email = """
From ilug-admin@linux.ie Mon Aug 19 11:02:47 2002 
Return-Path: <ilug-admin@linux.ie> 
Delivered-To: yyyy@localhost.netnoteinc.com 
Received: from localhost (localhost [127.0.0.1]) by phobos.labs.netnoteinc.com 
(Postfix) with ESMTP id CB0FC44196 for <jm@localhost>; Mon, 19 Aug 2002 05:54:24 -0400 (EDT)
Subject: Re: [ILUG] expanding a string multiple times
"""

print("\n🔍 Prediction result:")
print(predict_spam(test_email))


