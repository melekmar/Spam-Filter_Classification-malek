
# 📧 Spam Email Classification (Logistic Regression & Naive Bayes)

## 🧠 Project Overview
This project applies **Machine Learning** to classify emails as **Spam** or **Not Spam** using **Python**.  
We use **TF-IDF Vectorization** for text feature extraction and two popular ML algorithms:
- **Logistic Regression**
- **Naive Bayes**

The dataset contains **5,000 labeled emails** (spam & non-spam).  
The project includes full data cleaning, training, evaluation, and prediction.

---

## 📂 Repository Structure
Spam-Filter_Classification/
│
├── Spam Filter.py # Main training script (Logistic Regression & Naive Bayes)
├── spam_program.py # Prediction script (loads saved model)
├── spam_assassin.csv # Dataset file (if included)
├── Logistic spam model.pkl # Saved Logistic Regression model
├── NaiveBayes spam model.pkl # Saved Naive Bayes model
├── vectorizer.pkl # Saved TF-IDF vectorizer
├── README.md # Project documentation
└── requirements.txt # Python dependencies


---

## 🧰 Requirements

Install all dependencies from `requirements.txt`:
```bash
pip install -r requirements.txt
Required Libraries
pandas

numpy

scikit-learn

nltk

joblib

re

⚙️ How It Works
Load Dataset
Loads and inspects email data (with text and target columns).

Clean Text Data
Removes punctuation, links, numbers, email addresses, and stopwords.

Feature Extraction
Uses TF-IDF Vectorization to convert text into numerical features.

Model Training
Trains both:

Logistic Regression (Logistic spam model.pkl)

Naive Bayes (NaiveBayes spam model.pkl)

Model Evaluation
Reports accuracy, confusion matrix, and classification metrics.

Model Saving
Saves trained model and vectorizer for future predictions using joblib.

Prediction
Loads the model and predicts whether a new email is spam or not.

🚀 Usage
🧪 1. Train the Model
Run this to train and save your models:

bash
Copy code
python "Spam Filter.py"
This will generate:
Logistic spam model.pkl
NaiveBayes spam model.pkl
vectorizer.pkl
📩 2. Test the Model
Run the prediction script:

bash
python "spam_program.py"
Example inside:

python
predict_spam("Congratulations! You’ve won a free iPhone! Click here to claim now.")
# Output: 🚨 Spam
📊 Model Performance
Model	Accuracy	Notes
Logistic Regression	~97%	Fast, effective baseline
Naive Bayes	~96%	Simple, great for text classification

(Accuracy may vary based on dataset split)

🧹 Text Cleaning Example
Raw Email:

"From: offers@cheapstuff.com — Buy now for 70% off!!!"
After Cleaning:

"buy now off"
💾 Saving & Loading Models
import joblib

# Save
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# Load
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
🧑‍💻 Author
Phitcha [Your Last Name]
📘 Applied AI Course — Ascencia Business School
💡 Project: Spam Email Detection using Machine Learning

🏷️ License
This project is licensed under the MIT License — you’re free to use, modify, and share it.