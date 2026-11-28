import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.utils import resample
from sklearn.metrics import classification_report
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import tkinter as tk
from tkinter import messagebox
from tkinter import ttk

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load datasets
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

# Remove missing values
train_df.dropna(inplace=True)
test_df.dropna(inplace=True)

# Preprocessing function
stop_words = set(stopwords.words('english'))
def preprocess(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    tokens = word_tokenize(text)
    filtered = [word for word in tokens if word not in stop_words]
    return " ".join(filtered)

# Apply preprocessing
train_df['tweet'] = train_df['tweet'].apply(preprocess)
test_df['tweet'] = test_df['tweet'].apply(preprocess)

# Upsample minority class for balance
df_majority = train_df[train_df.label == 0]
df_minority = train_df[train_df.label == 1]
df_minority_upsampled = resample(df_minority, replace=True, n_samples=len(df_majority), random_state=123)
train_df = pd.concat([df_majority, df_minority_upsampled]).sample(frac=1, random_state=123).reset_index(drop=True)

# Split text and labels
train_text = train_df['tweet'].tolist()
train_labels = train_df['label'].tolist()

# Vectorization
vectorizer = CountVectorizer()
train_text = vectorizer.fit_transform(train_text)

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(train_text, train_labels, test_size=0.2, random_state=0)

# Train using GridSearchCV
params = {'alpha': [0.1, 0.3, 0.5, 0.7, 1.0]}
clf = GridSearchCV(MultinomialNB(), params, cv=5)
clf.fit(X_train, y_train)

# Function to classify input
def classify_text(text):
    processed = preprocess(text)
    vector = vectorizer.transform([processed])
    prediction = clf.predict(vector)
    return "Hate speech" if prediction[0] == 1 else "Not hate speech"

# ---------- GUI ----------
root = tk.Tk()
root.title("Hate Speech Detector")
root.geometry("600x500")
root.configure(bg="#e6f2ff")

# Styling
style = ttk.Style()
style.configure("TButton", font=("Segoe UI", 12), padding=6)
style.configure("TLabel", font=("Segoe UI", 12), background="#e6f2ff")

# Title Label
title = tk.Label(root, text="Hate Speech Detection", font=("Segoe UI", 18, "bold"), bg="#e6f2ff", fg="#003366")
title.pack(pady=20)

# Text Entry
text_label = tk.Label(root, text="Enter text to classify:", font=("Segoe UI", 12), bg="#e6f2ff")
text_label.pack()

text_input = tk.Text(root, height=6, width=60, font=("Segoe UI", 11), wrap=tk.WORD, bd=2, relief=tk.GROOVE)
text_input.pack(pady=10)

# Prediction Output Label
result_label = tk.Label(root, text="Prediction: ", font=("Segoe UI", 14, "bold"), bg="#e6f2ff", fg="#005580")
result_label.pack(pady=20)

# Button callback
def on_classify():
    user_input = text_input.get("1.0", tk.END).strip()
    if not user_input:
        messagebox.showwarning("Empty Input", "Please enter some text to classify.")
        return
    result = classify_text(user_input)
    result_label.config(text=f"Prediction: {result}", fg="#cc0000" if result == "Hate speech" else "#009933")

# Classify Button
classify_btn = ttk.Button(root, text="Classify", command=on_classify)
classify_btn.pack(pady=10)

# Footer
footer = tk.Label(root, text="Developed by Your Name", font=("Segoe UI", 10), bg="#e6f2ff", fg="#666666")
footer.pack(side=tk.BOTTOM, pady=10)

root.mainloop()
