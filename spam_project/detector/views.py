from django.shortcuts import render
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -------------------------------
# LOAD DATASET
# -------------------------------
data = pd.read_csv("detector/spam_dataset.csv")

X = data['message_content']
y = data['is_spam']

# -------------------------------
# TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# VECTORIZATION
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -------------------------------
# MODEL TRAINING
# -------------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -------------------------------
# MODEL TESTING
# -------------------------------
y_pred = model.predict(X_test_vec)
accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)

# -------------------------------
# INDEX PAGE
# -------------------------------
def index(request):
    return render(request, "index.html")

# -------------------------------
# HOME PAGE
# -------------------------------
def home(request):
    result = ""
    color = ""
    spam = 0
    ham = 0
    error = ""

    if request.method == "POST":
        message = request.POST.get("message")

        if message and message.strip() != "":
            msg_vec = vectorizer.transform([message])
            prediction = model.predict(msg_vec)[0]
            probabilities = model.predict_proba(msg_vec)[0]

            spam = round(probabilities[1] * 100, 2)
            ham = round(probabilities[0] * 100, 2)

            if prediction == 1:
                result = "SPAM"
                color = "#e74c3c"
            else:
                result = "NOT SPAM"
                color = "#2ecc71"
        else:
            error = "Please enter email text before analyzing."

    return render(
        request,
        "home.html",
        {
            "result": result,
            "color": color,
            "spam": spam,
            "ham": ham,
            "accuracy": accuracy,
            "error": error
        }
    )
