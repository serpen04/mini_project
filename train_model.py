import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

# Load dataset
data = pd.read_csv("reviews.csv")

# Features and labels
X = data["review"]
y = data["sentiment"]

# Text vectorization
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Train model on full dataset
model = MultinomialNB()
model.fit(X_vectorized, y)

# Check training accuracy
accuracy = model.score(X_vectorized, y)

print("Accuracy:", accuracy)

# Save model
pickle.dump(model, open("sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained successfully")