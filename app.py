import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.title("Sentiment Analysis App")

# User input
user_input = st.text_area("Enter your review:")

if st.button("Analyze Sentiment"):

    # Transform text
    transformed_input = vectorizer.transform([user_input])

    # Predict
    prediction = model.predict(transformed_input)

    # Output
    st.subheader("Prediction:")

    if prediction[0] == "positive":
        st.success("Positive 🙂")

    else:
        st.error("Negative 😠")