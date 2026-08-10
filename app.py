import streamlit as st
import joblib

pipe = joblib.load("email_spam_model.pkl")

st.title("Email Spam Detection App")

subject = st.text_input("Email Subject")
body = st.text_area("Email Body")

if st.button("Predict"):
    if subject.strip() == "" and body.strip() == "":
        st.warning("Please enter a subject or body.")
    else:
        text = subject + " " + body
        prediction = pipe.predict([text])[0]         
        probabilities = pipe.predict_proba([text])[0]
        confidence = round(max(probabilities), 4)
        label_map = {0: "ham", 1: "spam"}
        label = label_map.get(prediction, str(prediction))

        st.subheader("Prediction Result")
        st.write(f"**This email message is** {label}")
