import streamlit as st
from imagecaption import generate_caption
from textclassifier import classify_text
from database import init_db, save_to_db, load_db

CONFIDENCE_THRESHOLD = 0.50

init_db()

st.title("Toxic Content Classification App")

option = st.radio("Choose Input Type", ["Text", "Image"])

if option == "Text":
    user_text = st.text_area("Enter text:")
    
    if st.button("Classify"):
        label, score = classify_text(user_text)

        if score >= CONFIDENCE_THRESHOLD:
            save_to_db(user_text, label, score)
            st.success(f"Label: {label} (Confidence: {score:.2f})")
        else:
            st.warning(f"Low confidence prediction ({score:.2f}). Not saved.")

if option == "Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

    if uploaded_file is not None:
        caption = generate_caption(uploaded_file)
        label, score = classify_text(caption)

        st.write("Generated Caption:", caption)

        if score >= CONFIDENCE_THRESHOLD:
            save_to_db(caption, label, score)
            st.success(f"Label: {label} (Confidence: {score:.2f})")
        else:
            st.warning(f"Low confidence prediction ({score:.2f}). Not saved.")

if st.button("View Database"):
    st.text(load_db())
