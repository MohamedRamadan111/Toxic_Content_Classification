import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

MODEL_PATH = "./fine_tuned_model"
BASE_MODEL = "distilbert-base-uncased"

@st.cache_resource
def load_model():
    base_model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=9
    )

    model = PeftModel.from_pretrained(base_model, MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model.eval()
    return model, tokenizer

def classify_text(text):
    model, tokenizer = load_model()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)

    score, predicted_class = torch.max(probs, dim=1)

    label_name = model.config.id2label[predicted_class.item()]
    return label_name, score.item()
