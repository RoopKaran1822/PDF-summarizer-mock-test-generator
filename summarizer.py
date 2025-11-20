# summarizer.py

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import streamlit as st

@st.cache_resource
def load_summarizer_model():
    model_name = "t5-small"  # or "t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model

def summarize_text(text, tokenizer, model, max_length=150, chunk_size=500):
    inputs = []
    text_chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    device = model.device

    for chunk in text_chunks:
        input_ids = tokenizer.encode("summarize: " + chunk, return_tensors="pt", max_length=512, truncation=True).to(device)
        summary_ids = model.generate(input_ids, max_length=max_length, min_length=30, length_penalty=2.0, num_beams=4, early_stopping=True)
        output = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        inputs.append(output)

    return " ".join(inputs)
@st.cache_resource
def load_question_generator_model():
    model_name = "iarfmoose/t5-base-question-generator"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model

# app/summarizer.py
from transformers import BartForConditionalGeneration, BartTokenizer
import torch
import os
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

def load_summarizer_model():
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn", use_auth_token=HF_TOKEN)
    model = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn", use_auth_token=HF_TOKEN)
    return tokenizer, model

def summarize_text(text, tokenizer, model, max_length=512, summary_max_len=200):
    inputs = tokenizer.batch_encode_plus([text], max_length=max_length, truncation=True, return_tensors="pt")
    summary_ids = model.generate(inputs["input_ids"], max_length=summary_max_len, min_length=50, length_penalty=2.0, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary
