# main.py

from app.pdf_utils import extract_text_from_pdf
from app.summarizer import (
    summarize_text,
    load_summarizer_model
)
from app.question_generator import generate_questions

def process_pdf(pdf_path):
    # Step 1: Extract text
    raw_text = extract_text_from_pdf(pdf_path)

    # Step 2: Load summarizer model
    summarizer_tokenizer, summarizer_model = load_summarizer_model()

    # Step 3: Summarize the text
    summary = summarize_text(raw_text, summarizer_tokenizer, summarizer_model)

    # Step 4: Generate questions from the summary (no model args needed now)
    questions = generate_questions(summary)

    return summary, questions
