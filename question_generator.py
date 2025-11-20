# from transformers import T5Tokenizer, T5ForConditionalGeneration
# import torch
# import random
# from app.bart_mcq_model import bart_generate_mcq

# def generate_questions(summary_text):
#     return bart_generate_mcq(summary_text, num_questions=5)

# # Load model and tokenizer
# tokenizer = T5Tokenizer.from_pretrained("valhalla/t5-small-e2e-qg")
# model = T5ForConditionalGeneration.from_pretrained("valhalla/t5-small-e2e-qg")
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)

# # Highlight the answer in the sentence
# def highlight_answer(text, answer):
#     return text.replace(answer, f"<hl> {answer} <hl>", 1)

# # Simple fallback to extract keyword for correct answer
# def extract_possible_answer(sentence):
#     for word in sentence.split():
#         if word.istitle() and len(word) > 3:
#             return word
#     return "Concept"

# def generate_questions(summary, num_questions=5):
#     sentences = summary.split(". ")
#     questions = []

#     for sent in sentences:
#         if len(sent.strip()) < 30:
#             continue

#         answer = extract_possible_answer(sent)
#         if not answer:
#             continue

#         highlighted = highlight_answer(sent, answer)
#         prompt = f"generate question: {highlighted}"
#         inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)

#         try:
#             outputs = model.generate(
#                 inputs["input_ids"],
#                 max_length=128,
#                 num_beams=4,
#                 num_return_sequences=1,
#                 early_stopping=True
#             )
#             decoded = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
#             question_text = decoded.split("<sep>")[0].strip().capitalize()

#             if not question_text or len(question_text.split()) < 4:
#                 continue  # Skip invalid questions

#             # Create options
#             distractors = ["None of the above", "All of the above", "Irrelevant"]
#             all_options = distractors + [answer]
#             random.shuffle(all_options)

#             questions.append({
#                 "question": question_text,
#                 "options": all_options,
#                 "answer": answer
#             })

#             if len(questions) >= num_questions:
#                 break

#         except Exception as e:
#             print(f"Failed to generate question for: {prompt}\nError: {e}")
#             continue

#     return questions
# app/question_generator.py
import random
import nltk
from transformers import T5Tokenizer, T5ForConditionalGeneration
import os
from dotenv import load_dotenv

load_dotenv()
nltk.download('punkt', quiet=True)
HF_TOKEN = os.getenv("HF_TOKEN")

def load_question_model():
    tokenizer = T5Tokenizer.from_pretrained("valhalla/t5-small-qg-hl", use_auth_token=HF_TOKEN)
    model = T5ForConditionalGeneration.from_pretrained("valhalla/t5-small-qg-hl", use_auth_token=HF_TOKEN)
    return tokenizer, model

def generate_questions(summary_text):
    tokenizer, model = load_question_model()
    input_text = "generate questions: " + summary_text
    input_ids = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

    output_ids = model.generate(
        input_ids,
        max_length=128,
        num_return_sequences=3,
        num_beams=3
    )

    sentences = nltk.sent_tokenize(summary_text)
    questions = []

    for i, output in enumerate(output_ids):
        q_text = tokenizer.decode(output, skip_special_tokens=True).strip()
        if '?' not in q_text:
            continue

        # Match question to a related sentence
        related = next((s for s in sentences if q_text.split()[0].lower() in s.lower()), sentences[i % len(sentences)])
        correct_answer = " ".join(related.split()[-4:]).strip(" .")

        # Get distractors
        distractors = []
        for s in sentences:
            if s != related and len(s.split()) > 4:
                d = " ".join(s.split()[:4])
                if d not in distractors and d != correct_answer:
                    distractors.append(d)
            if len(distractors) >= 3:
                break

        options = [correct_answer] + distractors[:3]
        random.shuffle(options)

        questions.append({
            "question": q_text,
            "options": options,
            "answer": correct_answer,
            "explanation": f"This is based on: \"{related.strip()}\""
        })

    return questions
