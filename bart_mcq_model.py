from transformers import BartTokenizer, BartForConditionalGeneration
import torch

# Load BART model and tokenizer
tokenizer = BartTokenizer.from_pretrained("facebook/bart-large")
model = BartForConditionalGeneration.from_pretrained("facebook/bart-large")
model.eval()

def bart_generate_mcq(text, num_questions=3):
    prompt = (
        f"Generate {num_questions} multiple-choice questions from the following text. "
        "Each question must start with 'Q:' and have options labeled as 'A.', 'B.', 'C.', 'D.'. "
        "End each question block with the correct answer as 'Answer: <option>'.\n\n"
        f"Text:\n{text.strip()}"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=512,
            num_beams=4,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            early_stopping=True
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n📦 RAW GENERATED TEXT:\n", generated_text)
    questions = parse_mcqs(generated_text)

    if not questions:
        print("⚠️ No valid MCQs parsed. Here's what BART produced:\n", generated_text)

    return questions

def parse_mcqs(raw_output):
    questions = []
    lines = raw_output.strip().split("\n")
    q = None
    options = []
    answer = None

    for line in lines:
        line = line.strip()
        if line.startswith("Q") or line.startswith("Question"):
            if q and options:
                questions.append({"question": q, "options": options, "answer": answer})
            q = line.split(":", 1)[-1].strip()
            options = []
            answer = None
        elif line.startswith(("A.", "B.", "C.", "D.")):
            options.append(line.strip())
        elif line.startswith("Answer:"):
            answer = line.split(":", 1)[-1].strip()

    if q and options:
        questions.append({"question": q, "options": options, "answer": answer})

    return questions
