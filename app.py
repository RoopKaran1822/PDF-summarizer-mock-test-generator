import streamlit as st
import os

from app.pdf_utils import extract_text_from_pdf
from app.summarizer import summarize_text, load_summarizer_model
from app.question_generator import generate_questions

st.set_page_config(page_title="AI PDF Summarizer + Mock Test", layout="wide")

if 'raw_text' not in st.session_state:
    st.session_state.raw_text = None
if 'summary' not in st.session_state:
    st.session_state.summary = None
if 'questions' not in st.session_state:
    st.session_state.questions = None
if 'page' not in st.session_state:
    st.session_state.page = "Summarizer"
if 'user_answers' not in st.session_state:
    st.session_state.user_answers = {}
if 'test_submitted' not in st.session_state:
    st.session_state.test_submitted = False
if 'score' not in st.session_state:
    st.session_state.score = 0

st.sidebar.title("📂 Navigation")
page_selection = st.sidebar.radio("Go to", ("Summarizer", "Mock Test"))
st.session_state.page = page_selection

st.title("Welcome to the AI PDF Summarizer and Mock Test System.")
st.write("""
    This application allows you to:
    1. Upload a PDF and generate a summary.
    2. Take a mock test based on the summary.
""")

if st.session_state.page == "Summarizer":
    st.header("Upload your PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None:
        os.makedirs("temp_pdfs", exist_ok=True)
        temp_pdf_path = os.path.join("temp_pdfs", uploaded_file.name)

        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"File '{uploaded_file.name}' uploaded successfully!")

        if st.button("Generate Summary and Questions"):
            st.subheader("Processing PDF...")
            with st.spinner("Extracting text from PDF..."):
                st.session_state.raw_text = extract_text_from_pdf(temp_pdf_path)

            if st.session_state.raw_text:
                st.success("Text extracted from PDF!")

                with st.spinner("Generating Summary..."):
                    tokenizer, model = load_summarizer_model()
                    st.session_state.summary = summarize_text(st.session_state.raw_text, tokenizer, model)

                if st.session_state.summary:
                    st.success("Summary Generated!")
                    st.markdown("""
                        <div style='background-color: #1e1e1e; color: white; padding: 1.2em; border-radius: 10px; font-size: 1.1em; line-height: 1.6'>
                            <strong>Generated Summary:</strong><br><br>{}
                        </div>
                    """.format(st.session_state.summary.replace('\n', '<br>')), unsafe_allow_html=True)

                    with st.spinner("Generating Questions..."):
                        try:
                            generated_q = generate_questions(st.session_state.summary)
                            if generated_q:
                                st.session_state.questions = generated_q
                                st.session_state.user_answers = {i: None for i in range(len(generated_q))}
                                st.session_state.test_submitted = False
                                st.session_state.score = 0
                            else:
                                st.session_state.questions = None
                        except Exception as e:
                            st.error(f"Error during question generation: {e}")
                            st.session_state.questions = None

                    if st.session_state.questions:
                        st.success(f"Questions Generated! ({len(st.session_state.questions)} questions)")
                        st.info("Go to the 'Mock Test' page to take the quiz.")
                    else:
                        st.warning("No questions generated. Try another PDF.")
                else:
                    st.warning("Could not generate summary.")
            else:
                st.error("Failed to extract text from the PDF.")

        try:
            if os.path.exists(temp_pdf_path):
                os.remove(temp_pdf_path)
        except Exception as e:
            st.error(f"Error cleaning up temporary file: {e}")

elif st.session_state.page == "Mock Test":
    st.header("Mock Test")

    if st.session_state.questions:
        st.write("### Take Your Mock Test!")
        st.info("Select an option for each question. Your score will be shown after you click 'Submit Test'.")

        with st.form(key="mock_test_form"):
            for i, q_item in enumerate(st.session_state.questions):
                st.write(f"**Question {i+1}: {q_item['question']}**")

                if 'options' in q_item:
                    if i not in st.session_state.user_answers:
                        st.session_state.user_answers[i] = None

                    selected_option = st.radio(
                        "Your Answer:",
                        q_item['options'],
                        index=q_item['options'].index(st.session_state.user_answers[i])
                        if st.session_state.user_answers[i] in q_item['options'] else None,
                        key=f"question_{i}_radio"
                    )
                    st.session_state.user_answers[i] = selected_option

                    if st.session_state.test_submitted:
                        correct_answer = q_item.get('answer')
                        if selected_option == correct_answer:
                            st.success(f"✅ Correct! The answer is: {correct_answer}")
                            st.info(q_item.get("explanation", ""))
                        else:
                            st.error(f"❌ Incorrect. Your answer: {selected_option}. Correct answer: {correct_answer}")
                            st.info(q_item.get("explanation", ""))
                else:
                    st.warning("This question has no options.")

                st.markdown("---")

            submit_button = st.form_submit_button("Submit Test")

            if submit_button:
                st.session_state.test_submitted = True
                score = sum(
                    1 for i, q in enumerate(st.session_state.questions)
                    if st.session_state.user_answers.get(i) == q.get('answer')
                )
                st.session_state.score = score
                st.success(f"🎯 You scored {score} out of {len(st.session_state.questions)}")
                st.balloons()
                #st.rerun()

    elif st.session_state.summary:
        st.info("No questions available. Please return to 'Summarizer' and generate them.")
    else:
        st.info("Please upload a PDF and generate content on the 'Summarizer' page.")
