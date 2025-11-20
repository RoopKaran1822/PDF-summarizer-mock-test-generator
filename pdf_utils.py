import pdfplumber

def extract_text_from_pdf(pdf_path):
    full_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                full_text += page.extract_text() or ""
        return full_text.strip()
    except Exception as e:
        print("Error reading PDF:", e)
        return ""


#def extract_text_from_pdf(pdf_path):
#    text = ""
#    with pdfplumber.open(pdf_path) as pdf:
#        for page in pdf.pages:
#            text += page.extract_text() or ""
#    return text.strip()
