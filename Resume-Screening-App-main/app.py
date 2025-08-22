
import streamlit as st
import pickle
import docx
import PyPDF2
import re

# Load saved files
svc_model = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

def clean_resume(txt):
    cleanText = re.sub(r'http\S+', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+', ' ', cleanText)
    cleanText = re.sub(r'@\S+', ' ', cleanText)
    cleanText = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText.strip()

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    text = ''
    for para in doc.paragraphs:
        text += para.text + '\n'
    return text

def extract_text_from_txt(file):
    try:
        text = file.read().decode('utf-8')
    except:
        text = file.read().decode('latin-1')
    return text

def handle_file_upload(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(uploaded_file)
    elif ext == 'docx':
        return extract_text_from_docx(uploaded_file)
    elif ext == 'txt':
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")

def predict_category(text):
    cleaned = clean_resume(text)
    vectorized = tfidf.transform([cleaned]).toarray()
    prediction = svc_model.predict(vectorized)
    category = le.inverse_transform(prediction)
    return category[0]

def main():
    st.set_page_config(page_title="Resume Category Predictor", page_icon="📄", layout="wide")
    st.title("Resume Category Prediction App")
    st.write("Upload a resume file (PDF, DOCX, TXT) to predict its job category.")

    uploaded_file = st.file_uploader("Choose your resume file", type=['pdf', 'docx', 'txt'])

    if uploaded_file is not None:
        try:
            resume_text = handle_file_upload(uploaded_file)
            st.success("Text extracted successfully!")
            if st.checkbox("Show extracted text"):
                st.text_area("Resume Text", resume_text, height=300)

            category = predict_category(resume_text)
            st.subheader("Predicted Job Category:")
            st.write(f"**{category}**")

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == '__main__':
    main()
