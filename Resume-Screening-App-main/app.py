# app.py
import os
import streamlit as st
import pickle
import docx
import PyPDF2
import re
from db_config import get_db_connection
from aws_utils import upload_file_to_s3

# -----------------------------
# Load saved model files (ensure these files exist in project root)
# -----------------------------
svc_model = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

# -----------------------------
# AWS / BUCKET (set via environment or replace below)
# -----------------------------
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "your-s3-bucket-name")

# -----------------------------
# Helpers: text cleaning & extraction
# -----------------------------
def clean_resume(txt):
    cleanText = re.sub(r'http\S+', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+', ' ', cleanText)
    cleanText = re.sub(r'@\S+', ' ', cleanText)
    cleanText = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText.strip()

def extract_text_from_pdf(path_or_file):
    pdf_reader = PyPDF2.PdfReader(path_or_file)
    text = ''
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

def extract_text_from_docx(path_or_file):
    doc = docx.Document(path_or_file)
    text = ''
    for para in doc.paragraphs:
        text += para.text + '\n'
    return text

def extract_text_from_txt(path_or_file):
    if isinstance(path_or_file, str):
        with open(path_or_file, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    else:
        try:
            return path_or_file.read().decode('utf-8')
        except Exception:
            return path_or_file.read().decode('latin-1')

def extract_text_from_file_path(file_path):
    ext = file_path.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(file_path)
    elif ext == 'docx':
        return extract_text_from_docx(file_path)
    elif ext == 'txt':
        return extract_text_from_txt(file_path)
    else:
        raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")

# -----------------------------
# Prediction and DB save
# -----------------------------
def predict_category(text):
    cleaned = clean_resume(text)
    vectorized = tfidf.transform([cleaned]).toarray()
    prediction = svc_model.predict(vectorized)
    category = le.inverse_transform(prediction)
    return category[0]

def save_to_database(filename, category, text):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO resumes (filename, category, resume_text)
            VALUES (%s, %s, %s)
        """, (filename, category, text))
        conn.commit()
        conn.close()
    except Exception as e:
        # In Streamlit show error
        st.error(f"Database Error: {e}")

# -----------------------------
# Streamlit app main UI
# -----------------------------
def main():
    st.set_page_config(page_title="Resume Category Predictor", page_icon="📄", layout="wide")
    st.title("Resume Category Prediction App")
    st.write("Upload a resume file (PDF, DOCX, TXT) to predict its job category. Uploaded files are stored in AWS S3.")

    uploaded_file = st.file_uploader("Choose your resume file", type=['pdf', 'docx', 'txt'])

    if uploaded_file is not None:
        # create temp folder
        os.makedirs("temp_uploads", exist_ok=True)
        local_path = os.path.join("temp_uploads", uploaded_file.name)

        # Save temporarily
        with open(local_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            # Extract text
            resume_text = extract_text_from_file_path(local_path)
            st.success("Text extracted successfully!")

            if st.checkbox("Show extracted text"):
                st.text_area("Resume Text", resume_text, height=300)

            # Predict
            category = predict_category(resume_text)
            st.subheader("Predicted Job Category:")
            st.write(f"**{category}**")

            # Save to database
            save_to_database(uploaded_file.name, category, resume_text)
            st.success("Resume saved to database!")

            # Upload to S3
            s3_key = f"resumes/{uploaded_file.name}"
            uploaded_ok = upload_file_to_s3(local_path, AWS_S3_BUCKET, s3_key)
            if uploaded_ok:
                st.success(f"Resume uploaded to S3: s3://{AWS_S3_BUCKET}/{s3_key}")
            else:
                st.warning("Failed to upload resume to S3. Check AWS credentials and bucket name.")

        except Exception as e:
            st.error(f"Error: {str(e)}")
        finally:
            # Remove local temp file
            try:
                if os.path.exists(local_path):
                    os.remove(local_path)
            except Exception:
                pass

if __name__ == '__main__':
    main()
