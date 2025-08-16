import os
import tempfile
import requests
import fitz
import concurrent.futures
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain_groq import ChatGroq

load_dotenv()

API_KEY = os.getenv("API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = Flask(__name__)

# ------------------ Authentication ------------------
def check_auth(req):
    return req.headers.get("Authorization", "") == f"Bearer {API_KEY}"

# ------------------ PDF Download ------------------
def download_pdf(url):
    response = requests.get(url, stream=True)
    response.raise_for_status()
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    with open(temp_file.name, "wb") as f:
        for chunk in response.iter_content(1024):
            f.write(chunk)
    return temp_file.name

# ------------------ Extract PDF Text ------------------
def extract_text_from_pdf(pdf_path):
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc:
            text += page.get_text()
    return text

# ------------------ Create Vectorstore ------------------
def create_vectorstore(text):
    # Split into ~1000 char chunks
    chunks = [text[i:i + 1000] for i in range(0, len(text), 1000)]
    docs = [Document(page_content=chunk) for chunk in chunks]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)

# ------------------ Answer a Single Question ------------------
def answer_question(q, retriever):
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama3-70b-8192",
        temperature=0.2,
        max_tokens=256
    )
    docs = retriever.get_relevant_documents(q)
    context = "\n".join([d.page_content for d in docs[:3]])  # top 3 relevant docs

    prompt_text = f"""
You are a helpful assistant. Use the context below to answer the question.
If the answer is not found, say "Not mentioned".

Context:
{context}

Question:
{q}

Answer:
"""
    return llm.predict(prompt_text).strip()

# ------------------ API Endpoint ------------------
@app.route("/api/v1/hackrx/run", methods=["POST"])
def run():
    try:
        if not check_auth(request):
            return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json()
        doc_url = data.get("documents")
        questions = data.get("questions", [])

        if not doc_url or not questions:
            return jsonify({"error": "Missing documents or questions"}), 400

        # Process PDF
        pdf_path = download_pdf(doc_url)
        text = extract_text_from_pdf(pdf_path)
        vectorstore = create_vectorstore(text)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        # Run in parallel
        with concurrent.futures.ThreadPoolExecutor() as executor:
            answers = list(executor.map(lambda q: answer_question(q, retriever), questions))

        return jsonify({"answers": answers})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------ Run Server ------------------
if __name__ == "_main_":
    app.run(host="0.0.0.0", port=8080, debug=True)