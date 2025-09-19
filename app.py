import streamlit as st
import PyPDF2
import re
import nltk
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

nltk.download("punkt", quiet=True)

# -----------------------------
# Chunking strategies
# -----------------------------
def chunk_text_fixed(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def chunk_text_sentences(text, max_sentences=5):
    sentences = nltk.sent_tokenize(text)
    return [
        " ".join(sentences[i:i+max_sentences])
        for i in range(0, len(sentences), max_sentences)
    ]

def chunk_text_paragraphs(text, min_length=100):
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if len(p.strip()) > min_length]

def chunk_text_sliding(text, window_size=200, stride=100):
    words = text.split()
    chunks = []
    for start in range(0, len(words), stride):
        end = start + window_size
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
    return chunks

def chunk_document(text, strategy="fixed"):
    if strategy == "fixed":
        return chunk_text_fixed(text, chunk_size=400, overlap=50)
    elif strategy == "sentences":
        return chunk_text_sentences(text, max_sentences=5)
    elif strategy == "paragraphs":
        return chunk_text_paragraphs(text, min_length=100)
    elif strategy == "sliding":
        return chunk_text_sliding(text, window_size=200, stride=100)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

# -----------------------------
# PDF extraction
# -----------------------------
def extract_text_from_pdf(file):
    text = ""
    reader = PyPDF2.PdfReader(file)
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

# -----------------------------
# Embeddings + FAISS index
# -----------------------------
@st.cache_resource
def load_model(mdname):
    # força CPU para evitar erro do PyTorch
    return SentenceTransformer(mdname, device="cpu")

def build_index(chunks, model_name):
    model = load_model(model_name)
    embeddings = model.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    return model, index, embeddings

# -----------------------------
# Query to the model
# -----------------------------
def search_query(query, model, index, chunks, top_k=3):
    q_emb = model.encode([query])
    distances, indices = index.search(np.array(q_emb), top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append((chunks[idx], float(distances[0][i])))
    return results

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Legal Document Q&A", layout="wide")
st.title("Legal Document Q&A with Vector Search")

# Sidebar controls
uploaded_file = st.file_uploader("Upload a legal PDF", type="pdf")
language = st.selectbox("Choose language", ["English", "Portuguese"])
chunk_strategy = st.selectbox("Choose chunking strategy", ["fixed", "sentences", "paragraphs", "sliding"])
k_value = st.slider("Number of chunks to retrieve (k)", 1, 10, 3)

# Map model by language
model_map = {
    "English": "all-MiniLM-L6-v2",
    "Portuguese": "distiluse-base-multilingual-cased-v2"
}

# State
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Workflow
if uploaded_file:
    with st.spinner("Extracting text..."):
        document_text = extract_text_from_pdf(uploaded_file)
    st.success("PDF loaded!")

    chunks = chunk_document(document_text, strategy=chunk_strategy)
    st.write(f"Document split into {len(chunks)} chunks using **{chunk_strategy}** strategy.")

    with st.spinner("Building embeddings and FAISS index..."):
        model, index, embeddings = build_index(chunks, model_name=model_map[language])
    st.success("Index ready!")

    # guarda no session_state
    st.session_state.model = model
    st.session_state.index = index
    st.session_state.chunks = chunks

# Chat interface
st.subheader("Ask questions about the document")
user_input = st.text_input("Your question:")

if st.button("Ask") and user_input:
    if "model" in st.session_state and "index" in st.session_state and "chunks" in st.session_state:
        results = search_query(user_input, st.session_state.model, st.session_state.index, st.session_state.chunks, top_k=k_value)
        answer = results[0][0] if results else "No relevant passage found."
        st.session_state.chat_history.append({"question": user_input, "answer": answer})
    else:
        st.warning("Please upload and process a PDF first.")

# Always show history if available
for chat in reversed(st.session_state.chat_history):
    st.markdown(f"**Q:** {chat['question']}")
    st.markdown(f"**A:** {chat['answer']}")
    st.markdown("---")
