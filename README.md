# Legal Document Q&A with Vector Search

This project lets you load a PDF containing a legal process and ask questions about it using **semantic search (RAG)**.  
It is possible to choose between very common different **chunking strategies**, adjust the number of retrieved passages (`k`), and query the document in a simple **chat interface**.

## Features
- Upload any PDF
- Select from 4 chunking strategies (fixed, sentences, paragraphs, sliding)
- Choose top-k results
- Chat with the document (retrieval-only)
- Powered by [SentenceTransformers](https://www.sbert.net/) and [FAISS](https://faiss.ai/)

## Installation
```bash
git clone https://github.com/lsampaiorocha/legal-doc-rag.git
cd legal-doc-rag
pip install -r requirements.txt
```

## Run the app
```bash
streamlit run app.py
```