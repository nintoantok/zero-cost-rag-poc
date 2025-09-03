# RAG Proof of Concept

This is a minimal **Retrieval-Augmented Generation (RAG)** pipeline using:

- SentenceTransformers (`all-MiniLM-L6-v2`) for embeddings
- FAISS for vector search
- Hugging Face Transformers (`distilgpt2`) for text generation

---

## 🚀 Setup

Clone this repo and create a virtual environment:

```bash
python3 -m venv rag-env
source rag-env/bin/activate   # Linux/Mac
rag-env\Scripts\activate      # Windows PowerShell
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Run

```bash
python rag_poc.py
```

You should see the retrieved docs and a generated answer.
