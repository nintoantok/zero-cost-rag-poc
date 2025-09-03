from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# 1. Setup embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Knowledge base docs
docs = [
    "Paris is the capital of France.",
    "France is in Europe.",
    "Paris is also known as City of Lights.",
    "The Eiffel Tower is one of the most famous landmarks in Paris.",
    "French is the official language of France."
]

# 2. Embed and index docs
doc_embeddings = embedder.encode(docs, convert_to_numpy=True)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

# 3. Retrieval function
def retrieve(query, k=2):
    q_embed = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(q_embed, k)
    return [docs[i] for i in indices[0]]

# 4. Small free LLM
generator = pipeline("text-generation", model="distilgpt2")

def rag_answer(query):
    retrieved = retrieve(query, k=2)
    context = "\n".join(retrieved)
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    result = generator(prompt, max_length=80, num_return_sequences=1, do_sample=True)
    return result[0]["generated_text"]

# 5. Test
if __name__ == "__main__":
    question = "Where is the Eiffel Tower situated?"
    print("Question:", question)
    print("Retrieved Docs:", retrieve(question))
    print("Answer:\n", rag_answer(question))

