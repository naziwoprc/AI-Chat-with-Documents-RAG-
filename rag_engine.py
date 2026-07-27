import os
import requests
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

# ==========================================
# 1. SETUP & CONFIGURATION
# ==========================================
load_dotenv()

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# API Configuration
API_KEY = os.getenv("NVIDIA_API_KEY")
API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

SYSTEM_PROMPT = "You are a helpful assistant. Answer ONLY using the provided context. If the answer is not in the context, say 'I don't know.'"


# ==========================================
# 2. RETRIEVAL LOGIC (Finding the best chunks)
# ==========================================
def get_relevant_context(chunks, question, top_k=2):
    """Embeds the chunks and question, returns the top K chunks as a string."""
    chunk_embeddings = model.encode(chunks)
    question_embedding = model.encode([question])

    # Calculate similarities and flatten to a 1D array
    scores = cosine_similarity(question_embedding, chunk_embeddings).flatten()

    # Get the indices of the top K highest scores, reversed so best is first
    top_indices = np.argsort(scores)[-top_k:][::-1]

    # Build the context string
    context_text = ""
    for count, idx in enumerate(top_indices, start=1):
        context_text += f"[{count}] {chunks[idx]}\n"

    return context_text


# ==========================================
# 3. GENERATION LOGIC (Calling the LLM)
# ==========================================
def generate_answer(prompt):
    """Sends the prompt to the NVIDIA API and returns the text response."""
    payload = {
        "model": "meta/llama-3.1-70b-instruct",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 4000,
    }

    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=60)

    if response.status_code != 200:
        print(f"API ERROR: {response.status_code}")
        print(response.text)
        return None

    try:
        return response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        print("Unexpected API response format:")
        print(response.text)
        return None


# ==========================================
# 4. EXECUTION (Tying it all together)
# ==========================================
if __name__ == "__main__":
    # Your mock database
    chunks = [
        "Liver disease is a serious condition.",
        "Pizza is a delicious food.",
        "I love AI engineering.",
    ]

    question = "Is liver disease serious?"

    # Step 1: Get relevant context
    context = get_relevant_context(chunks, question)

    # Step 2: Build the final prompt
    final_prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\nQuestion:\n{question}"

    # Step 3: Get the answer from the LLM
    final_answer = generate_answer(final_prompt)

    # Step 4: Print the result
    print("-" * 50)
    print("QUESTION:", question)
    print("-" * 50)
    print("ANSWER:\n", final_answer)
