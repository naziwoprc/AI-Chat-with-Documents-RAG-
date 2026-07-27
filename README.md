````markdown
# 🤖 AI Chat with Documents (RAG System)

An interactive AI application that allows you to chat with your PDF documents. Built with a clean, modular architecture, this project uses **Streamlit** for the frontend UI and a custom **Retrieval-Augmented Generation (RAG)** engine on the backend to provide accurate, context-aware answers.

---

## 🧠 How It Works

1. **📄 Ingestion (`data/liver_disease.pdf`):** The system reads and extracts text from the provided PDF document.
2. **✂️ Chunking & Embedding:** The text is broken down into smaller chunks and converted into vector embeddings using Hugging Face models.
3. **🎯 Retrieval (`rag_engine.py`):** When a user asks a question, the engine finds the most relevant text chunks using vector similarity search.
4. **💬 Generation (`app.py`):** The retrieved context and the user's question are sent to an LLM (via NVIDIA API) to generate a precise, grounded answer.

---

## ✨ Features

- **Beautiful UI:** Clean and responsive chat interface built with Streamlit.
- **Modular Code:** Separation of concerns between the UI (`app.py`) and the AI logic (`rag_engine.py`).
- **Context-Aware:** The LLM is strictly instructed to answer _only_ based on the provided PDF context, reducing hallucinations.
- **Secure:** API keys are safely hidden using `.env` variables.

---

## 🛠️ Tech Stack

| Technology                 | Purpose                            |
| :------------------------- | :--------------------------------- |
| **Streamlit**              | Frontend Web UI                    |
| **LangChain / ChromaDB**   | RAG orchestration & Vector Storage |
| **Sentence-Transformers**  | Generating text embeddings         |
| **PyPDF**                  | PDF text extraction                |
| **NVIDIA NIM (Llama 3.1)** | Large Language Model API           |
| **Python-dotenv**          | Environment variable management    |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- An NVIDIA API Key ([Get one here](https://build.nvidia.com/))

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/naziwoprc/AI-Chat-with-Documents-RAG-.git
   cd AI-Chat-with-Documents-RAG-
   ```
````

2. **Create and activate a virtual environment:**

   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your environment variables:**
   Create a `.env` file in the root directory and add your key:
   ```env
   NVIDIA_API_KEY=nvapi-your_actual_key_here
   ```

---

## ▶️ Usage

1. Make sure your PDF file is placed inside the `data/` folder (e.g., `data/liver_disease.pdf`).
2. Ensure your virtual environment is active.
3. Run the Streamlit application:

```bash
streamlit run app.py
```

_A new tab will automatically open in your web browser with the chat interface!_

---

## 📁 Project Structure

```text
ai-chat-documents/
│
├── .env                 # YOUR SECRET API KEY (Git-ignored)
├── .gitignore           # Tells Git which files to ignore
├── README.md            # Project documentation
├── requirements.txt     # Python dependencies
├── app.py               # Streamlit UI (Frontend)
├── rag_engine.py        # هسته RAG (Backend RAG logic)
│
└── data/                # Folder containing your documents
    └── liver_disease.pdf
```

---
