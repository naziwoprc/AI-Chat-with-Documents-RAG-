import chromadb
import hashlib
import os
from pypdf import PdfReader


class RAGEngine:
    def __init__(
        self, embed_model, persist_dir, llm_client, collection_name="documents"
    ):
        self.embed_model = embed_model
        self.persist_dir = persist_dir
        self.llm = llm_client
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def index_document(self, pdf_path, force_reindex=False):

        if not os.path.exists(pdf_path):
            raise FileNotFoundError

        with open(f"{pdf_path}", "rb") as file:
            file_hash = hashlib.sha256(file.read()).hexdigest()

        existing = self.collection.get(where={"file_hash": file_hash}, limit=1)

        if existing.get("ids"):
            if not force_reindex:
                print("File already indexed. Skipping...")
                return
            else:
                print("Reindexing file...")
                self.collection.delete(where={"file_hash": file_hash})
                print("Old chunks removed.")
        else:
            print("File not indexed yet. Proceeding...")

        pages = self._load_pdf(pdf_path)

        if not pages:
            raise ValueError("No extractable text found. The PDF might be scanned.")
        chunks = self._chunk_text(pages)
        texts = [c["text"] for c in chunks]
        embeddings = self.embed_model.encode(texts, normalize_embeddings=True)

        metadatas = [
            {"file_hash": file_hash, "page_number": c["page_number"]} for c in chunks
        ]

        ids = [f"{file_hash}_{i}" for i in range(len(chunks))]

        self.collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            ids=ids,
        )

        print(f"✅ Indexed {len(chunks)} chunks from {pdf_path}")

    def _load_pdf(self, pdf_path):
        reader = PdfReader(pdf_path)
        pages = []

        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()

            if not page_text:
                continue

            pages.append({"page_number": i + 1, "text": page_text.strip()})

        return pages

    def _chunk_text(self, pages, chunk_size=200, overlap=40):
        if overlap >= chunk_size:
            raise ValueError("Overlap must be less than chunk size.")

        tokenizer = self.embed_model.tokenizer
        max_len = self.embed_model.max_seq_length
        chunk_size = max_len - 20
        chunks = []
        step = chunk_size - overlap

        for page in pages:
            text = page["text"]
            page_number = page["page_number"]

            tokens = tokenizer(text, add_special_tokens=False)["input_ids"]

            for start in range(0, len(tokens), step):
                end = start + chunk_size
                chunk_tokens = tokens[start:end]

                if not chunk_tokens:
                    continue

                chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

                chunks.append({"page_number": page_number, "text": chunk_text})

        return chunks

    def retrieve(self, question, top_k=3):
        question_embedding = self.embed_model.encode(
            [question], normalize_embeddings=True
        )
        results = self.collection.query(
            query_embeddings=question_embedding.tolist(),
            n_results=top_k,
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        retrieved = []

        for doc, meta, dist in zip(docs, metas, dists):
            retrieved.append(
                {"text": doc, "page_number": meta["page_number"], "score": 1 - dist}
            )

        return retrieved

    def answer(self, question, top_k=3):
        retrieved = self.retrieve(question, top_k=top_k)

        context_parts = []
        for i, r in enumerate(retrieved, 1):
            context_parts.append(f"[{i}] (Page{r['page_number']}) \n {r['text']}")

        context = "\n\n".join(context_parts)

        prompt = (
            "Answer ONLY using the provided context.\n"
            'If the answer is not in the context, say "I don\'t know."\n\n'
            f"Context:\n{context}\n\n"
            f"Question:\n{question}"
        )

        return self.llm.generate(prompt)


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer
    from llm_client import LLMClient
    from dotenv import load_dotenv
    import os

    load_dotenv()

    llm = LLMClient(api_key=os.getenv("NVIDIA_API_KEY"))
    model = SentenceTransformer("all-MiniLM-L6-v2")

    engine = RAGEngine(embed_model=model, persist_dir="./chroma_db", llm_client=llm)

    engine.index_document("data/liver_disease.pdf")

    print("\n--- Final RAG Answer ---\n")
    answer = engine.answer("What are the symptoms of liver  disease?")
    print(answer)
