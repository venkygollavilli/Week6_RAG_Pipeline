import os
import uuid
import logging
from typing import List, Tuple, Optional

import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from transformers import pipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)


class Configuration:
    PERSIST_DIRECTORY = "./chroma_persist"
    COLLECTION_NAME = "pdf_chunks"
    CHUNK_SIZE = 800            # smaller chunk size for QA accuracy
    CHUNK_OVERLAP = 200         # smaller overlap
    MIN_CHUNK_LENGTH = 80
    QA_MODEL_NAME = "deepset/roberta-base-squad2"
    TEXT2TEXT_MODEL_NAME = "google/flan-t5-base"
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    TOP_K = 30
    SIMILARITY_THRESHOLD = 0.7  # Relaxed threshold for retrieval
    QA_SCORE_THRESHOLD = 0.01   # Lower threshold for debugging QA answers


class PDFExtractor:
    @staticmethod
    def extract_text(pdf_path: str) -> Optional[str]:
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            logging.info(f"Extracted text from {pdf_path}")
            return text
        except Exception as e:
            logging.error(f"Error extracting text from {pdf_path}: {e}")
            return None


class TextChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int, min_chunk_length: int):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.min_chunk_length = min_chunk_length

    def chunk_text(self, text: str) -> List[str]:
        chunks = self.splitter.split_text(text)
        filtered_chunks = [c for c in chunks if len(c.strip()) >= self.min_chunk_length]
        logging.info(f"Created {len(filtered_chunks)} chunks after filtering out short ones")
        return filtered_chunks


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=True)
        logging.info(f"Generated {len(embeddings)} embeddings")
        return embeddings


class VectorStore:
    def __init__(self, persist_directory: str, collection_name: str):
        self.client = chromadb.Client(Settings(persist_directory=persist_directory))
        try:
            self.collection = self.client.get_collection(collection_name)
            logging.info(f"Using existing collection '{collection_name}'")
        except Exception:
            self.collection = self.client.create_collection(name=collection_name)
            logging.info(f"Created new collection '{collection_name}'")

    def add_chunks(self, chunks: List[str], embeddings: List[List[float]], source: str):
        ids = [uuid.uuid4().hex for _ in chunks]
        metadatas = [
            {"chunk_id": ids[i], "source": source}
            for i in range(len(chunks))
        ]
        self.collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metadatas)
        logging.info(f"Added {len(chunks)} chunks from '{source}' to collection")

    def get_all_chunks(self):
        all_data = self.collection.get()
        return all_data.get("documents", []), all_data.get("metadatas", [])

    def query(self, query_embedding: List[float], top_k: int) -> dict:
        results = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        return results


class QAService:
    def __init__(self, qa_model_name: str, text2text_model_name: str, device: int = -1):
        self.qa_pipeline = pipeline("question-answering", model=qa_model_name, device=device)
        self.text2text_pipeline = pipeline("text2text-generation", model=text2text_model_name, device=device)

    def answer_question(self, question: str, context: str) -> Tuple[str, float]:
        qa_input = {"question": question, "context": context}
        logging.info(f"QA input: {qa_input}")
        output = self.qa_pipeline(**qa_input)
        logging.info(f"QA output: {output}")
        answer = output.get("answer", "").strip()
        score = output.get("score", 0)
        return answer, score

    def synthesize_answers(self, extracted_answers: List[str], question: str) -> str:
        if not extracted_answers:
            return "I don't know."

        combined_text = " ".join(extracted_answers)
        prompt = (
            f"You are an expert assistant. Based on the following extracted answers, "
            f"compose a detailed, clear, and comprehensive explanation responding to: {question}\n\n"
            f"Extracted answers:\n{combined_text}\n\n"
            f"Use complete sentences and avoid repetition."
        )
        synth_output = self.text2text_pipeline(
            prompt,
            max_new_tokens=400,
            do_sample=False,
            temperature=0.0,
            no_repeat_ngram_size=3,
            top_p=0.9
        )
        final_answer = synth_output[0].get("generated_text", "").strip()
        if not final_answer:
            return "I don't know."
        return final_answer


class RAGSystem:
    def __init__(self, config: Configuration):
        self.config = config
        self.extractor = PDFExtractor()
        self.chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            min_chunk_length=config.MIN_CHUNK_LENGTH,
        )
        self.embedding_service = EmbeddingService(config.EMBEDDING_MODEL_NAME)
        self.vector_store = VectorStore(config.PERSIST_DIRECTORY, config.COLLECTION_NAME)
        self.qa_service = QAService(config.QA_MODEL_NAME, config.TEXT2TEXT_MODEL_NAME)

    def add_document(self, pdf_path: str):
        text = self.extractor.extract_text(pdf_path)
        if not text:
            logging.error(f"Failed to extract text from {pdf_path}. Skipping document.")
            return
        chunks = self.chunker.chunk_text(text)
        embeddings = self.embedding_service.embed(chunks)
        self.vector_store.add_chunks(chunks, embeddings, source=os.path.basename(pdf_path))

    def save_all_chunks_to_file(self, output_file: str):
        documents, metadatas = self.vector_store.get_all_chunks()
        with open(output_file, "w", encoding="utf-8") as f:
            for i, doc in enumerate(documents):
                meta = metadatas[i] if i < len(metadatas) else {}
                source = meta.get("source", "unknown source")
                f.write(f"Chunk {i+1} (Source: {source}):\n{doc}\n{'-'*60}\n")
        logging.info(f"Saved {len(documents)} chunks to '{output_file}'")

    def query(self, query_text: str) -> List[Tuple[str, dict, float]]:
        query_embedding = self.embedding_service.model.encode([query_text])[0]
        results = self.vector_store.query(query_embedding.tolist(), self.config.TOP_K)

        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        logging.info(f"Query distances received: {distances}")

        filtered_results = []
        for doc, meta, dist in zip(docs, metadatas, distances):
            if dist <= self.config.SIMILARITY_THRESHOLD:
                filtered_results.append((doc, meta, dist))
                logging.info(f"Retrieved chunk from {meta.get('source', 'unknown')} with distance {dist:.4f}")
            else:
                logging.debug(f"Filtered out chunk with distance {dist:.4f}")

        if not filtered_results:
            logging.info("No relevant documents found above similarity threshold.")
        return filtered_results

    def generate_answer(self, matched_chunks: List[Tuple[str, dict, float]], question: str) -> str:
        if not matched_chunks:
            return "I don't know."

        extracted_answers = []
        seen_answers = set()
        for chunk, meta, _ in matched_chunks[:self.config.TOP_K]:
            answer, score = self.qa_service.answer_question(question, chunk)
            answer_lower = answer.lower()
            if (
                answer and
                answer_lower not in {"i don't know.", "no", "unknown", ""} and
                score >= self.config.QA_SCORE_THRESHOLD and
                answer not in seen_answers
            ):
                extracted_answers.append(f"{answer} (Source: {meta.get('source','unknown')})")
                seen_answers.add(answer)
                logging.info(f"Accepted answer (score {score:.4f}): {answer}")
            else:
                logging.info(f"Discarded low-confidence or empty answer (score {score:.4f}): {answer}")

        if not extracted_answers:
            return "I don't know."

        return self.qa_service.synthesize_answers(extracted_answers, question)


def main():
    config = Configuration()
    rag_system = RAGSystem(config)

    pdf_files = [
        "/home/nineleaps/Downloads/extracting-value-from-ai-in-banking-rewiring-the-enterprise.pdf",
        "/home/nineleaps/Downloads/RAG_practice_database.pdf",
        "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf"
    ]

    for pdf_path in pdf_files:
        logging.info(f"Adding document {pdf_path} to database...")
        rag_system.add_document(pdf_path)

    logging.info("All PDFs indexed. Saving chunks to file...")
    rag_system.save_all_chunks_to_file(output_file="all_saved_chunks.txt")

    logging.info("\nReady for querying. Enter 'exit' to quit.")
    while True:
        user_query = input("Enter your question: ").strip()
        if user_query.lower() == 'exit':
            break
        if not user_query:
            logging.info("Please enter a non-empty question or type 'exit' to quit.")
            continue
        matched_chunks = rag_system.query(user_query)
        answer = rag_system.generate_answer(matched_chunks, user_query)
        print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
