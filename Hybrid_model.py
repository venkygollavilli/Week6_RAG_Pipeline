import os
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from transformers import pipeline

# REVIEW COMMENT: These model initializations should be moved inside functions or use lazy loading
# Loading these heavy models at module level can cause issues with memory and import times
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2", device=-1)
text2text_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)

def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF and returns it as a string."""
    # REVIEW COMMENT: PDF text extraction is fragile - PyPDF2 doesn't handle all PDFs well
    # Also, use proper logging instead of print statements
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        print(f"Extracted text from {pdf_path}")
        return text
    except Exception as e:
        # REVIEW COMMENT: Better error handling needed - this should log the error properly
        # and potentially try alternative extraction methods
        print(f"Error extracting text: {e}")
        return None

def chunk_text(text, chunk_size=1500, chunk_overlap=600):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)
    
    # REVIEW COMMENT: Filter out empty or very short chunks that don't add value
    # Small chunks (< 50-80 characters) waste storage and processing time
    # Consider: chunks = [chunk for chunk in chunks if len(chunk.strip()) >= 80]
    
    print(f"Total chunks created: {len(chunks)}")
    return chunks

def embed_chunks(chunks):
    # REVIEW COMMENT: Model is being reloaded every time this function is called
    # This is inefficient - should initialize once and reuse the model instance
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks, show_progress_bar=True)
    print(f"Generated {len(embeddings)} embeddings")
    return embeddings

def add_document_to_chromadb(pdf_path, collection_name="pdf_chunks"):
    extracted_text = extract_text_from_pdf(pdf_path)
    if not extracted_text:
        print(f"Failed to extract text from {pdf_path}")
        return
    chunks = chunk_text(extracted_text)
    embeddings = embed_chunks(chunks)
    
    # REVIEW COMMENT: Creating new client instance each time is inefficient
    # Should initialize client once and reuse it
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)
    existing_ids = collection.get()["ids"]
    start_idx = len(existing_ids)
    
    # REVIEW COMMENT: ID generation is fragile - can cause duplicates if chunks are deleted
    # or if multiple scripts run concurrently. Use UUID instead: import uuid; ids = [uuid.uuid4().hex for _ in chunks]
    ids = [str(start_idx + i) for i in range(len(chunks))]
    
    # REVIEW COMMENT: Missing useful metadata like page numbers or text positions
    # Consider adding page_number, char_start, char_end for better traceability
    metadatas = [{"chunk_id": str(start_idx + i), "source": os.path.basename(pdf_path)} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings.tolist(), metadatas=metadatas)
    # REVIEW COMMENT: Replace print statements with proper logging
    # Use Python's logging module for better control over log levels and formatting
    print("Chunks added to collection. Checking if persist directory exists...")
    print("Persist directory absolute path:", os.path.abspath("./chroma_persist"))
    print("Directory exists?", os.path.isdir("./chroma_persist"))
    
    # REVIEW COMMENT: Verify that embeddings are stored in correct format (float32)
    # and that persistence is working correctly
    print(f"Added {len(chunks)} chunks from '{pdf_path}' to collection '{collection_name}'")

def save_chunks_to_file(collection_name="pdf_chunks", output_file="all_chunks.txt"):
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    collection = client.get_collection(collection_name)
    all_chunks = collection.get()
    documents = all_chunks.get("documents", [])
    metadatas = all_chunks.get("metadatas", [])
    with open(output_file, "w", encoding="utf-8") as f:
        for i, doc in enumerate(documents):
            meta = metadatas[i] if i < len(metadatas) else {}
            source = meta.get("source", "unknown source")
            f.write(f"Chunk {i+1} (Source: {source}):\n{doc}\n{'-'*60}\n")
    print(f"Saved {len(documents)} chunks to '{output_file}'")

def query_chroma(query, collection_name="pdf_chunks", top_k=30, threshold=0.98):
    # REVIEW COMMENT: Creating client and model instances repeatedly is inefficient
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    collection = client.get_collection(collection_name)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode([query])[0]
    results = collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)
    docs = results['documents'][0]
    metadatas = results.get('metadatas', [[]])[0]
    distances = results['distances'][0]
    filtered = []
    for doc, meta, dist in zip(docs, metadatas, distances):
        # REVIEW COMMENT: CRITICAL - Similarity threshold logic is incorrect!
        # Using dist < 0.98 doesn't make sense because:
        # 1. Distance values represent how far apart embeddings are (lower = more similar)
        # 2. 0.98 is very high for most distance metrics
        # For cosine distance, use something like 0.3, or switch to similarity and use > 0.75
        if dist < threshold:
            filtered.append((doc, meta, dist))
            print(f"Retrieved chunk from {meta.get('source','unknown')} with distance {dist:.4f}")
            print(f"Chunk content preview: {doc[:300]}...\n")
    if not filtered:
        print("No relevant documents found above threshold.")
        return []
    return filtered

def generate_hybrid_answer(chunks_meta, question):
    if not chunks_meta:
        return "I don't know."
    extracted_answers = []
    for chunk, meta, _ in chunks_meta[:30]:
        qa_input = {"question": question, "context": chunk}
        output = qa_pipeline(qa_input)
        answer = output.get("answer", "").strip()
        score = output.get("score", 0)
        
        # REVIEW COMMENT: QA answer filtering threshold of 0.01 is too lenient
        # This will accept a lot of low-quality answers. Raise to 0.2 or 0.25
        # Also consider filtering duplicate answers and expanding the meaningless answer list
        if answer and answer.lower() not in {"i don't know.", "no", "unknown", ""} and score > 0.01:
            extracted_answers.append(f"{answer} (Source: {meta.get('source','unknown')})")
            print(f"Accepted answer (score {score:.4f}): {answer}")
        else:
            print(f"Discarded low-confidence or empty answer (score {score:.4f}): {answer}")
    if not extracted_answers:
        return "I don't know."
    combined_text = " ".join(extracted_answers)
    prompt = (
        f"You are an expert assistant. Based on the following extracted answers, "
        f"compose a detailed, clear, and comprehensive explanation responding to: {question}\n\n"
        f"Extracted answers:\n{combined_text}\n\n"
        f"Use complete sentences and avoid repetition."
    )
    
    # REVIEW COMMENT: Text generation uses randomness (do_sample=True, temperature=0.4)
    # This makes answers inconsistent across runs. If you want deterministic results,
    # set do_sample=False, or make the randomness choice explicit and documented
    synth_output = text2text_pipeline(
        prompt,
        max_new_tokens=400,
        do_sample=True,
        temperature=0.4,
        no_repeat_ngram_size=3,
        top_p=0.9
    )
    final_answer = synth_output[0]["generated_text"].strip()
    if not final_answer:
        return "I don't know."
    return final_answer

if __name__ == "__main__":
    pdf_files = [
        "/home/nineleaps/Downloads/extracting-value-from-ai-in-banking-rewiring-the-enterprise.pdf",
        "/home/nineleaps/Downloads/RAG_practice_database.pdf",
        "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf"
    ]
    for pdf_path in pdf_files:
        print(f"Adding document {pdf_path} to database...")
        add_document_to_chromadb(pdf_path)

    print("All PDFs indexed. Saving chunks to file...")
    save_chunks_to_file(collection_name="pdf_chunks", output_file="all_saved_chunks.txt")

    # REVIEW COMMENT: Command-line interface is clunky - asking for input twice
    # The code asks once here and then again in the loop. Better to have a single
    # clean loop that asks for questions and handles 'exit' properly
    print("\nReady for querying. Enter 'exit' to quit.")
    Question = input("\nEnter a question: ").strip()
   
    for query in [Question]:
        chunks_meta = query_chroma(query, top_k=30, threshold=0.98)
        answer = generate_hybrid_answer(chunks_meta, query)
        print(f"\nQuestion: {query}\nAnswer: {answer}\n")

    while True:
        user_query = input("Enter your question: ").strip()
        if user_query.lower() == 'exit':
            break
        if not user_query:
            print("Please enter a non-empty question or type 'exit' to quit.")
            continue
        chunks_meta = query_chroma(user_query, top_k=30, threshold=0.98)
        answer = generate_hybrid_answer(chunks_meta, user_query)
        print(f"Answer: {answer}")


"""
Use design principles.

Refactor into classes with clear responsibilities:
- PDFExtractor class (handle PDF text extraction)
- TextChunker class (handle text splitting and filtering)  
- EmbeddingService class (initialize model once, reuse)
- VectorStore class (manage Chroma operations)
- QAService class (handle Q&A pipeline)
- RAGSystem class (orchestrate everything)
- Configuration class (centralize all settings)

Research: Single Responsibility Principle, Dependency Injection, Factory Pattern
"""