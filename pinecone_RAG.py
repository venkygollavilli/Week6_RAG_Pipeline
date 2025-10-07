import os
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from transformers import pipeline



# Pinecone Initialization
api_key = "pcsk_7C7zkr_5Tc2HMNUcvVMFSTpeuzoFvNP8zxrnoQoiiX2zYP8LmkN8PrSwvErZSwCNvYVTyW"  # <-- Replace with your Pinecone API key
region = "us-east-1"  
index_name = "pdf-chunks-index"
pc = Pinecone(api_key=api_key)
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,  # MiniLM-L6-v2 output dim is 384
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=region)
    )
index = pc.Index(index_name)

# Model Initialization 
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2", device=-1)
text2text_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)

# PDF Extraction 
def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF and returns it as a string."""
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
        print(f"Error extracting text: {e}")
        return None

# Text Chunking
def chunk_text(text, chunk_size=1500, chunk_overlap=600):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(text)
    print(f"Total chunks created: {len(chunks)}")
    return chunks

# Embedding Generation 
def embed_chunks(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks, show_progress_bar=True)
    print(f"Generated {len(embeddings)} embeddings")
    return embeddings

# Pinecone Indexing 
def add_document_to_pinecone(pdf_path, index_name="pdf-chunks-index"):
    extracted_text = extract_text_from_pdf(pdf_path)
    if not extracted_text:
        print(f"Failed to extract text from {pdf_path}")
        return
    chunks = chunk_text(extracted_text)
    embeddings = embed_chunks(chunks)
    ids = [f"{os.path.basename(pdf_path)}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": os.path.basename(pdf_path), "chunk_id": str(i), "chunk_text": chunk} for i, chunk in enumerate(chunks)]
    vectors = list(zip(ids, embeddings.tolist(), metadatas))
    index = pc.Index(index_name)
    index.upsert(vectors=vectors)
    print(f"Added {len(chunks)} chunks from '{pdf_path}' to Pinecone index '{index_name}'")

# Save Chunks to File (for inspection/debug)
def save_chunks_to_file(index_name="pdf-chunks-index", output_file="all_chunks.txt"):
    # Pinecone does not support exporting all vectors directly in free tier
    print("Chunks are stored in Pinecone remote DB; full export requires batch query or metadata tracking.")
    print("This function can be implemented by keeping track of your added chunks in a separate file or DB.")

# Pinecone Query 
def query_pinecone(query, index_name="pdf-chunks-index", top_k=30, score_threshold=0.75):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode([query])[0]
    index = pc.Index(index_name)
    # Lowered score threshold for better recall
    score_threshold = 0.2
    results = index.query(vector=query_embedding.tolist(), top_k=top_k, include_metadata=True)
    filtered = []
    for match in results['matches']:
        if match['score'] >= score_threshold:
            meta = match.get('metadata', {})
            filtered.append((meta, meta, match['score']))
            print(f"Retrieved chunk from {meta.get('source','unknown')} with score {match['score']:.4f}")
    if not filtered:
        print("No relevant documents found matching threshold.")
    return filtered

# RAG Answer Generation 
def generate_hybrid_answer(chunks_meta, question):
    if not chunks_meta:
        return "I don't know."
    extracted_answers = []
    for meta, _, _ in chunks_meta[:30]:
        # Assuming 'chunk_text' in meta if stored as metadata; otherwise adjust logic
        chunk = meta.get('chunk_text', '')
        if not chunk:
            continue
        qa_input = {"question": question, "context": chunk}
        output = qa_pipeline(qa_input)
        answer = output.get("answer", "").strip()
        score = output.get("score", 0)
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

# Main CLI Application
if __name__ == "__main__":
    pdf_files = [
        "/home/nineleaps/Downloads/extracting-value-from-ai-in-banking-rewiring-the-enterprise.pdf",
        "/home/nineleaps/Downloads/RAG_practice_database.pdf",
        "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf"
    ]
    for pdf_path in pdf_files:
        print(f"Adding document {pdf_path} to database...")
        add_document_to_pinecone(pdf_path)

    print("\nReady for querying. Enter 'exit' to quit.")
    while True:
        user_query = input("Enter your question: ").strip()
        if user_query.lower() == 'exit':
            break
        if not user_query:
            print("Please enter a non-empty question or type 'exit' to quit.")
            continue
        chunks_meta = query_pinecone(user_query, top_k=30, score_threshold=0.75)
        answer = generate_hybrid_answer(chunks_meta, user_query)
        print(f"Answer: {answer}")
