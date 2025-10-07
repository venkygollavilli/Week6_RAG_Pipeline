import os
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from transformers import pipeline

def extract_text_to_file(pdf_path, output_txt_path):
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        with open(output_txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Extracted text saved to {output_txt_path}")
        return text
    except Exception as e:
        print(f"Error extracting text: {e}")
        return None

def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_text(text)
    print(f"Total chunks created: {len(chunks)}")
    return chunks

def embed_chunks(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks, show_progress_bar=True)
    print(f"Generated {len(embeddings)} embeddings")
    return embeddings

def add_document_to_chromadb(pdf_path, collection_name="pdf_chunks"):
    output_txt_path = "tmp_extracted_text.txt"
    extracted_text = extract_text_to_file(pdf_path, output_txt_path)
    if not extracted_text:
        print(f"Failed to extract text from {pdf_path}")
        return

    chunks = chunk_text(extracted_text)
    embeddings = embed_chunks(chunks)

    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(name=collection_name)

    existing_ids = collection.get()["ids"]
    start_idx = len(existing_ids)
    ids = [str(start_idx + i) for i in range(len(chunks))]
    metadatas = [{"chunk_id": str(start_idx + i), "source": os.path.basename(pdf_path)} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )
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
            f.write(f"Chunk {i+1} (Source: {source}):\n{doc}\n{'-'*60}\n\n")
    print(f"Saved {len(documents)} chunks to '{output_file}'")

def query_chroma(query, collection_name="pdf_chunks", top_k=8, threshold=0.8):
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    collection = client.get_collection(collection_name)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode([query])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    docs = results['documents'][0]
    distances = results['distances'][0]

    filtered_docs = []
    for doc, dist in zip(docs, distances):
        if dist < threshold:
            filtered_docs.append(doc)

    if not filtered_docs:
        print("No relevant documents found above threshold.")
        return []

    print(f"Retrieved {len(filtered_docs)} chunks for query: '{query}'")
    for i, chunk in enumerate(filtered_docs[:3]):
        print(f"Chunk {i + 1} preview:\n{chunk[:300]}...\n")
    return filtered_docs

def generate_answer_with_flan_t5(chunks, question):
    if not chunks:
        return "I don't know."
    qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)
    combined_context = " ".join(chunks[:3])  # use top 3 chunks for synthesis
    prompt = f"Context: {combined_context}\nQuestion: {question}\nAnswer concisely based on the context. If unknown, say 'I don't know.'"
    output = qa_pipeline(prompt, max_length=200, do_sample=False)
    answer = output[0]["generated_text"].strip()
    if answer.lower() in {"i don't know.", "unknown", "no"}:
        return "I don't know."
    return answer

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
    save_chunks_to_file(output_file="all_saved_chunks.txt")

    print("Ready for querying. Enter 'exit' to quit.")
    while True:
        user_query = input("Enter your question: ").strip()
        if user_query.lower() == 'exit':
            break
        top_chunks = query_chroma(user_query, top_k=8, threshold=0.8)
        answer = generate_answer_with_flan_t5(top_chunks, user_query)
        print(f"Answer: {answer}")

#Hybrid RAG....
# import os
# import PyPDF2
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from sentence_transformers import SentenceTransformer
# import chromadb
# from chromadb.config import Settings
# from transformers import pipeline

# # Initialize models once for speed
# qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2", device=-1)
# text2text_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)

# def extract_text_to_file(pdf_path, output_txt_path):
#     try:
#         with open(pdf_path, 'rb') as file:
#             reader = PyPDF2.PdfReader(file)
#             text = ""
#             for page in reader.pages:
#                 page_text = page.extract_text()
#                 if page_text:
#                     text += page_text + "\n"
#         with open(output_txt_path, "w", encoding="utf-8") as f:
#             f.write(text)
#         print(f"Extracted text saved to {output_txt_path}")
#         return text
#     except Exception as e:
#         print(f"Error extracting text: {e}")
#         return None

# def chunk_text(text, chunk_size=1500, chunk_overlap=600):
#     splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
#     chunks = splitter.split_text(text)
#     print(f"Total chunks created: {len(chunks)}")
#     return chunks

# def embed_chunks(chunks):
#     model = SentenceTransformer('all-MiniLM-L6-v2')
#     embeddings = model.encode(chunks, show_progress_bar=True)
#     print(f"Generated {len(embeddings)} embeddings")
#     return embeddings

# def add_document_to_chromadb(pdf_path, collection_name="pdf_chunks"):
#     output_txt_path = "tmp_extracted_text.txt"
#     extracted_text = extract_text_to_file(pdf_path, output_txt_path)
#     if not extracted_text:
#         print(f"Failed to extract text from {pdf_path}")
#         return
#     chunks = chunk_text(extracted_text)
#     embeddings = embed_chunks(chunks)
#     client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
#     try:
#         collection = client.get_collection(collection_name)
#     except Exception:
#         collection = client.create_collection(name=collection_name)
#     existing_ids = collection.get()["ids"]
#     start_idx = len(existing_ids)
#     ids = [str(start_idx + i) for i in range(len(chunks))]
#     metadatas = [{"chunk_id": str(start_idx + i), "source": os.path.basename(pdf_path)} for i in range(len(chunks))]
#     collection.add(ids=ids, documents=chunks, embeddings=embeddings.tolist(), metadatas=metadatas)
#     print(f"Added {len(chunks)} chunks from '{pdf_path}' to collection '{collection_name}'")

# def save_chunks_to_file(collection_name="pdf_chunks", output_file="all_chunks.txt"):
#     client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
#     collection = client.get_collection(collection_name)
#     all_chunks = collection.get()
#     documents = all_chunks.get("documents", [])
#     metadatas = all_chunks.get("metadatas", [])
#     with open(output_file, "w", encoding="utf-8") as f:
#         for i, doc in enumerate(documents):
#             meta = metadatas[i] if i < len(metadatas) else {}
#             source = meta.get("source", "unknown source")
#             f.write(f"Chunk {i+1} (Source: {source}):\n{doc}\n{'-'*60}\n\n")
#     print(f"Saved {len(documents)} chunks to '{output_file}'")

# def query_chroma(query, collection_name="pdf_chunks", top_k=30, threshold=0.98):
#     client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
#     collection = client.get_collection(collection_name)
#     model = SentenceTransformer('all-MiniLM-L6-v2')
#     query_embedding = model.encode([query])[0]
#     results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
#     docs = results['documents'][0]
#     metadatas = results.get('metadatas', [[]])[0]
#     distances = results['distances'][0]
#     filtered = []
#     for doc, meta, dist in zip(docs, metadatas, distances):
#         if dist < threshold:
#             filtered.append((doc, meta, dist))
#             print(f"Retrieved chunk from {meta.get('source','unknown')} with distance {dist:.4f}")
#             print(f"Chunk content preview: {doc[:300]}...\n")
#     if not filtered:
#         print("No relevant documents found above threshold.")
#         return []
#     return filtered

# def generate_hybrid_answer_with_sources(chunks_meta, question):
#     if not chunks_meta:
#         return "I don't know."
#     extracted_answers = []
#     for chunk, meta, _ in chunks_meta[:30]:
#         qa_input = {"question": question, "context": chunk}
#         output = qa_pipeline(qa_input)
#         answer = output.get("answer", "").strip()
#         score = output.get("score", 0)
#         if answer and answer.lower() not in {"i don't know.", "no", "unknown", ""} and score > 0.01:
#             extracted_answers.append(f"{answer} (Source: {meta.get('source','unknown')})")
#             print(f"Accepted answer (score {score:.4f}): {answer}")
#         else:
#             print(f"Discarded low-confidence or empty answer (score {score:.4f}): {answer}")
#     if not extracted_answers:
#         return "I don't know."
#     combined_text = " ".join(extracted_answers)
#     prompt = (
#         f"You are an expert assistant. Based on the following extracted answers, "
#         f"compose a detailed, clear, and comprehensive explanation responding to: {question}\n\n"
#         f"Extracted answers:\n{combined_text}\n\n"
#         f"Use complete sentences and avoid repetition."
#     )
#     synth_output = text2text_pipeline(
#         prompt,
#         max_new_tokens=400,
#         do_sample=True,
#         temperature=0.7,
#         no_repeat_ngram_size=3,
#         top_p=0.9
#     )
#     final_answer = synth_output[0]["generated_text"].strip()
#     if not final_answer:
#         return "I don't know."
#     return final_answer

# if __name__ == "__main__":
#     pdf_files = [
#         "/home/nineleaps/Downloads/extracting-value-from-ai-in-banking-rewiring-the-enterprise.pdf",
#         "/home/nineleaps/Downloads/RAG_practice_database.pdf",
#         "/home/nineleaps/Downloads/llm-ebook-part1-1.pdf"
#     ]
#     for pdf_path in pdf_files:
#         print(f"Adding document {pdf_path} to database...")
#         add_document_to_chromadb(pdf_path)

#     print("All PDFs indexed. Saving chunks to file...")
#     save_chunks_to_file(collection_name="pdf_chunks", output_file="all_saved_chunks.txt")

#     print("\nReady for querying. Enter 'exit' to quit.")
#     known_q = input("\nEnter a question that can be answered from documents: ").strip()
   
#     for query in [known_q]:
#         chunks_meta = query_chroma(query, top_k=30, threshold=0.98)
#         answer = generate_hybrid_answer_with_sources(chunks_meta, query)
#         print(f"\nQuestion: {query}\nAnswer: {answer}\n")

#     while True:
#         user_query = input("Enter your question: ").strip()
#         if user_query.lower() == 'exit':
#             break
#         chunks_meta = query_chroma(user_query, top_k=30, threshold=0.98)
#         answer = generate_hybrid_answer_with_sources(chunks_meta, user_query)
#         print(f"Answer: {answer}")
