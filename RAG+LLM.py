import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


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
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i+1} preview:\n{chunk[:500]}")
    return chunks


def embed_chunks(chunks):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(chunks, show_progress_bar=True)
    print(f"Generated {len(embeddings)} embeddings, each of dimension {len(embeddings[0])}")
    return embeddings


def store_vectors_in_chroma(chunks, embeddings, collection_name="pdf_chunks"):
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    collections = client.list_collections()
    collection_names = [c.name for c in collections]
    if collection_name in collection_names:
        collection = client.get_collection(collection_name)
    else:
        collection = client.create_collection(name=collection_name)
    metadatas = [{"chunk_id": str(i)} for i in range(len(chunks))]
    ids = [str(i) for i in range(len(chunks))]
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )
    print(f"Inserted {len(chunks)} vectors into Chroma collection '{collection_name}'")


def query_chroma(query, collection_name="pdf_chunks", top_k=5):
    client = chromadb.Client(Settings(persist_directory="./chroma_persist"))
    collection = client.get_collection(collection_name)
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_embedding = model.encode([query])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    docs = results['documents'][0]
    distances = results['distances'][0]
    print(f"\nTop {top_k} relevant chunks for the query: '{query}'\n")
    for i, (doc, dist) in enumerate(zip(docs, distances)):
        print(f"Result {i+1}, Distance: {dist:.4f}\n{doc}\n{'='*60}\n")
    return docs


def generate_answer_with_cpu_model(chunks, user_query):
    model_name = "distilgpt2"  # Use a CPU friendly model

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()

    top_chunk = chunks[0]
    prompt = (
    f"Context:\n{top_chunk}\n\n"
    f"Question: {user_query}\n"
    "Instructions: Using ONLY the information in the context above, answer the question concisely. "
    "If the answer cannot be found in the context, respond exactly with \"I don't know.\" "
    "Do not provide any information not present in the context.\n"
    "Answer:"
)




    max_length = 1024
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.2,
            do_sample=True,
            repetition_penalty=2.0,
            top_p=0.8,
            eos_token_id=tokenizer.eos_token_id,
        )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = answer[len(prompt):].strip()

    # Post-processing fallback: Return I don't know if output seems empty or off
    if len(answer) < 5 or answer.lower() in ["", "no", "none", "i don't know"]:
        answer = "I don't know."

    return answer


if __name__ == "__main__":
    pdf_file = "/home/nineleaps/Downloads/extracting-value-from-ai-in-banking-rewiring-the-enterprise.pdf"
    output_file = "extracted_text.txt"
    extracted_text = extract_text_to_file(pdf_file, output_file)
    if extracted_text:
        chunks = chunk_text(extracted_text)
        embeddings = embed_chunks(chunks)
        store_vectors_in_chroma(chunks, embeddings)

        user_query = "What are the roles of AI orchestrators and AI agents in banking workflows?"
        top_docs = query_chroma(user_query)
        answer = generate_answer_with_cpu_model(top_docs, user_query)
        print("Generated answer:\n", answer)
