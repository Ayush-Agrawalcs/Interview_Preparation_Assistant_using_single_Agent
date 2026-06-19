import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FOLDER = BASE_DIR / "data"
DB_PATH = BASE_DIR / "vectordb"


embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Purana collection delete karo
try:
    client.delete_collection("placement_kb")
except:
    pass

collection = client.get_or_create_collection(
    name="placement_kb"
)

def chunk_text(text, chunk_size=300):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])

    return chunks

doc_id = 0

for root, _, files in os.walk(DATA_FOLDER):
    for file in files:
        if not file.endswith(".txt"):
            continue
        file_path = os.path.join(root, file)
        with open(file_path,"r",encoding="utf-8") as f:

            text = f.read()
        chunks = chunk_text(text)
        for chunk in chunks:
            embedding = embedding_model.encode(chunk).tolist()

            collection.add(
                ids=[str(doc_id)],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[
                    {
                        "subject": os.path.basename(root),
                        "file": file
                    }
                ]
            )
            doc_id += 1
        print(f"Stored: {file} | Chunks: {len(chunks)}")

print(f"\nSuccessfully stored {doc_id} chunks")