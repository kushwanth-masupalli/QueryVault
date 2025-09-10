# query_pinecone.py

from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# ---------------------------
# Configuration
# ---------------------------
API_KEY = "pcsk_7WZPgu_N668zCwfYQGiEUKggJppRKuwMMo8FYBKu7xcSFqcWFd5L8vgTc69ap5hYSUynkS"
ENV = "us-east1-gcp"  # adjust for your Pinecone environment
INDEX_NAME = "maindb"
TOP_K = 5

# ---------------------------
# Initialize Pinecone client
# ---------------------------
pc = Pinecone(api_key=API_KEY)

# Get index
if INDEX_NAME not in [i["name"] for i in pc.list_indexes()]:
    raise ValueError(f"Index '{INDEX_NAME}' does not exist. Please create it first.")

index = pc.Index(INDEX_NAME)

# ---------------------------
# Load embedding model
# ---------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------------------
# Query function
# ---------------------------
def query_text(query, top_k=TOP_K):
    query_vector = model.encode(query).tolist()

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )

    print(f"\nQuery: {query}\n")
    for i, match in enumerate(results.get("matches", [])):
        print(f"--- Result {i+1} ---")
        print(f"Score: {match['score']:.4f}")
        metadata = match.get("metadata", {})
        print(f"Sector: {metadata.get('sector', 'N/A')}")
        print(f"Section: {metadata.get('section', 'N/A')}")
        print(f"Type: {metadata.get('type', 'N/A')}")
        print(f"Chunk ID: {metadata.get('chunk_id', 'N/A')}")
        # If text is stored in metadata, print it
        if "text" in metadata:
            print("Text:", metadata["text"])
        print("-" * 50)


# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    query = input("Enter your query: ")
    query_text(query)
