import os
from chunking_strategy import make_chunks
from upsert_chunks import upsert_chunks_to_pinecone

def traverse_documents(root_dir):
    """
    Traverse all documents in the directory and return a combined list of chunks.
    """
    all_chunks = []

    for sector in os.listdir(root_dir):
        sector_path = os.path.join(root_dir, sector)
        if not os.path.isdir(sector_path):
            continue

        for fname in os.listdir(sector_path):
            fpath = os.path.join(sector_path, fname)
            if not os.path.isfile(fpath) or not fname.endswith(".txt"):
                continue

            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()

                # Remove .txt extension for document_type
                doc_type = os.path.splitext(fname)[0]

                # Create chunks in required schema
                chunks = make_chunks(text, sector=sector, doc_type=doc_type)

                if not chunks:
                    print(f"[INFO] No chunks created for {fname}")
                    continue

                # Debug print
                for i, chunk in enumerate(chunks, start=1):
                    print(f"\n--- Chunk {i} ---")
                    print(f"_id           : {chunk['_id']}")
                    print(f"Category      : {chunk['category']}")
                    print(f"Document Type : {chunk['document_type']}")
                    print("Text:")
                    print(chunk['text'])
                    print("-" * 60)

                # Add to global list
                all_chunks.extend(chunks)

            except Exception as e:
                print(f"[ERROR] Failed to process {fpath}: {e}")

    return all_chunks


if __name__ == "__main__":
    root_dir = "documents"
    index_host = "https://queryvault-u28bhot.svc.aped-4627-b74a.pinecone.io"

    if not os.path.exists(root_dir):
        print(f"[ERROR] Directory '{root_dir}' not found.")
    else:
        all_chunks = traverse_documents(root_dir)

        if all_chunks:
            upsert_chunks_to_pinecone(all_chunks, index_host=index_host, namespace="financial_docs")
            print(f"[INFO] Uploaded {len(all_chunks)} chunks in one batch 🚀")
        else:
            print("[INFO] No chunks to upload.")
