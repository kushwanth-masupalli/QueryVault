
from pinecone import Pinecone
def upsert_chunks_to_pinecone(chunks, index_host, namespace="default"):
    """
    Upserts chunks into Pinecone with the minimal schema.
    """
    pc = Pinecone(api_key="pcsk_7WZPgu_N668zCwfYQGiEUKggJppRKuwMMo8FYBKu7xcSFqcWFd5L8vgTc69ap5hYSUynkS")
    index = pc.Index(host=index_host)

    index.upsert_records(
        namespace=namespace,
        records=chunks
    )

    print(f"[INFO] Upserted {len(chunks)} chunks into Pinecone index at {index_host}.")