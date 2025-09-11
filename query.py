import google.generativeai as genai
from pinecone import Pinecone
import time

genai.configure(api_key="AIzaSyAYvtwwXMXAPPuGjhNNniIaVUiXPHFJxTs")


pc = Pinecone(api_key="pcsk_7WZPgu_N668zCwfYQGiEUKggJppRKuwMMo8FYBKu7xcSFqcWFd5L8vgTc69ap5hYSUynkS")
index = pc.Index("queryvault")

query_text = "what are the document required for homeloan"

start_time_retrieval = time.perf_counter()

search_response = index.search_records(
    namespace="financial_docs",
    query={
        "inputs": {"text": query_text},
        "top_k": 3
    },
    fields=["category", "text"],
)

end_time_retrieval = time.perf_counter()
retrieval_time = end_time_retrieval - start_time_retrieval


collected_text = ""
if search_response and search_response['result']['hits']:
    for hit in search_response['result']['hits']:
        collected_text += hit['fields']['text'] + "\n\n"
        print(collected_text)
else:
    print("No relevant documents found.")

prompt = f"Based on the following documents:\n{collected_text}\nAnswer the question: {query_text}?  Use plain, human-readable text only.dont give anything extra"


start_time_llm = time.perf_counter()

model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content(prompt)

end_time_llm = time.perf_counter()
llm_generation_time = end_time_llm - start_time_llm


print(f"Time for vector database retrieval: {retrieval_time:.4f} seconds")
print(f"Time for LLM answer generation: {llm_generation_time:.4f} seconds")
print("\nGenerated answer:\n")
print(response.text)