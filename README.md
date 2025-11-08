# RAG-Driven Conversational System for Document Understanding

This project is a **Retrieval-Augmented Generation (RAG) chatbot** built to answer questions over a private knowledge base of documents. By combining a **vector database** with a **large language model (LLM)**, the system delivers context-aware, accurate, and up-to-date responses.

---

## 📖 Overview

Traditional LLMs are trained on static data and often suffer from two issues:
- **Hallucination**: generating unsupported or incorrect answers.  
- **Staleness**: providing outdated information.  

This RAG system overcomes these limitations by **grounding responses directly in your documents**.  

### 🔄 System Pipeline
1. **Retrieval** → The user’s query is embedded and searched against a **vector database** to retrieve the most relevant document chunks.  
2. **Augmentation** → The retrieved chunks are appended to the query, creating a **rich, context-aware prompt**.  
3. **Generation** → The augmented prompt is sent to the LLM, which generates a **fact-grounded and accurate answer**.  

---

## ✨ Key Features

- **Intelligent Document Ingestion**  
  Efficiently processes unstructured documents and prepares them for semantic search.  

- **Customizable Chunking Strategy**  
  The `chunking_strategy.py` module lets you control how documents are split into **meaningful, searchable chunks**. Optimized chunking improves retrieval accuracy.  

- **Semantic Search with Pinecone**  
  Performs **meaning-based retrieval** using Pinecone, ensuring results go beyond simple keyword matching.  

- **Conversational Interface**  
  The `query.py` script provides a **chatbot-style interaction**, allowing users to ask follow-up questions in a continuous session.  

- **Built-in Performance Metrics**  
  The system logs **retrieval time** and **generation time**, giving clear insights into efficiency and helping identify bottlenecks.  

---

```
Project Structure
.
├── .env                  # Environment variables for API keys
├── main.py               # Main script for document ingestion and indexing
├── query.py              # The chatbot's conversational interface
├── chunking_strategy.py  # Defines the custom document chunking logic
├── upsert_chunks.py      # Utility for uploading chunks to Pinecone
├── documents/            # Directory to store all your text documents
│   ├── category_1/
│   │   └── document_a.txt
│   └── category_2/
│       └── document_b.txt
└── requirements.txt      # Project dependencies

```


### 🔄 System PipelineGetting Started
## Prerequisites

```
Python 3.9+
A Pinecone API key and an active Pinecone index.
A Google Gemini API key.
```

### Setup
## Clone the repository:

```bash
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/kushwanth-masupalli/QueryVault)
cd QueryVault
```

### Install dependencies:

```Bash
pip install -r requirements.txt
```

### Set up environment variables:
Create a .env file in the project's root directory and add your API keys:

```
 GOOGLE_API="YOUR_GOOGLE_GEMINI_API_KEY"
PINECONE_API="YOUR_PINECONE_API_KEY"
INDEX_HOST="YOUR_PINECONE_INDEX_HOST"
```
### Usage
## 1. Index Your Documents
Place your .txt files in the documents folder, organized by category. The main.py script will automatically traverse this directory. Run the script to process and index them:

```bash
python main.py
```
This will create vector embeddings and store them in your Pinecone index.

## 2. Start the Chatbot
After the documents are indexed, run the query.py script to launch the conversational interface.
```bash
python query.py
```
The chatbot will prompt you to enter a question. To exit, simply type exit or quit.
