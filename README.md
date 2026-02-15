# Context-Aware Question Answering using RAG

A Retrieval-Augmented Generation (RAG) system that answers user questions by retrieving relevant information from external knowledge sources and augmenting LLM responses.

## 🚀 Features
✔ Document ingestion (PDF, TXT)  
✔ Intelligent text chunking  
✔ OpenAI embeddings  
✔ Chroma vector database  
✔ Similarity search  
✔ Source-grounded answers  
✔ Reduced hallucinations  

## 🧠 Architecture
Documents → Chunk → Embed → Store  
Query → Retrieve → LLM → Answer

## 🛠 Tech Stack
Python, LangChain, OpenAI, ChromaDB

## 📥 Setup

```bash
pip install -r requirements.txt
