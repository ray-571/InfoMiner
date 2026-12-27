# InfoMiner
### AI-Powered Knowledge Discovery & Research Platform

InfoMiner is an AI-powered document intelligence platform that helps users explore, analyze, summarize, and discover knowledge from documents and academic research papers using Retrieval-Augmented Generation (RAG) and semantic search.

## Features

- **Document Management:** Upload, organize, and manage documents.
- **Content Summarization:** Generate customizable summaries with different word limits, styles, and formats.
- **Document Analysis:** Retrieve relevant information and ask context-based questions.
- **Document Comparison:** Compare multiple documents and identify similarities and differences.
- **Similarity Explorer:** Discover and save related academic research papers.
- **Research Analytics:** Explore emerging topics, popular research areas, and fast-growing research topics.
- **Authentication:** User registration, login, and temporary guest access.

## Tech Stack

- **Backend:** Python, FastAPI
- **Frontend:** HTML, CSS, JavaScript
- **Database:** SQLite
- **Vector Database:** ChromaDB
- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)
- **Reranking:** Cross-Encoder (`ms-marco-TinyBERT-L-2-v2`)
- **AI Integration:** Groq API
- **Research APIs:** OpenAlex, Crossref

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/InfoMiner.git
cd InfoMiner

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

Configure your Groq API key, then start the application:

```bash
uvicorn main:app --reload --port 8001
```

Open `http://127.0.0.1:8001` in your browser.

---

**InfoMiner — Upload. Discover. Connect. Understand.**
