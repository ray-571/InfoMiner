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

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/InfoMiner.git
cd InfoMiner
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows:**
```powershell
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```
Configure your Groq API key, then start the application:
### 5. Run the Application

```bash
uvicorn main:app --reload --port 8001
```

Open `http://127.0.0.1:8001` in your browser.
---

**InfoMiner — Upload. Discover. Connect. Understand.**
