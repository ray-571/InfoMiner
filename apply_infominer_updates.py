from pathlib import Path
import re

MAIN = Path("main.py")
if not MAIN.exists():
    raise SystemExit("main.py was not found. Run this script from the InfoMiner project root.")
source = MAIN.read_text(encoding="utf-8")

if "generate_text_summary" not in source:
    source = source.replace(
        "    generate_document_comparison\n)",
        "    generate_document_comparison,\n    generate_text_summary\n)"
    )

if "from services.intelligence_service import" not in source:
    anchor = "from services.llm_service import ("
    # Add this import after the llm_service import block.
    pattern = r"(from services\.llm_service import \([\s\S]*?\n\))"
    match = re.search(pattern, source)
    if not match:
        raise SystemExit("Could not locate the llm_service import block in main.py.")
    source = source[:match.end()] + "\n\nfrom services.intelligence_service import (\n    find_related_works,\n    get_research_analytics\n)" + source[match.end():]

# Replace the old retrieval-based summarizer request schema.
summary_model = '''class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100000)
    word_limit: int = Field(default=200, ge=25, le=5000)
    custom_word_limit: int | None = Field(default=None, ge=25, le=5000)
    summary_style: str = Field(default="Brief")
    format: str = Field(default="Paragraphs")

    @model_validator(mode="after")
    def validate_summary_options(self):
        if self.summary_style not in {"Brief", "Detailed", "Academic", "Simple"}:
            raise ValueError("Invalid summary style.")
        if self.format not in {"Paragraphs", "Bullet points"}:
            raise ValueError("Invalid summary format.")
        if self.word_limit == 500 and self.custom_word_limit is not None:
            # Custom limit is only used when the frontend selects Custom.
            return self
        return self
'''
source, n = re.subn(r"class SummarizeRequest\(BaseModel\):[\s\S]*?(?=\n\nclass DocumentAnalysisRequest)", summary_model.rstrip(), source, count=1)
if n != 1:
    raise SystemExit("Could not replace SummarizeRequest safely.")

# Replace the previous /summarize endpoint with standalone text summarization.
summary_route = '''@app.post("/summarize")
def summarize_text(request: SummarizeRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # The custom field takes precedence when supplied by the Custom UI option.
    word_limit = request.custom_word_limit or request.word_limit
    try:
        return {
            "message": "Text summarized successfully.",
            **generate_text_summary(
                text=text,
                word_limit=word_limit,
                summary_style=request.summary_style,
                output_format=request.format
            )
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"Summarization failed: {str(error)}")
'''
source, n = re.subn(r"@app\.post\(\"/summarize\"\)[\s\S]*\Z", summary_route, source, count=1)
if n != 1:
    raise SystemExit("Could not replace the existing /summarize route safely.")

# Add missing dashboard and research intelligence endpoints once.
if '@app.get("/dashboard")' not in source:
    source += '''

# --------------------------------------------------
# HOME DASHBOARD
# --------------------------------------------------

@app.get("/dashboard")
def home_dashboard():
    with get_connection() as connection:
        total = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        processed = connection.execute("SELECT COUNT(*) FROM documents WHERE processing_status = 'processed'").fetchone()[0]
        pending = connection.execute("SELECT COUNT(*) FROM documents WHERE processing_status != 'processed'").fetchone()[0]
        total_bytes = connection.execute("SELECT COALESCE(SUM(file_size), 0) FROM documents").fetchone()[0]
        recent = connection.execute("""
            SELECT id, filename, file_type, file_size, uploaded_at, processing_status
            FROM documents ORDER BY uploaded_at DESC, id DESC LIMIT 5
        """).fetchall()
    indexed_ids = set()
    try:
        from services.vector_store import get_indexed_document_ids
        indexed_ids = {str(value) for value in get_indexed_document_ids()}
    except Exception:
        pass
    return {
        "application": "InfoMiner",
        "statistics": {
            "total_documents": total,
            "processed_documents": processed,
            "pending_or_failed_documents": pending,
            "indexed_documents": len(indexed_ids),
            "storage_bytes": int(total_bytes),
            "storage_megabytes": round(total_bytes / (1024 * 1024), 2)
        },
        "recent_documents": [dict(row) for row in recent]
    }


# --------------------------------------------------
# SIMILARITY EXPLORER - EXTERNAL SCHOLARLY DISCOVERY
# --------------------------------------------------

class SimilarityExplorerRequest(BaseModel):
    document_ids: list[int] = Field(min_length=1, max_length=20)
    limit: int = Field(default=15, ge=1, le=50)

    @model_validator(mode="after")
    def validate_unique_ids(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate document IDs are not allowed.")
        return self


@app.post("/similarity-explorer")
def similarity_explorer(request: SimilarityExplorerRequest):
    try:
        validate_documents(request.document_ids)
        return find_related_works(request.document_ids, request.limit)
    except HTTPException:
        raise
    except requests.exceptions.RequestException as error:
        raise HTTPException(status_code=502, detail=f"OpenAlex request failed: {str(error)}")
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Similarity exploration failed: {str(error)}")


# --------------------------------------------------
# RESEARCH ANALYTICS
# --------------------------------------------------

class ResearchAnalyticsRequest(BaseModel):
    search_term: str | None = Field(default=None, max_length=200)
    from_year: int = Field(default=2015, ge=1900, le=2100)
    to_year: int | None = Field(default=None, ge=1900, le=2100)


@app.post("/research-analytics")
def research_analytics(request: ResearchAnalyticsRequest):
    try:
        return get_research_analytics(
            search_term=request.search_term,
            from_year=request.from_year,
            to_year=request.to_year
        )
    except requests.exceptions.RequestException as error:
        raise HTTPException(status_code=502, detail=f"OpenAlex request failed: {str(error)}")
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Research analytics failed: {str(error)}")
'''

# Ensure requests exception reference is imported for clean upstream error reporting.
if "import requests" not in source:
    source = "import requests\n" + source

MAIN.write_text(source, encoding="utf-8")
print("InfoMiner main.py updated successfully.")
print("Added: standalone /summarize, /dashboard, /similarity-explorer, /research-analytics")
print("Existing upload, reindex, search, analysis and comparison routes were retained.")
