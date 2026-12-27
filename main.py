import asyncio
import hashlib
import json
import requests
import uuid

from pathlib import Path
from typing import Optional, Literal
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Query,
    Request,
    Depends
)

from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from starlette.middleware.sessions import SessionMiddleware

from pydantic import (
    BaseModel,
    Field,
    EmailStr,
    model_validator
)

from core.config import (
    UPLOAD_DIR,
    SUPPORTED_EXTENSIONS,
    MAX_UPLOAD_SIZE,
    SESSION_SECRET_KEY,
    SESSION_COOKIE_NAME,
    SESSION_HTTPS_ONLY,
    GUEST_SESSION_MAX_AGE
)

from core.database import get_connection

from services.auth_service import (
    register_user,
    authenticate_user,
    get_user_by_id,
    create_guest_session,
    get_guest_session,
    update_guest_activity,
    get_expired_guest_sessions,
    delete_guest_session
)

from services.document_processor import extract_text
from services.text_chunker import chunk_text

from services.embedding_service import (
    generate_embeddings,
    generate_single_embedding
)

from services.vector_store import (
    store_chunks,
    delete_document_chunks,
    search_similar_chunks,
    replace_document_chunks,
    get_indexed_document_ids
)

from services.answer_generator import generate_grounded_answer

from services.llm_service import (
    generate_search_queries,
    generate_document_comparison,
    generate_text_summary,
    generate_contextual_followup_query,
    generate_followup_answer
)

from services.intelligence_service import (
    find_related_works,
    get_research_analytics
)

from services.saved_papers import (
    save_paper,
    get_saved_papers,
    delete_saved_paper
)


# ==================================================
# APPLICATION LIFECYCLE AND GUEST CLEANUP
# ==================================================

def cleanup_expired_guest_workspaces():
    """Delete complete workspaces belonging to expired guests."""

    expired_guest_ids = get_expired_guest_sessions()
    cleaned_count = 0

    for guest_id in expired_guest_ids:
        try:
            cleanup_guest_workspace(guest_id)
            cleaned_count += 1
        except Exception as error:
            print(f"Guest cleanup failed for {guest_id}: {error}")

    return cleaned_count


async def guest_cleanup_scheduler():
    """Run expired guest cleanup every hour."""

    while True:
        await asyncio.sleep(60 * 60)
        await asyncio.to_thread(cleanup_expired_guest_workspaces)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await asyncio.to_thread(cleanup_expired_guest_workspaces)

    cleanup_task = asyncio.create_task(guest_cleanup_scheduler())

    try:
        yield
    finally:
        cleanup_task.cancel()

        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="InfoMiner",
    description="AI-Powered Knowledge Discovery Platform",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET_KEY,
    session_cookie=SESSION_COOKIE_NAME,
    max_age=None,
    same_site="lax",
    https_only=SESSION_HTTPS_ONLY
)



templates = Jinja2Templates(directory="templates")


# ==================================================
# PAGE ROUTES
# ==================================================

@app.get("/", include_in_schema=False)
def welcome_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="welcome.html"
    )


@app.get("/get-started", include_in_schema=False)
def get_started_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="get_started.html"
    )


@app.get("/home", response_class=HTMLResponse, include_in_schema=False)
def home_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"identity": identity}
    )


@app.get(
    "/saved-documents",
    response_class=HTMLResponse,
    include_in_schema=False
)
def saved_documents_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="saved_documents.html",
        context={"identity": identity}
    )


@app.get(
    "/document-analysis",
    response_class=HTMLResponse,
    include_in_schema=False
)
def document_analysis_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="document_analysis.html",
        context={"identity": identity}
    )


@app.get(
    "/compare-documents",
    response_class=HTMLResponse,
    include_in_schema=False
)
def compare_documents_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="compare_documents.html",
        context={"identity": identity}
    )


@app.get(
    "/content-summarizer",
    response_class=HTMLResponse,
    include_in_schema=False
)
def content_summarizer_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="content_summarizer.html",
        context={"identity": identity}
    )


@app.get(
    "/similarity-explorer",
    response_class=HTMLResponse,
    include_in_schema=False
)
def similarity_explorer_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="similarity_explorer.html",
        context={"identity": identity}
    )


@app.get(
    "/research-analytics",
    response_class=HTMLResponse,
    include_in_schema=False
)
def research_analytics_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="research_analytics.html",
        context={"identity": identity}
    )


@app.get(
    "/settings",
    response_class=HTMLResponse,
    include_in_schema=False
)
def settings_page(request: Request):
    identity = require_identity(request)

    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        context={"identity": identity}
    )


# ==================================================
# REQUEST MODELS
# ==================================================

class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class SavePaperRequest(BaseModel):
    title: str = Field(min_length=1, max_length=1000)
    authors: list[str] = Field(default_factory=list)
    publication_year: Optional[int] = None
    publication_date: Optional[str] = None
    type: Optional[str] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    source_url: Optional[str] = None
    landing_page_url: Optional[str] = None
    cited_by_count: int = 0
    is_open_access: Optional[bool] = None
    source_provider: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: list[int] | None = None


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=1)
    word_limit: int = Field(default=200, ge=25, le=5000)
    custom_word_limit: int | None = Field(default=None, ge=25, le=5000)
    summary_style: str = Field(default="Brief")
    format: str = Field(default="Paragraphs")

    @model_validator(mode="after")
    def validate_summary_options(self):
        if self.summary_style not in {
            "Brief",
            "Detailed",
            "Academic",
            "Simple"
        }:
            raise ValueError("Invalid summary style.")

        if self.format not in {
            "Paragraphs",
            "Bullet points"
        }:
            raise ValueError("Invalid summary format.")

        return self


class DocumentAnalysisRequest(BaseModel):
    document_id: int = Field(gt=0)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=20)
    max_sentences: int = Field(default=10, ge=1, le=20)


class CompareDocumentsRequest(BaseModel):
    document_ids: list[int] = Field(min_length=2, max_length=20)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=20)
    max_sentences: int = Field(default=10, ge=1, le=20)

    @model_validator(mode="after")
    def validate_document_ids(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate document IDs are not allowed.")

        if any(document_id <= 0 for document_id in self.document_ids):
            raise ValueError("Document IDs must be positive.")

        return self


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class DocumentFollowUpRequest(BaseModel):
    document_id: int = Field(gt=0)
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    conversation_id: int | None = None
    conversation_history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=20
    )


class CompareFollowUpRequest(BaseModel):
    document_ids: list[int] = Field(min_length=2, max_length=20)
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    conversation_id: int | None = None
    conversation_history: list[ConversationMessage] = Field(
        default_factory=list,
        max_length=20
    )

    @model_validator(mode="after")
    def validate_document_ids(self):
        if len(self.document_ids) != len(set(self.document_ids)):
            raise ValueError("Duplicate document IDs are not allowed.")

        if any(document_id <= 0 for document_id in self.document_ids):
            raise ValueError("Document IDs must be positive.")

        return self


class SimilarityExplorerRequest(BaseModel):
    document_ids: list[int] = Field(min_length=1, max_length=20)
    limit: int = Field(default=15, ge=1, le=50)
    page: int = Field(default=1, ge=1)


class ConversationCreateRequest(BaseModel):
    conversation_type: Literal[
        "document_analysis",
        "comparison"
    ]
    title: str = Field(min_length=1, max_length=200)
    document_ids: list[int] = Field(min_length=1, max_length=20)


class DeleteAccountRequest(BaseModel):
    password: str


# ==================================================
# IDENTITY AND OWNERSHIP
# ==================================================

def get_owner(identity):
    if not isinstance(identity, dict):
        raise ValueError("Invalid identity format.")

    identity_type = identity.get("type")

    if identity_type == "user":
        user_id = identity.get("user_id")

        if user_id is None:
            raise ValueError("User identity is missing user_id.")

        return "user_id", user_id

    if identity_type == "guest":
        guest_id = identity.get("guest_id")

        if not guest_id:
            raise ValueError("Guest identity is missing guest_id.")

        return "guest_id", guest_id

    raise ValueError("Invalid identity type.")


def get_owner_filter(identity):
    owner_column, owner_id = get_owner(identity)
    return f"{owner_column} = ?", owner_id


def require_identity(request: Request):
    """Validate the signed session and retrieve its current owner."""

    user_id = request.session.get("user_id")
    guest_id = request.session.get("guest_id")

    if user_id is not None and guest_id is not None:
        request.session.clear()

        raise HTTPException(
            status_code=401,
            detail="Invalid session. Please sign in again."
        )

    if user_id is not None:
        user = get_user_by_id(user_id)

        if not user or not user["is_active"]:
            request.session.clear()

            raise HTTPException(
                status_code=401,
                detail="Session expired or account unavailable."
            )

        return {
            "type": "user",
            "user_id": user["id"],
            "name": user["name"],
            "email": user["email"]
        }

    if guest_id is not None:
        guest = get_guest_session(guest_id)

        if not guest:
            request.session.clear()

            raise HTTPException(
                status_code=401,
                detail="Guest session expired. Please start a new session."
            )

        update_guest_activity(guest_id)

        return {
            "type": "guest",
            "guest_id": guest_id,
            "expires_at": guest["expires_at"]
        }

    raise HTTPException(
        status_code=401,
        detail="Authentication required."
    )


def get_owned_document_ids(identity, processed_only=False):
    owner_column, owner_id = get_owner(identity)

    query = f"""
        SELECT id
        FROM documents
        WHERE {owner_column} = ?
    """

    if processed_only:
        query += " AND processing_status = 'processed'"

    with get_connection() as connection:
        rows = connection.execute(
            query,
            (owner_id,)
        ).fetchall()

    return [row["id"] for row in rows]


# ==================================================
# ACTIVITY LOGGING
# ==================================================

def log_activity(
    identity,
    event_type,
    title,
    description=None,
    entity_type=None,
    entity_id=None
):
    """Activity logging must never interrupt the primary operation."""

    try:
        owner_column, owner_id = get_owner(identity)

        with get_connection() as connection:
            connection.execute(
                f"""
                INSERT INTO activity_logs (
                    {owner_column},
                    event_type,
                    title,
                    description,
                    entity_type,
                    entity_id
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    owner_id,
                    event_type,
                    title,
                    description,
                    entity_type,
                    entity_id
                )
            )

    except Exception as error:
        print(f"Activity logging failed: {error}")


# ==================================================
# AUTHENTICATION ROUTES
# ==================================================


@app.post("/auth/register")
def auth_register(
    request: RegisterRequest,
    session_request: Request
):
    try:
        user = register_user(
            name=request.name.strip(),
            email=str(request.email),
            password=request.password
        )

        # Do not automatically log in after registration.
        session_request.session.clear()

        return {
            "success": True,
            "message": "Account created successfully. Please log in.",
            "account_type": "registered"
        }

    except ValueError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error)
        )


@app.post("/auth/login")
def auth_login(
    request: LoginRequest,
    session_request: Request
):
    user = authenticate_user(
        email=str(request.email),
        password=request.password
    )

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )

    session_request.session.clear()
    session_request.session["user_id"] = user["id"]

    return {
        "success": True,
        "message": "Login successful.",
        "user": {
            "id": user["id"],
            "name": user["name"],
            "email": user["email"]
        },
        "account_type": "registered"
    }


@app.post("/auth/guest")
def auth_guest(request: Request):
    guest = create_guest_session(
        max_age_seconds=GUEST_SESSION_MAX_AGE
    )

    request.session.clear()
    request.session["guest_id"] = guest["guest_id"]

    return {
        "success": True,
        "message": "Guest workspace created.",
        "account_type": "guest",
        "expires_at": guest["expires_at"]
    }


@app.get("/auth/me")
def auth_me(identity=Depends(require_identity)):
    return {
        "authenticated": True,
        "account_type": identity["type"],
        "user": (
            {
                "id": identity["user_id"],
                "name": identity["name"],
                "email": identity["email"]
            }
            if identity["type"] == "user"
            else None
        ),
        "guest": (
            {"expires_at": identity["expires_at"]}
            if identity["type"] == "guest"
            else None
        )
    }


# ==================================================
# GUEST WORKSPACE CLEANUP
# ==================================================

def cleanup_guest_workspace(guest_id):
    """Remove guest-owned files, vector chunks and database records."""

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, file_path
            FROM documents
            WHERE guest_id = ?
            """,
            (guest_id,)
        ).fetchall()

    for row in rows:
        try:
            delete_document_chunks(row["id"])
        except Exception as error:
            print(
                f"Could not delete guest document chunks "
                f"{row['id']}: {error}"
            )

        try:
            Path(row["file_path"]).unlink(missing_ok=True)
        except OSError:
            pass

    with get_connection() as connection:
        connection.execute(
            "DELETE FROM documents WHERE guest_id = ?",
            (guest_id,)
        )
        connection.execute(
            "DELETE FROM saved_papers WHERE guest_id = ?",
            (guest_id,)
        )
        connection.execute(
            "DELETE FROM conversations WHERE guest_id = ?",
            (guest_id,)
        )
        connection.execute(
            "DELETE FROM activity_logs WHERE guest_id = ?",
            (guest_id,)
        )

    delete_guest_session(guest_id)


@app.post("/auth/logout")
def auth_logout(request: Request):
    guest_id = request.session.get("guest_id")

    if guest_id:
        cleanup_guest_workspace(guest_id)

    request.session.clear()

    return {
        "success": True,
        "message": "Logged out successfully."
    }


@app.delete("/auth/account")
def delete_account(
    request: Request,
    payload: DeleteAccountRequest,
    identity=Depends(require_identity)
):
    if identity.get("type") != "user":
        raise HTTPException(
            status_code=403,
            detail="Only registered users can delete an account."
        )

    user_id = identity["user_id"]
    user = get_user_by_id(user_id)

    if not user:
        raise HTTPException(
            status_code=404,
            detail="Account not found."
        )

    authenticated_user = authenticate_user(
        user["email"],
        payload.password
    )

    if not authenticated_user:
        raise HTTPException(
            status_code=401,
            detail="Incorrect password."
        )

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, file_path
            FROM documents
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchall()

    for row in rows:
        try:
            delete_document_chunks(row["id"])
        except Exception as error:
            print(
                f"Could not delete document chunks "
                f"{row['id']}: {error}"
            )

        try:
            Path(row["file_path"]).unlink(missing_ok=True)
        except OSError:
            pass

    with get_connection() as connection:
        connection.execute(
            "DELETE FROM conversations WHERE user_id = ?",
            (user_id,)
        )
        connection.execute(
            "DELETE FROM saved_papers WHERE user_id = ?",
            (user_id,)
        )
        connection.execute(
            "DELETE FROM activity_logs WHERE user_id = ?",
            (user_id,)
        )
        connection.execute(
            "DELETE FROM documents WHERE user_id = ?",
            (user_id,)
        )
        connection.execute(
            "DELETE FROM users WHERE id = ?",
            (user_id,)
        )

    request.session.clear()

    return {
        "success": True,
        "message": (
            "Your account and associated data "
            "have been permanently deleted."
        )
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health_check():
    return {
        "status": "running",
        "application": "InfoMiner"
    }


# ==================================================
# DOCUMENT VALIDATION
# ==================================================

def validate_documents(document_ids, identity):
    requested_ids = list(dict.fromkeys(
        int(document_id)
        for document_id in document_ids
    ))

    if not requested_ids:
        return {}

    owner_column, owner_id = get_owner(identity)
    placeholders = ",".join("?" for _ in requested_ids)

    with get_connection() as connection:
        rows = connection.execute(
            f"""
            SELECT id, filename, processing_status
            FROM documents
            WHERE id IN ({placeholders})
              AND {owner_column} = ?
            """,
            (*requested_ids, owner_id)
        ).fetchall()

    found = {
        row["id"]: dict(row)
        for row in rows
    }

    missing = [
        document_id
        for document_id in requested_ids
        if document_id not in found
    ]

    if missing:
        raise HTTPException(
            status_code=404,
            detail="One or more documents were not found."
        )

    not_processed = [
        document_id
        for document_id in requested_ids
        if found[document_id]["processing_status"] != "processed"
    ]

    if not_processed:
        raise HTTPException(
            status_code=409,
            detail=f"Document(s) are not processed: {not_processed}"
        )

    return found


# ==================================================
# MULTI-QUERY RETRIEVAL WITH RECIPROCAL RANK FUSION
# ==================================================


def retrieve_relevant_passages(
    query,
    identity,
    top_k=10,
    document_ids=None,
    max_passages=40
):
    query = str(query or "").strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if not document_ids:
        return {
            "search_queries": [query],
            "retrieved_results": []
        }

    owner_column, owner_id = get_owner(identity)
    owner_kwargs = {owner_column: owner_id}

    # No Groq query expansion. Use the original query only.
    search_queries = [query]

    effective_top_k = min(
        max(int(top_k), len(document_ids)),
        40
    )

    fused_results = {}
    rrf_constant = 60

    query_embedding = generate_single_embedding(query)

    if query_embedding is None or len(query_embedding) == 0:
       raise RuntimeError("Failed to generate query embedding.")

    search_results = search_similar_chunks(
        query_embedding=query_embedding,
        top_k=effective_top_k,
        document_ids=document_ids,
        query=query,
        **owner_kwargs
    ) or {}

    documents = search_results.get("documents") or [[]]
    metadatas = search_results.get("metadatas") or [[]]
    distances = search_results.get("distances") or [[]]

    documents = documents[0] if documents else []
    metadatas = metadatas[0] if metadatas else []
    distances = distances[0] if distances else []

    for rank, (content, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1
    ):
        if not isinstance(metadata, dict):
            continue

        document_id = str(metadata.get("document_id", ""))
        chunk_index = metadata.get("chunk_index")

        if not document_id:
            continue

        chunk_key = (document_id, chunk_index)

        similarity = round(1 - float(distance), 4)

        if chunk_key not in fused_results:
            fused_results[chunk_key] = {
                "content": content,
                "filename": metadata.get("filename"),
                "document_id": document_id,
                "chunk_index": chunk_index,
                "cosine_similarity": similarity,
                "fusion_score": 0.0
            }

        fused_results[chunk_key]["fusion_score"] += (
            1 / (rrf_constant + rank)
        )

        fused_results[chunk_key]["cosine_similarity"] = max(
            fused_results[chunk_key]["cosine_similarity"],
            similarity
        )

    retrieved_results = sorted(
        fused_results.values(),
        key=lambda item: item["fusion_score"],
        reverse=True
    )[:max(1, int(max_passages))]

    return {
        "search_queries": search_queries,
        "retrieved_results": retrieved_results
    }


# ==================================================
# GROUNDED DOCUMENT ANALYSIS
# ==================================================

def generate_analysis_response(
    query,
    identity,
    document_ids,
    top_k,
    max_sentences
):
    retrieval = retrieve_relevant_passages(
        query=query,
        identity=identity,
        top_k=top_k,
        document_ids=document_ids,
        max_passages=40
    )

    retrieved_results = retrieval["retrieved_results"]

    if not retrieved_results:
        return {
            "query": query,
            "total_passages_retrieved": 0,
            "total_search_queries": len(retrieval["search_queries"]),
            "answer": (
                "No relevant information was found "
                "in the selected document."
            ),
            "key_highlights": [],
            "sources": []
        }

    generated_answer = generate_grounded_answer(
        query=query,
        retrieved_results=retrieved_results,
        max_sentences=max_sentences
    )

    return {
        "query": query,
        "total_passages_retrieved": len(retrieved_results),
        "total_search_queries": len(retrieval["search_queries"]),
        "answer": generated_answer.get("answer", ""),
        "key_highlights": generated_answer.get("key_highlights", []),
        "sources": generated_answer.get("sources", [])
    }


# ==================================================
# DOCUMENT-BALANCED COMPARISON
# ==================================================


def generate_comparison_response(
    query,
    identity,
    document_ids,
    document_records,
    top_k,
    max_sentences
):
    if not isinstance(document_ids, list) or len(document_ids) < 2:
        raise ValueError("At least two documents are required.")

    document_passages = {}
    search_queries_used = set()

    # Limit retrieval to control prompt size.
    retrieval_top_k = min(max(int(top_k), 5), 10)
    passages_per_document = 5

    for document_id in document_ids:
        retrieval = retrieve_relevant_passages(
            query=query,
            identity=identity,
            top_k=retrieval_top_k,
            document_ids=[document_id],
            max_passages=passages_per_document
        )

        search_queries_used.update(
            retrieval.get("search_queries", [])
        )

        document_passages[str(document_id)] = (
            retrieval.get("retrieved_results", [])
        )

    total_passages = sum(
        len(passages)
        for passages in document_passages.values()
    )

    if total_passages == 0:
        return {
            "query": query,
            "total_passages_retrieved": 0,
            "total_search_queries": len(search_queries_used),
            "compared_document_ids": document_ids,
            "retrieval_coverage": [
                {
                    "document_id": document_id,
                    "filename": document_records[document_id]["filename"],
                    "retrieved_passages": 0,
                    "cited_passages": 0
                }
                for document_id in document_ids
            ],
            "document_analyses": [],
            "comparison": {
                "common_topics": [],
                "differences": [],
                "unique_findings": [],
                "overall_relationship": (
                    "No usable passages were retrieved."
                )
            },
            "answer": (
                "No readable or relevant passages could be retrieved "
                "from the selected documents."
            ),
            "key_highlights": [],
            "sources": []
        }

    generated = generate_document_comparison(
        query=query,
        document_passages=document_passages,
        max_highlights=min(int(max_sentences), 5)
    ) or {}

    sources = generated.get("sources", [])
    cited_counts = {}

    for source in sources:
        if not isinstance(source, dict):
            continue

        document_id = str(source.get("document_id", ""))

        if document_id:
            cited_counts[document_id] = (
                cited_counts.get(document_id, 0) + 1
            )

    coverage = []

    for document_id in document_ids:
        key = str(document_id)

        coverage.append({
            "document_id": document_id,
            "filename": document_records[document_id]["filename"],
            "retrieved_passages": len(document_passages[key]),
            "cited_passages": cited_counts.get(key, 0)
        })

    comparison = {
        "common_topics": generated.get("common_topics", []),
        "differences": generated.get("key_differences", []),
        "unique_findings": generated.get("unique_findings", []),
        "overall_relationship": generated.get("conclusion", "")
    }

    return {
        "query": query,
        "total_passages_retrieved": total_passages,
        "total_search_queries": len(search_queries_used),
        "compared_document_ids": document_ids,
        "retrieval_coverage": coverage,
        "document_analyses": generated.get("document_analyses", []),
        "comparison": comparison,
        "answer": generated.get("answer", ""),
        "key_highlights": generated.get("key_highlights", []),
        "sources": sources
    }


# ==================================================
# CONVERSATION PERSISTENCE
# ==================================================

def save_conversation_turn(
    identity,
    conversation_type,
    document_ids,
    question,
    answer,
    conversation_id=None
):
    owner_column, owner_id = get_owner(identity)
    normalized_ids = sorted(
        int(value) for value in document_ids
    )

    with get_connection() as connection:
        if conversation_id is not None:
            conversation = connection.execute(
                f"""
                SELECT *
                FROM conversations
                WHERE id = ?
                  AND {owner_column} = ?
                """,
                (conversation_id, owner_id)
            ).fetchone()

            if not conversation:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found."
                )

            conversation = dict(conversation)

            existing_ids = sorted(
                json.loads(
                    conversation["document_ids_json"] or "[]"
                )
            )

            if (
                conversation["conversation_type"] != conversation_type
                or existing_ids != normalized_ids
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Conversation does not match "
                        "the selected documents."
                    )
                )

            messages = json.loads(
                conversation["messages_json"] or "[]"
            )

            messages.extend([
                {
                    "role": "user",
                    "content": question
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ])

            connection.execute(
                """
                UPDATE conversations
                SET messages_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    json.dumps(messages),
                    conversation_id
                )
            )

            return conversation_id

        messages = [
            {
                "role": "user",
                "content": question
            },
            {
                "role": "assistant",
                "content": answer
            }
        ]

        cursor = connection.execute(
            f"""
            INSERT INTO conversations (
                {owner_column},
                conversation_type,
                title,
                document_ids_json,
                messages_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                owner_id,
                conversation_type,
                question[:100],
                json.dumps(normalized_ids),
                json.dumps(messages)
            )
        )

        return cursor.lastrowid


def get_conversation_history(
    identity,
    conversation_id,
    conversation_type,
    document_ids
):
    """Load trusted conversation history from SQLite."""

    owner_column, owner_id = get_owner(identity)

    normalized_ids = sorted(
        int(value) for value in document_ids
    )

    with get_connection() as connection:
        row = connection.execute(
            f"""
            SELECT *
            FROM conversations
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (conversation_id, owner_id)
        ).fetchone()

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found."
        )

    conversation = dict(row)

    existing_ids = sorted(
        json.loads(
            conversation["document_ids_json"] or "[]"
        )
    )

    if (
        conversation["conversation_type"] != conversation_type
        or existing_ids != normalized_ids
    ):
        raise HTTPException(
            status_code=400,
            detail="Conversation does not match the selected documents."
        )

    messages = json.loads(
        conversation["messages_json"] or "[]"
    )

    valid_messages = []

    for message in messages:
        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if (
            role in {"user", "assistant"}
            and isinstance(content, str)
            and content.strip()
        ):
            valid_messages.append({
                "role": role,
                "content": content[:600]
            })

    return valid_messages


# ==================================================
# CONVERSATION ROUTES
# ==================================================

@app.post("/conversations")
def create_conversation(
    request: ConversationCreateRequest,
    identity=Depends(require_identity)
):
    document_ids = list(request.document_ids)

    if len(document_ids) != len(set(document_ids)):
        raise HTTPException(
            status_code=400,
            detail="Duplicate document IDs are not allowed."
        )

    if (
        request.conversation_type == "document_analysis"
        and len(document_ids) != 1
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Document analysis conversations require "
                "exactly one document."
            )
        )

    if (
        request.conversation_type == "comparison"
        and len(document_ids) < 2
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Comparison conversations require "
                "at least two documents."
            )
        )

    validate_documents(document_ids, identity)

    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        cursor = connection.execute(
            f"""
            INSERT INTO conversations (
                {owner_column},
                conversation_type,
                title,
                document_ids_json,
                messages_json
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                owner_id,
                request.conversation_type,
                request.title.strip(),
                json.dumps(sorted(document_ids)),
                "[]"
            )
        )

    return {
        "success": True,
        "conversation_id": cursor.lastrowid
    }


@app.get("/conversations")
def list_conversations(
    document_id: int | None = Query(default=None, gt=0),
    conversation_type: Literal[
        "document_analysis",
        "comparison"
    ] | None = None,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    if document_id is not None:
        validate_documents([document_id], identity)

    query = f"""
        SELECT
            id,
            conversation_type,
            title,
            document_ids_json,
            created_at,
            updated_at
        FROM conversations
        WHERE {owner_column} = ?
    """

    params = [owner_id]

    if conversation_type is not None:
        query += " AND conversation_type = ?"
        params.append(conversation_type)

    query += " ORDER BY updated_at DESC, id DESC"

    with get_connection() as connection:
        rows = connection.execute(
            query,
            tuple(params)
        ).fetchall()

    conversations = []

    for row in rows:
        item = dict(row)

        item["document_ids"] = json.loads(
            item.pop("document_ids_json") or "[]"
        )

        if (
            document_id is not None
            and document_id not in item["document_ids"]
        ):
            continue

        conversations.append(item)

    return {
        "total": len(conversations),
        "conversations": conversations
    }


@app.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: int,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        row = connection.execute(
            f"""
            SELECT *
            FROM conversations
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (conversation_id, owner_id)
        ).fetchone()

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found."
        )

    conversation = dict(row)

    conversation["document_ids"] = json.loads(
        conversation.pop("document_ids_json") or "[]"
    )

    conversation["messages"] = json.loads(
        conversation.pop("messages_json") or "[]"
    )

    return conversation


@app.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        cursor = connection.execute(
            f"""
            DELETE FROM conversations
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (conversation_id, owner_id)
        )

    if cursor.rowcount == 0:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found."
        )

    return {
        "success": True,
        "message": "Conversation deleted successfully."
    }


# ==================================================
# DOCUMENT PROCESSING
# ==================================================

async def process_upload(file: UploadFile, identity):
    original_filename = Path(file.filename or "").name

    if not original_filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename."
        )

    extension = Path(original_filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload PDF, DOCX or TXT."
        )

    owner_column, owner_id = get_owner(identity)
    owner_kwargs = {owner_column: owner_id}

    document_id = None
    file_path = None
    old_file_path = None
    is_new_document = True

    try:
        document_uuid = str(uuid.uuid4())
        saved_filename = f"{document_uuid}{extension}"

        file_path = UPLOAD_DIR / saved_filename

        file_size = 0
        file_hash = hashlib.sha256()

        with open(file_path, "wb") as destination:
            while True:
                data = await file.read(1024 * 1024)

                if not data:
                    break

                file_size += len(data)

                if file_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 500 MB upload limit."
                    )

                file_hash.update(data)
                destination.write(data)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        content_hash = file_hash.hexdigest()
        extracted_text = extract_text(file_path)

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text found in the document."
            )

        chunks = chunk_text(extracted_text)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Unable to generate document chunks."
            )

        embeddings = generate_embeddings(chunks)

        with get_connection() as connection:
            existing_document = connection.execute(
                f"""
                SELECT id, file_path
                FROM documents
                WHERE {owner_column} = ?
                  AND file_hash = ?
                LIMIT 1
                """,
                (owner_id, content_hash)
            ).fetchone()

            if existing_document:
                document_id = existing_document["id"]
                old_file_path = existing_document["file_path"]
                is_new_document = False

                connection.execute(
                    """
                    UPDATE documents
                    SET filename = ?,
                        file_path = ?,
                        file_type = ?,
                        file_size = ?,
                        file_hash = ?,
                        processing_status = 'processing'
                    WHERE id = ?
                    """,
                    (
                        original_filename,
                        str(file_path),
                        extension.lstrip("."),
                        file_size,
                        content_hash,
                        document_id
                    )
                )

                replace_document_chunks(
                    document_id=document_id,
                    filename=original_filename,
                    chunks=chunks,
                    embeddings=embeddings,
                    **owner_kwargs
                )

            else:
                cursor = connection.execute(
                    f"""
                    INSERT INTO documents (
                        filename,
                        file_path,
                        file_type,
                        file_size,
                        file_hash,
                        processing_status,
                        {owner_column}
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        original_filename,
                        str(file_path),
                        extension.lstrip("."),
                        file_size,
                        content_hash,
                        "processing",
                        owner_id
                    )
                )

                document_id = cursor.lastrowid

                store_chunks(
                    document_id=document_id,
                    filename=original_filename,
                    chunks=chunks,
                    embeddings=embeddings,
                    **owner_kwargs
                )

            connection.execute(
                """
                UPDATE documents
                SET processing_status = 'processed'
                WHERE id = ?
                """,
                (document_id,)
            )

        if old_file_path and old_file_path != str(file_path):
            try:
                Path(old_file_path).unlink(missing_ok=True)
            except OSError:
                pass

        log_activity(
            identity=identity,
            event_type=(
                "document_uploaded"
                if is_new_document
                else "document_updated"
            ),
            title=(
                "Document uploaded"
                if is_new_document
                else "Document updated"
            ),
            description=original_filename,
            entity_type="document",
            entity_id=document_id
        )

        return {
            "success": True,
            "document_id": document_id,
            "filename": original_filename,
            "file_size": file_size,
            "extracted_characters": len(extracted_text),
            "total_chunks": len(chunks),
            "embedding_dimensions": int(embeddings.shape[1]),
            "processing_status": "processed",
            "replaced_existing": not is_new_document
        }

    except Exception:
        if document_id is not None and is_new_document:
            try:
                delete_document_chunks(document_id)
            except Exception:
                pass

            with get_connection() as connection:
                connection.execute(
                    f"""
                    DELETE FROM documents
                    WHERE id = ?
                      AND {owner_column} = ?
                    """,
                    (document_id, owner_id)
                )

        if file_path is not None:
            file_path.unlink(missing_ok=True)

        raise

    finally:
        await file.close()


# ==================================================
# SINGLE DOCUMENT UPLOAD
# ==================================================

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    identity=Depends(require_identity)
):
    try:
        result = await process_upload(file, identity)

        return {
            "message": "Document uploaded and indexed successfully.",
            **result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        )


# ==================================================
# MULTIPLE DOCUMENT UPLOAD
# ==================================================

@app.post("/upload/multiple")
async def upload_multiple_documents(
    files: list[UploadFile] = File(...),
    identity=Depends(require_identity)
):
    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please select at least one document."
        )

    if len(files) > 20:
        for file in files:
            await file.close()

        raise HTTPException(
            status_code=400,
            detail="You can upload a maximum of 20 files at once."
        )

    successful_uploads = []
    failed_uploads = []

    for file in files:
        filename = Path(file.filename or "").name

        try:
            result = await process_upload(file, identity)
            successful_uploads.append(result)

        except HTTPException as error:
            failed_uploads.append({
                "filename": filename,
                "error": error.detail
            })

        except Exception as error:
            failed_uploads.append({
                "filename": filename,
                "error": str(error)
            })

    return {
        "message": "Multiple document upload completed.",
        "total_files": len(files),
        "successful_uploads": len(successful_uploads),
        "failed_uploads": len(failed_uploads),
        "uploaded_documents": successful_uploads,
        "failed_documents": failed_uploads
    }


# ==================================================
# RE-INDEX OWNED DOCUMENTS
# ==================================================

@app.post("/reindex")
def reindex_documents(identity=Depends(require_identity)):
    owner_column, owner_id = get_owner(identity)
    owner_kwargs = {owner_column: owner_id}

    with get_connection() as connection:
        rows = connection.execute(
            f"""
            SELECT id, filename, file_path
            FROM documents
            WHERE {owner_column} = ?
            ORDER BY id
            """,
            (owner_id,)
        ).fetchall()

    if not rows:
        return {
            "message": "No saved documents available for re-indexing.",
            "total_documents": 0,
            "successful": 0,
            "failed": 0,
            "results": []
        }

    successful = []
    failed = []

    for row in rows:
        document_id = row["id"]
        filename = row["filename"]
        file_path = Path(row["file_path"])

        try:
            if not file_path.exists():
                raise FileNotFoundError(
                    "Original uploaded file was not found."
                )

            extracted_text = extract_text(file_path)

            if not extracted_text.strip():
                raise ValueError(
                    "No readable text found in the document."
                )

            chunks = chunk_text(extracted_text)

            if not chunks:
                raise ValueError(
                    "Unable to generate document chunks."
                )

            embeddings = generate_embeddings(chunks)

            replace_document_chunks(
                document_id=document_id,
                filename=filename,
                chunks=chunks,
                embeddings=embeddings,
                **owner_kwargs
            )

            with get_connection() as connection:
                connection.execute(
                    """
                    UPDATE documents
                    SET processing_status = 'processed'
                    WHERE id = ?
                    """,
                    (document_id,)
                )

            successful.append({
                "document_id": document_id,
                "filename": filename,
                "total_chunks": len(chunks),
                "status": "re-indexed"
            })

        except Exception as error:
            failed.append({
                "document_id": document_id,
                "filename": filename,
                "error": str(error)
            })

            with get_connection() as connection:
                connection.execute(
                    """
                    UPDATE documents
                    SET processing_status = 'failed'
                    WHERE id = ?
                    """,
                    (document_id,)
                )

    return {
        "message": "Document re-indexing completed.",
        "total_documents": len(rows),
        "successful": len(successful),
        "failed": len(failed),
        "successful_documents": successful,
        "failed_documents": failed
    }

# ==================================================
# SAVED DOCUMENTS
# ==================================================

@app.get("/documents")
def get_saved_documents(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        total = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM documents
            WHERE {owner_column} = ?
            """,
            (owner_id,)
        ).fetchone()[0]

        rows = connection.execute(
            f"""
            SELECT
                id,
                filename,
                file_type,
                file_size,
                uploaded_at,
                processing_status
            FROM documents
            WHERE {owner_column} = ?
            ORDER BY uploaded_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (owner_id, limit, offset)
        ).fetchall()

    return {
        "total_documents": total,
        "limit": limit,
        "offset": offset,
        "documents": [dict(row) for row in rows]
    }


# ==================================================
# DOCUMENT DETAILS
# ==================================================

@app.get("/documents/{document_id}")
def get_document_details(
    document_id: int,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        row = connection.execute(
            f"""
            SELECT
                id,
                filename,
                file_path,
                file_type,
                file_size,
                uploaded_at,
                processing_status
            FROM documents
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (document_id, owner_id)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    document = dict(row)
    document["file_exists"] = Path(
        document["file_path"]
    ).exists()

    return document


# ==================================================
# DELETE DOCUMENT
# ==================================================

@app.delete("/documents/{document_id}")
def delete_saved_document(
    document_id: int,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        row = connection.execute(
            f"""
            SELECT file_path, filename
            FROM documents
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (document_id, owner_id)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    try:
        delete_document_chunks(document_id)

        Path(row["file_path"]).unlink(missing_ok=True)

        with get_connection() as connection:
            cursor = connection.execute(
                f"""
                DELETE FROM documents
                WHERE id = ?
                  AND {owner_column} = ?
                """,
                (document_id, owner_id)
            )

        if cursor.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Document not found."
            )

        log_activity(
            identity=identity,
            event_type="document_deleted",
            title="Document deleted",
            description=row["filename"],
            entity_type="document",
            entity_id=document_id
        )

        return {
            "message": "Document deleted successfully.",
            "document_id": document_id
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document deletion failed: {str(error)}"
        )


# ==================================================
# SEMANTIC SEARCH
# ==================================================

@app.post("/search")
def semantic_search(
    request: SearchRequest,
    identity=Depends(require_identity)
):
    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty."
        )

    try:
        owner_column, owner_id = get_owner(identity)
        owner_kwargs = {owner_column: owner_id}

        if request.document_ids is not None:
            validate_documents(
                request.document_ids,
                identity
            )
            allowed_ids = request.document_ids
        else:
            allowed_ids = get_owned_document_ids(
                identity,
                processed_only=True
            )

        if not allowed_ids:
            return {
                "query": query,
                "total_results": 0,
                "results": []
            }

        query_embedding = generate_single_embedding(query)

        results = search_similar_chunks(
            query_embedding=query_embedding,
            top_k=request.top_k,
            document_ids=allowed_ids,
            query=query,
            **owner_kwargs
        ) or {}

        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        distances = results.get("distances") or [[]]

        documents = documents[0] if documents else []
        metadatas = metadatas[0] if metadatas else []
        distances = distances[0] if distances else []

        retrieved_results = []

        for document, metadata, distance in zip(
            documents,
            metadatas,
            distances
        ):
            retrieved_results.append({
                "content": document,
                "filename": metadata.get("filename"),
                "document_id": metadata.get("document_id"),
                "chunk_index": metadata.get("chunk_index"),
                "cosine_similarity": round(
                    1 - float(distance),
                    4
                )
            })

        return {
            "query": query,
            "total_results": len(retrieved_results),
            "results": retrieved_results
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(error)}"
        )


# ==================================================
# DOCUMENT ANALYSIS
# ==================================================

@app.post("/document-analysis")
def analyze_document(
    request: DocumentAnalysisRequest,
    identity=Depends(require_identity)
):
    try:
        document_records = validate_documents(
            [request.document_id],
            identity
        )

        result = generate_analysis_response(
            query=request.query.strip(),
            identity=identity,
            document_ids=[request.document_id],
            top_k=request.top_k,
            max_sentences=request.max_sentences
        )

        result["document_id"] = request.document_id

        log_activity(
            identity=identity,
            event_type="document_analysis_completed",
            title="Document analysis completed",
            description=document_records[
                request.document_id
            ]["filename"],
            entity_type="document",
            entity_id=request.document_id
        )

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document analysis failed: {str(error)}"
        )


# ==================================================
# COMPARE DOCUMENTS
# ==================================================


@app.post("/compare-documents")
def compare_documents(
    request: CompareDocumentsRequest,
    identity=Depends(require_identity)
):
    try:
        document_records = validate_documents(
            request.document_ids,
            identity
        )

        result = generate_comparison_response(
            query=request.query.strip(),
            identity=identity,
            document_ids=request.document_ids,
            document_records=document_records,
            top_k=request.top_k,
            max_sentences=request.max_sentences
        )

        filenames = [
            document_records[document_id]["filename"]
            for document_id in request.document_ids
        ]

        log_activity(
            identity=identity,
            event_type="document_comparison_completed",
            title="Documents compared",
            description=", ".join(filenames),
            entity_type="comparison"
        )

        return result

    except HTTPException:
        raise

    except Exception as error:
        message = str(error)

        print(
            f"Document comparison error: {message}",
            flush=True
        )

        if "rate limit" in message.lower() or "429" in message:
            raise HTTPException(
                status_code=429,
                detail=message
            ) from error

        raise HTTPException(
            status_code=502,
            detail=f"Document comparison generation failed: {message}"
        ) from error


# ==================================================
# DOCUMENT ANALYSIS FOLLOW-UPS
# ==================================================

@app.post("/document-analysis/follow-up")
def document_analysis_follow_up(
    request: DocumentFollowUpRequest,
    identity=Depends(require_identity)
):
    try:
        validate_documents(
            [request.document_id],
            identity
        )

        question = request.question.strip()

        if request.conversation_id is not None:
            history = get_conversation_history(
                identity=identity,
                conversation_id=request.conversation_id,
                conversation_type="document_analysis",
                document_ids=[request.document_id]
            )
        else:
            history = [
                {
                    "role": message.role,
                    "content": message.content
                }
                for message in request.conversation_history
            ]

        retrieval_query = generate_contextual_followup_query(
            question,
            history
        )

        retrieval = retrieve_relevant_passages(
            query=retrieval_query,
            identity=identity,
            top_k=min(request.top_k, 8),
            document_ids=[request.document_id],
            max_passages=8
        )

        retrieved_results = retrieval["retrieved_results"]

        if not retrieved_results:
            answer = (
                "I couldn't find relevant information about "
                "this question in the selected document."
            )

            conversation_id = save_conversation_turn(
                identity=identity,
                conversation_type="document_analysis",
                document_ids=[request.document_id],
                question=question,
                answer=answer,
                conversation_id=request.conversation_id
            )

            return {
                "question": question,
                "document_id": request.document_id,
                "conversation_id": conversation_id,
                "total_passages_retrieved": 0,
                "answer": answer,
                "key_highlights": [],
                "sources": []
            }

        generated = generate_followup_answer(
            question=question,
            retrieved_results=retrieved_results,
            conversation_history=history
        )

        answer = generated.get("answer", "")

        conversation_id = save_conversation_turn(
            identity=identity,
            conversation_type="document_analysis",
            document_ids=[request.document_id],
            question=question,
            answer=answer,
            conversation_id=request.conversation_id
        )

        return {
            "question": question,
            "document_id": request.document_id,
            "conversation_id": conversation_id,
            "total_passages_retrieved": len(retrieved_results),
            **generated
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document follow-up failed: {str(error)}"
        )


# ==================================================
# COMPARISON FOLLOW-UPS
# ==================================================

@app.post("/compare-documents/follow-up")
def compare_documents_follow_up(
    request: CompareFollowUpRequest,
    identity=Depends(require_identity)
):
    try:
        document_records = validate_documents(
            request.document_ids,
            identity
        )

        question = request.question.strip()

        if request.conversation_id is not None:
            history = get_conversation_history(
                identity=identity,
                conversation_id=request.conversation_id,
                conversation_type="comparison",
                document_ids=request.document_ids
            )
        else:
            history = [
                {
                    "role": message.role,
                    "content": message.content
                }
                for message in request.conversation_history
            ]

        retrieval_query = generate_contextual_followup_query(
            question,
            history
        )

        document_results = {}

        per_document_top_k = max(
            2,
            min(
                5,
                (
                    request.top_k + len(request.document_ids) - 1
                ) // len(request.document_ids)
            )
        )

        for document_id in request.document_ids:
            retrieval = retrieve_relevant_passages(
                query=retrieval_query,
                identity=identity,
                top_k=per_document_top_k,
                document_ids=[document_id],
                max_passages=10
            )

            document_results[str(document_id)] = (
                retrieval["retrieved_results"]
            )

        # Interleave passages to avoid one document dominating context.
        retrieved_results = []

        max_per_document = max(
            (
                len(passages)
                for passages in document_results.values()
            ),
            default=0
        )

        for index in range(max_per_document):
            for document_id in request.document_ids:
                passages = document_results[str(document_id)]

                if index < len(passages):
                    retrieved_results.append(passages[index])

                if len(retrieved_results) >= 40:
                    break

            if len(retrieved_results) >= 40:
                break

        if not retrieved_results:
            answer = (
                "I couldn't find relevant information about "
                "this question in the selected documents."
            )

            conversation_id = save_conversation_turn(
                identity=identity,
                conversation_type="comparison",
                document_ids=request.document_ids,
                question=question,
                answer=answer,
                conversation_id=request.conversation_id
            )

            return {
                "question": question,
                "compared_document_ids": request.document_ids,
                "conversation_id": conversation_id,
                "total_passages_retrieved": 0,
                "answer": answer,
                "key_highlights": [],
                "sources": []
            }

        generated = generate_followup_answer(
            question=question,
            retrieved_results=retrieved_results,
            conversation_history=history
        )

        answer = generated.get("answer", "")

        conversation_id = save_conversation_turn(
            identity=identity,
            conversation_type="comparison",
            document_ids=request.document_ids,
            question=question,
            answer=answer,
            conversation_id=request.conversation_id
        )

        return {
            "question": question,
            "compared_document_ids": request.document_ids,
            "conversation_id": conversation_id,
            "document_filenames": {
                str(document_id): document_records[
                    document_id
                ]["filename"]
                for document_id in request.document_ids
            },
            "total_passages_retrieved": len(retrieved_results),
            **generated
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Comparison follow-up failed: {str(error)}"
        )


# ==================================================
# GENERAL DOCUMENT SUMMARIZATION
# ==================================================

@app.post("/summarize")
def summarize_text(
    request: SummarizeRequest,
    identity=Depends(require_identity)
):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty."
        )

    word_limit = (
        request.custom_word_limit
        if request.custom_word_limit is not None
        else request.word_limit
    )

    # The LLM service accepts "Paragraphs" or "Bullets".
    summary_format = (
        "Bullets"
        if request.format == "Bullet points"
        else "Paragraphs"
    )

    try:
        generated = generate_text_summary(
            text=text,
            word_limit=word_limit,
            summary_style=request.summary_style,
            output_format=summary_format
        )

        return {
            "message": "Text summarized successfully.",
            **generated
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
       print(
        f"SUMMARIZATION ERROR: {type(error).__name__}: {error}",
        flush=True
    )

       raise HTTPException(
        status_code=502,
        detail=f"Summarization failed: {str(error)}"
    )


# ==================================================
# HOME DASHBOARD
# ==================================================

@app.get("/dashboard")
def home_dashboard(identity=Depends(require_identity)):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        total = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM documents
            WHERE {owner_column} = ?
            """,
            (owner_id,)
        ).fetchone()[0]

        processed = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM documents
            WHERE {owner_column} = ?
              AND processing_status = 'processed'
            """,
            (owner_id,)
        ).fetchone()[0]

        pending = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM documents
            WHERE {owner_column} = ?
              AND processing_status != 'processed'
            """,
            (owner_id,)
        ).fetchone()[0]

        total_bytes = connection.execute(
            f"""
            SELECT COALESCE(SUM(file_size), 0)
            FROM documents
            WHERE {owner_column} = ?
            """,
            (owner_id,)
        ).fetchone()[0]

        saved_papers_count = connection.execute(
            f"""
            SELECT COUNT(*)
            FROM saved_papers
            WHERE {owner_column} = ?
            """,
            (owner_id,)
        ).fetchone()[0]

        document_type_rows = connection.execute(
            f"""
            SELECT
                LOWER(file_type) AS file_type,
                COUNT(*) AS document_count
            FROM documents
            WHERE {owner_column} = ?
              AND file_type IS NOT NULL
              AND TRIM(file_type) != ''
            GROUP BY LOWER(file_type)
            ORDER BY document_count DESC, file_type ASC
            """,
            (owner_id,)
        ).fetchall()

        document_type_distribution = [
            {
                "file_type": row["file_type"],
                "count": row["document_count"]
            }
            for row in document_type_rows
        ]

        recent = connection.execute(
            f"""
            SELECT
                id,
                filename,
                file_type,
                file_size,
                uploaded_at,
                processing_status
            FROM documents
            WHERE {owner_column} = ?
            ORDER BY uploaded_at DESC, id DESC
            LIMIT 5
            """,
            (owner_id,)
        ).fetchall()

        recent_activity = connection.execute(
            f"""
            SELECT
                id,
                event_type,
                title,
                description,
                entity_type,
                entity_id,
                created_at
            FROM activity_logs
            WHERE {owner_column} = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 5
            """,
            (owner_id,)
        ).fetchall()

    indexed_ids = set()

    try:
        owned_ids = {
            str(value)
            for value in get_owned_document_ids(identity)
        }

        all_indexed_ids = {
            str(value)
            for value in get_indexed_document_ids()
        }

        indexed_ids = owned_ids & all_indexed_ids

    except Exception as error:
        print(f"Could not retrieve indexed document IDs: {error}")

    return {
        "application": "InfoMiner",
        "statistics": {
            "total_documents": total,
            "processed_documents": processed,
            "pending_or_failed_documents": pending,
            "indexed_documents": len(indexed_ids),
            "saved_papers_count": saved_papers_count,
            "document_types_count": len(document_type_distribution),
            "document_type_distribution": document_type_distribution,
            "storage_bytes": int(total_bytes),
            "storage_megabytes": round(
                total_bytes / (1024 * 1024),
                2
            )
        },
        "recent_documents": [
            dict(row) for row in recent
        ],
        "recent_activity": [
            dict(row) for row in recent_activity
        ]
    }
@app.delete("/dashboard/recent-activity")
def clear_recent_activity(identity=Depends(require_identity)):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        cursor = connection.execute(
            f"""
            DELETE FROM activity_logs
            WHERE {owner_column} = ?
            """,
            (owner_id,)
        )

        deleted_count = cursor.rowcount

    return {
        "success": True,
        "message": "Recent activity cleared successfully.",
        "deleted_count": deleted_count
    }
# ==================================================
# SIMILARITY EXPLORER
# ==================================================

@app.post("/similarity-explorer")
def similarity_explorer(
    request: SimilarityExplorerRequest,
    identity=Depends(require_identity)
):
    try:
        validate_documents(
            request.document_ids,
            identity
        )

        result = find_related_works(
            request.document_ids,
            limit=request.limit,
            page=request.page,
            user_id=identity.get("user_id"),
            guest_id=identity.get("guest_id")
        )

        for paper in result.get("works", []):
            paper.pop("relevance_score", None)
            paper.pop("relevance", None)

        return result

    except HTTPException:
        raise

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAlex request failed: {str(error)}"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Similarity exploration failed: {str(error)}"
        )


# ==================================================
# SAVED PAPERS
# ==================================================

@app.post("/saved-papers")
def save_research_paper(
    request: SavePaperRequest,
    identity=Depends(require_identity)
):
    paper = request.model_dump()
    owner_column, owner_id = get_owner(identity)

    if owner_column == "user_id":
        result = save_paper(
            paper,
            user_id=owner_id
        )
    else:
        result = save_paper(
            paper,
            guest_id=owner_id
        )

    log_activity(
        identity=identity,
        event_type="paper_saved",
        title="Research paper saved",
        description=request.title,
        entity_type="saved_paper"
    )

    return result


@app.get("/saved-papers")
def list_saved_papers(identity=Depends(require_identity)):
    owner_column, owner_id = get_owner(identity)

    if owner_column == "user_id":
        papers = get_saved_papers(user_id=owner_id)
    else:
        papers = get_saved_papers(guest_id=owner_id)

    return {
        "total": len(papers),
        "papers": papers
    }


@app.delete("/saved-papers/{paper_id}")
def remove_saved_paper(
    paper_id: int,
    identity=Depends(require_identity)
):
    owner_column, owner_id = get_owner(identity)

    with get_connection() as connection:
        paper_row = connection.execute(
            f"""
            SELECT title
            FROM saved_papers
            WHERE id = ?
              AND {owner_column} = ?
            """,
            (paper_id, owner_id)
        ).fetchone()

    if owner_column == "user_id":
        deleted = delete_saved_paper(
            paper_id,
            user_id=owner_id
        )
    else:
        deleted = delete_saved_paper(
            paper_id,
            guest_id=owner_id
        )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Saved paper not found."
        )

    log_activity(
        identity=identity,
        event_type="paper_removed",
        title="Research paper removed",
        description=(
            paper_row["title"]
            if paper_row
            else f"Saved paper #{paper_id}"
        ),
        entity_type="saved_paper",
        entity_id=paper_id
    )

    return {
        "success": True,
        "message": "Paper removed from saved documents."
    }


# ==================================================
# SAVED DOCUMENTS COLLECTION
# ==================================================

@app.get("/saved-documents/collection")
def get_saved_documents_collection(
    collection: str = "all",
    identity=Depends(require_identity)
):
    if collection not in {
        "all",
        "uploaded",
        "saved_papers"
    }:
        raise HTTPException(
            status_code=400,
            detail="Invalid collection filter."
        )

    try:
        owner_column, owner_id = get_owner(identity)

        uploaded = []
        saved = []

        if collection in {"all", "uploaded"}:
            with get_connection() as connection:
                rows = connection.execute(
                    f"""
                    SELECT *
                    FROM documents
                    WHERE {owner_column} = ?
                    ORDER BY uploaded_at DESC
                    """,
                    (owner_id,)
                ).fetchall()

            uploaded = [
                {
                    **dict(row),
                    "record_type": "uploaded"
                }
                for row in rows
            ]

        if collection in {"all", "saved_papers"}:
            if owner_column == "user_id":
                papers = get_saved_papers(user_id=owner_id)
            else:
                papers = get_saved_papers(guest_id=owner_id)

            saved = [
                {
                    **paper,
                    "record_type": "saved_paper"
                }
                for paper in papers
            ]

        items = uploaded + saved

        items.sort(
            key=lambda item: (
                item.get("saved_at")
                or item.get("uploaded_at")
                or ""
            ),
            reverse=True
        )

        return {
            "collection": collection,
            "total": len(items),
            "items": items
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not retrieve document collection: "
                f"{str(error)}"
            )
        )


# ==================================================
# RESEARCH ANALYTICS
# ==================================================

@app.get("/api/research-analytics")
def research_analytics_api(identity=Depends(require_identity)):
    try:
        return get_research_analytics()

    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "Research analytics provider request failed: "
                f"{str(error)}"
            )
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Research analytics failed: {str(error)}"
        )