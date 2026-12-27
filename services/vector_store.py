
import re
import uuid

import chromadb
from sentence_transformers import CrossEncoder

from core.config import CHROMA_DIR


client = chromadb.PersistentClient(path=str(CHROMA_DIR))

collection = client.get_or_create_collection(
    name="infominer_documents",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# CROSS-ENCODER RERANKER
# --------------------------------------------------

RERANKER_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
_reranker = None


def get_reranker():
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            RERANKER_MODEL,
            max_length=256,
            device="cpu"
        )

    return _reranker


# --------------------------------------------------
# EMPTY RESULTS
# --------------------------------------------------

def empty_results():
    return {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }

def validate_owner(user_id=None, guest_id=None):
    """Ensure every document belongs to exactly one owner."""

    if (user_id is None) == (guest_id is None):
        raise ValueError(
            "Exactly one of user_id or guest_id must be provided."
        )


def get_owner_metadata(user_id=None, guest_id=None):
    validate_owner(user_id, guest_id)

    if user_id is not None:
        return {"user_id": int(user_id)}

    return {"guest_id": str(guest_id)}


def get_owner_filter(user_id=None, guest_id=None):
    return get_owner_metadata(user_id, guest_id)



# --------------------------------------------------
# STORE DOCUMENT CHUNKS
# --------------------------------------------------


def store_chunks(
    document_id,
    filename,
    chunks,
    embeddings,
    user_id=None,
    guest_id=None
):
    if not chunks:
        return 0

    validate_owner(user_id, guest_id)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count must match.")

    document_id = str(document_id)
    owner_metadata = get_owner_metadata(user_id, guest_id)

    ids = [
        f"doc_{document_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": i,
            **owner_metadata
        }
        for i in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    return len(chunks)


# --------------------------------------------------
# REPLACE DOCUMENT CHUNKS
# --------------------------------------------------


def replace_document_chunks(
    document_id,
    filename,
    chunks,
    embeddings,
    user_id=None,
    guest_id=None
):
    if not chunks:
        raise ValueError("Cannot index an empty document.")

    validate_owner(user_id, guest_id)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count must match.")

    document_id = str(document_id)
    temporary_id = f"temporary_{uuid.uuid4().hex}"

    old_results = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas", "embeddings"]
    )

    old_ids = old_results["ids"]
    old_documents = old_results["documents"] or []
    old_metadatas = old_results["metadatas"] or []
    old_embeddings = old_results["embeddings"]

    store_chunks(
        document_id=temporary_id,
        filename=filename,
        chunks=chunks,
        embeddings=embeddings,
        user_id=user_id,
        guest_id=guest_id
    )

    try:
        if old_ids:
            collection.delete(ids=old_ids)

        store_chunks(
            document_id=document_id,
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
            user_id=user_id,
            guest_id=guest_id
        )

        delete_document_chunks(temporary_id)

        return len(chunks)

    except Exception:
        try:
            delete_document_chunks(document_id)
        except Exception:
            pass

        if old_ids:
            try:
                collection.add(
                    ids=old_ids,
                    documents=old_documents,
                    metadatas=old_metadatas,
                    embeddings=old_embeddings.tolist()
                )
            except Exception as restore_error:
                raise RuntimeError(
                    "Re-indexing failed and restoring old chunks "
                    f"also failed: {restore_error}"
                )

        raise

    finally:
        try:
            delete_document_chunks(temporary_id)
        except Exception:
            pass


# --------------------------------------------------
# GET INDEXED DOCUMENT IDS
# --------------------------------------------------


def get_indexed_document_ids(user_id=None, guest_id=None):
    if user_id is None and guest_id is None:
        return []

    owner_filter = get_owner_filter(user_id, guest_id)

    results = collection.get(
        where=owner_filter,
        include=["metadatas"]
    )

    document_ids = {
        metadata["document_id"]
        for metadata in results["metadatas"]
        if metadata
        and metadata.get("document_id") is not None
        and not metadata["document_id"].startswith("temporary_")
    }

    def sort_key(value):
        try:
            return (0, int(value))
        except (ValueError, TypeError):
            return (1, str(value))

    return sorted(document_ids, key=sort_key)


# --------------------------------------------------
# LOW-INFORMATION CONTENT FILTER
# --------------------------------------------------

def is_low_information_chunk(content):
    if not content:
        return True

    normalized = re.sub(
        r"\s+",
        " ",
        content.strip()
    ).lower()

    if len(normalized) < 60:
        return True

    analysis_text = re.sub(
        r"ips academy.*?20\d{2}[-–]\d{2,4}",
        "",
        normalized
    )

    analysis_text = re.sub(
        r"chameli devi public school.*?worksheet",
        "",
        analysis_text
    ).strip()

    if len(analysis_text) < 60:
        return True

    cover_patterns = [
        r"lab manual",
        r"case study name",
        r"enrollment no",
        r"class roll no",
        r"submitted to",
        r"submitted by"
    ]

    cover_matches = sum(
        bool(re.search(pattern, normalized))
        for pattern in cover_patterns
    )

    if cover_matches >= 2:
        return True

    outcome_labels = re.findall(
        r"\b(?:po|peo|pso)\s*\d+\s*\.",
        normalized
    )

    if len(outcome_labels) >= 3:
        return True

    administrative_patterns = [
        r"\bvision of the (department|institute)\b",
        r"\bmission of the (department|institute)\b",
        r"\bprogram education objectives\b",
        r"\bprogram outcomes\b",
        r"\blaboratory regulations\b",
        r"\bsafety rules\b",
        r"\benrollment no\b",
        r"\bwebsite\s*:",
        r"\be-mail\s*:"
    ]

    if any(
        re.search(pattern, normalized)
        for pattern in administrative_patterns
    ):
        return True

    index_indicators = [
        "index",
        "experiment name",
        "signature",
        "date",
        "grade"
    ]

    if sum(
        indicator in normalized
        for indicator in index_indicators
    ) >= 3:
        return True

    return False


# --------------------------------------------------
# DUPLICATE RESULT DETECTION
# --------------------------------------------------

def calculate_text_overlap(text_a, text_b):
    words_a = set(re.findall(r"\w+", text_a.lower()))
    words_b = set(re.findall(r"\w+", text_b.lower()))

    if not words_a or not words_b:
        return 0

    return len(words_a & words_b) / len(words_a | words_b)


def is_duplicate_result(candidate, selected_results):
    for selected in selected_results:

        # Only compare chunks from the same document.
        if (
            candidate["document_id"]
            != selected["document_id"]
        ):
            continue

        overlap = calculate_text_overlap(
            candidate["document"],
            selected["document"]
        )

        # A higher threshold avoids discarding
        # different passages discussing related topics.
        if overlap >= 0.92:
            return True

    return False


# --------------------------------------------------
# CROSS-ENCODER RERANKING
# --------------------------------------------------

def rerank_results(query, candidates):
    if not candidates:
        return []

    reranker = get_reranker()

    pairs = [
        (query, candidate["document"])
        for candidate in candidates
    ]

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    candidates.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return candidates


# --------------------------------------------------
# SEMANTIC SEARCH + RERANKING
# --------------------------------------------------


def search_similar_chunks(
    query_embedding,
    top_k=5,
    document_ids=None,
    query=None,
    user_id=None,
    guest_id=None
):
    validate_owner(user_id, guest_id)

    if collection.count() == 0:
        return empty_results()

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    query = query.strip()
    owner_filter = get_owner_filter(user_id, guest_id)

    if document_ids is None:
        selected_document_ids = get_indexed_document_ids(
            user_id=user_id,
            guest_id=guest_id
        )
    else:
        selected_document_ids = list(dict.fromkeys(
            str(document_id)
            for document_id in document_ids
        ))

    if not selected_document_ids:
        return empty_results()

    all_results = []
    candidate_k = max(top_k * 4, 20)

    for document_id in selected_document_ids:

        document_filter = {
            "$and": [
                {"document_id": document_id},
                owner_filter
            ]
        }

        document_data = collection.get(
            where=document_filter,
            include=["metadatas"]
        )

        document_chunk_count = len(document_data["ids"])

        if document_chunk_count == 0:
            continue

        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(candidate_k, document_chunk_count),
            where=document_filter,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        for chunk_id, content, metadata, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            if is_low_information_chunk(content):
                continue

            all_results.append({
                "id": chunk_id,
                "document": content,
                "metadata": metadata,
                "distance": distance,
                "document_id": document_id
            })

    if not all_results:
        return empty_results()

    all_results = rerank_results(query, all_results)

    best_per_document = {}

    for result in all_results:
        document_id = result["document_id"]

        if document_id not in best_per_document:
            best_per_document[document_id] = result

    selected_results = sorted(
        best_per_document.values(),
        key=lambda item: item["rerank_score"],
        reverse=True
    )[:top_k]

    selected_ids = {
        result["id"]
        for result in selected_results
    }

    for result in all_results:

        if len(selected_results) >= top_k:
            break

        if result["id"] in selected_ids:
            continue

        if is_duplicate_result(result, selected_results):
            continue

        selected_results.append(result)
        selected_ids.add(result["id"])

    selected_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return {
        "ids": [[item["id"] for item in selected_results]],
        "documents": [[item["document"] for item in selected_results]],
        "metadatas": [[item["metadata"] for item in selected_results]],
        "distances": [[item["distance"] for item in selected_results]]
    }



# --------------------------------------------------
# GET ALL CHUNKS OF A DOCUMENT
# --------------------------------------------------


def get_document_chunks(
    document_id,
    user_id=None,
    guest_id=None
):
    validate_owner(user_id, guest_id)

    document_filter = {
        "$and": [
            {"document_id": str(document_id)},
            get_owner_filter(user_id, guest_id)
        ]
    }

    results = collection.get(
        where=document_filter,
        include=["documents", "metadatas"]
    )

    chunks = []

    for content, metadata in zip(
        results["documents"],
        results["metadatas"]
    ):
        chunks.append({
            "content": content,
            "filename": metadata.get(
                "filename",
                "Unknown document"
            ),
            "document_id": metadata.get("document_id"),
            "chunk_index": metadata.get("chunk_index")
        })

    chunks.sort(
        key=lambda item: (
            item["chunk_index"]
            if item["chunk_index"] is not None
            else -1
        )
    )

    return chunks


# --------------------------------------------------
# DELETE DOCUMENT CHUNKS
# --------------------------------------------------

def delete_document_chunks(document_id):
    collection.delete(
        where={"document_id": str(document_id)}
    )
