
import re
from services.llm_service import generate_llm_answer
from services.embedding_service import (
    generate_embeddings,
    generate_single_embedding
)

from services.vector_store import get_document_chunks


# ==================================================
# COURSE OUTCOME EXTRACTION
# ==================================================

def is_course_outcome_query(query):
    return bool(
        re.search(r"\bcourse outcomes?\b", query, re.IGNORECASE)
        or re.search(r"\bcos\b", query, re.IGNORECASE)
        or re.search(r"\bco[1-5]\b", query, re.IGNORECASE)
    )


def extract_course_outcomes(retrieved_results):
    document_ids = list(dict.fromkeys(
        str(result["document_id"])
        for result in retrieved_results
        if result.get("document_id") is not None
    ))

    outcomes_by_code = {}

    for document_id in document_ids:
        for chunk in get_document_chunks(document_id):
            content = chunk["content"]

            page_match = re.search(
                r"\[Page (\d+)\]",
                content
            )

            page_number = (
                int(page_match.group(1))
                if page_match else None
            )

            content = re.sub(
                r"\[Page \d+\]",
                "",
                content
            )

            matches = re.findall(
                r"\b(CO\d+)\s*\.\s*(.*?)(?=\bCO\d+\s*\.|$)",
                content,
                flags=re.IGNORECASE | re.DOTALL
            )

            for code, outcome_text in matches:
                outcome_text = re.sub(
                    r"\s+",
                    " ",
                    outcome_text
                ).strip().strip(" .")

                if len(outcome_text) < 15:
                    continue

                code = code.upper()

                candidate = {
                    "code": code,
                    "text": f"{code}. {outcome_text}.",
                    "filename": chunk["filename"],
                    "document_id": chunk["document_id"],
                    "chunk_index": chunk["chunk_index"],
                    "page": page_number
                }

                existing = outcomes_by_code.get(code)

                if (
                    existing is None
                    or len(candidate["text"]) > len(existing["text"])
                ):
                    outcomes_by_code[code] = candidate

    return sorted(
        outcomes_by_code.values(),
        key=lambda item: int(
            re.search(r"\d+", item["code"]).group()
        )
    )


# ==================================================
# SENTENCE EXTRACTION
# ==================================================

def extract_sentences(retrieved_results):
    candidates = []

    for result in retrieved_results:
        content = result.get("content", "")

        page_match = re.search(
            r"\[Page (\d+)\]",
            content
        )

        page_number = (
            int(page_match.group(1))
            if page_match else None
        )

        content = re.sub(
            r"\[Page \d+\]",
            "",
            content
        )

        metadata = {
            "filename": result.get(
                "filename",
                "Unknown document"
            ),
            "document_id": result.get("document_id"),
            "chunk_index": result.get("chunk_index"),
            "page": page_number
        }

        sentences = split_into_sentences(content)

        for sentence in sentences:
            if len(sentence) < 30:
                continue

            if re.match(
                r"^CO\d+\.",
                sentence,
                re.IGNORECASE
            ):
                continue

            candidates.append({
                "text": sentence,
                **metadata
            })

    return candidates


def split_into_sentences(content):
    content = re.sub(
        r"\[Page \d+\]",
        "",
        content
    )

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        content
    )

    cleaned = []

    for sentence in sentences:
        sentence = re.sub(
            r"\s+",
            " ",
            sentence
        ).strip()

        if len(sentence) >= 20:
            cleaned.append(sentence)

    return cleaned


# ==================================================
# DUPLICATE REMOVAL
# ==================================================

def calculate_text_similarity(text_a, text_b):
    words_a = set(
        re.findall(r"\w+", text_a.lower())
    )

    words_b = set(
        re.findall(r"\w+", text_b.lower())
    )

    union = words_a | words_b

    if not union:
        return 0

    return len(words_a & words_b) / len(union)


def remove_duplicates(candidates, threshold=0.85):
    unique_candidates = []

    for candidate in candidates:
        duplicate = any(
            calculate_text_similarity(
                candidate["text"],
                existing["text"]
            ) >= threshold
            for existing in unique_candidates
        )

        if not duplicate:
            unique_candidates.append(candidate)

    return unique_candidates


# ==================================================
# QUERY KEYWORD EXTRACTION
# ==================================================

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "what", "which", "who", "where", "when", "why",
    "how", "does", "do", "did", "can", "could",
    "would", "should", "and", "or", "of", "in",
    "on", "at", "to", "for", "from", "with",
    "by", "about", "these", "those", "this", "that",
    "their", "its", "each", "all", "across",
    "discussed", "described", "explain", "identify",
    "summarize", "summary", "important", "main",
    "concepts", "information", "document", "documents"
}


def extract_query_keywords(query):
    words = re.findall(
        r"[a-zA-Z0-9]+",
        query.lower()
    )

    return {
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 2
    }


# ==================================================
# QUERY-AWARE SENTENCE RANKING
# ==================================================

def rank_sentences(query, candidates):
    if not candidates:
        return []

    query_embedding = generate_single_embedding(query)

    sentences = [
        candidate["text"]
        for candidate in candidates
    ]

    sentence_embeddings = generate_embeddings(
        sentences
    )

    query_keywords = extract_query_keywords(query)

    scored_candidates = []

    for candidate, embedding in zip(
        candidates,
        sentence_embeddings
    ):
        cosine_score = float(
            embedding @ query_embedding
        )

        sentence_words = set(
            re.findall(
                r"[a-zA-Z0-9]+",
                candidate["text"].lower()
            )
        )

        keyword_overlap = (
            len(query_keywords & sentence_words)
            / len(query_keywords)
            if query_keywords else 0
        )

        combined_score = (
            0.75 * cosine_score
            + 0.25 * keyword_overlap
        )

        candidate["relevance_score"] = round(
            combined_score,
            4
        )

        candidate["cosine_similarity"] = round(
            cosine_score,
            4
        )

        scored_candidates.append(candidate)

    return sorted(
        scored_candidates,
        key=lambda item: item["relevance_score"],
        reverse=True
    )



# --------------------------------------------------
# GENERIC ALGORITHM AND APPLICATION EXTRACTION
# --------------------------------------------------


def build_algorithm_answer(
    query,
    retrieved_results,
    max_sentences=10
):
    # --------------------------------------------------
    # 1. Retrieve all chunks from the relevant documents
    # --------------------------------------------------

    document_ids = list(dict.fromkeys(
        result.get("document_id")
        for result in retrieved_results
        if result.get("document_id") is not None
    ))

    if not document_ids:
        return None

    all_chunks = []

    for document_id in document_ids:
        all_chunks.extend(
            get_document_chunks(document_id)
        )

    if not all_chunks:
        return None

    # --------------------------------------------------
    # 2. Extract sentences with their source information
    # --------------------------------------------------

    document_sentences = []

    for chunk in all_chunks:
        content = chunk.get("content", "")

        page_match = re.search(
            r"\[Page (\d+)\]",
            content
        )

        page_number = (
            int(page_match.group(1))
            if page_match else None
        )

        content = re.sub(
            r"\[Page \d+\]",
            "",
            content
        ).strip()

        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            content
        )

        for sentence_index, sentence in enumerate(sentences):
            sentence = re.sub(
                r"\s+",
                " ",
                sentence
            ).strip()

            words = sentence.split()

            if len(words) < 5:
                continue

            if re.match(
                r"^(module|chapter|unit|case study|conclusion)\s*\d*\b",
                sentence,
                flags=re.IGNORECASE
            ):
                continue

            document_sentences.append({
                "text": sentence,
                "filename": chunk.get("filename"),
                "document_id": chunk.get("document_id"),
                "chunk_index": chunk.get("chunk_index"),
                "page": page_number,
                "sentence_index": sentence_index
            })

    if not document_sentences:
        return None

    # --------------------------------------------------
    # 3. Identify algorithm-related sentences dynamically
    # --------------------------------------------------

    algorithm_pattern = re.compile(
        r"\b("
        r"algorithm|algorithms|"
        r"method|methods|"
        r"technique|techniques|"
        r"approach|approaches|"
        r"coding|"
        r"search|searching|"
        r"sorting|sort|"
        r"optimization|optimisation|"
        r"programming"
        r")\b",
        flags=re.IGNORECASE
    )

    anchor_indices = [
        index
        for index, item in enumerate(document_sentences)
        if algorithm_pattern.search(item["text"])
    ]

    if not anchor_indices:
        return None

    # --------------------------------------------------
    # 4. Build local context around each algorithm mention
    # --------------------------------------------------

    context_candidates = []

    for index in anchor_indices:
        anchor = document_sentences[index]

        related_sentences = []

        for neighbor_index in range(
            max(0, index - 2),
            min(len(document_sentences), index + 3)
        ):
            neighbor = document_sentences[neighbor_index]

            # Do not mix content from different documents.
            if (
                neighbor["document_id"]
                != anchor["document_id"]
            ):
                continue

            # Keep context within the same or adjacent chunks.
            if abs(
                (neighbor["chunk_index"] or 0)
                - (anchor["chunk_index"] or 0)
            ) > 1:
                continue

            related_sentences.append(neighbor)

        if not related_sentences:
            continue

        # Remove repeated sentences while preserving their order.
        unique_sentences = []

        for item in related_sentences:
            if not any(
                calculate_text_similarity(
                    item["text"],
                    existing["text"]
                ) >= 0.85
                for existing in unique_sentences
            ):
                unique_sentences.append(item)

        context_text = " ".join(
            item["text"]
            for item in unique_sentences
        )

        # Avoid returning context that does not contain
        # the original algorithm-related sentence.
        if not algorithm_pattern.search(context_text):
            continue

        context_candidates.append({
            "text": context_text,
            "filename": anchor["filename"],
            "document_id": anchor["document_id"],
            "chunk_index": anchor["chunk_index"],
            "page": anchor["page"],
            "type": "algorithm_application"
        })

    if not context_candidates:
        return None

    # --------------------------------------------------
    # 5. Remove duplicate and overlapping contexts
    # --------------------------------------------------

    context_candidates = remove_duplicates(
        context_candidates,
        threshold=0.65
    )

    # --------------------------------------------------
    # 6. Rank complete contexts instead of isolated sentences
    # --------------------------------------------------

    ranked = rank_sentences(
        query,
        context_candidates
    )

    if not ranked:
        return None

    selected = ranked[:max_sentences]

    # Preserve document order in the final answer.
    selected.sort(
        key=lambda item: (
            item["document_id"] or -1,
            item["chunk_index"] or -1,
            item["page"] or -1
        )
    )

    # --------------------------------------------------
    # 7. Generate answer, highlights and sources
    # --------------------------------------------------

    answer = "\n\n".join(
        item["text"]
        for item in selected
    )

    highlights = [
        {
            "text": item["text"],
            "filename": item["filename"],
            "page": item["page"],
            "relevance_score": item["relevance_score"]
        }
        for item in ranked[:max_sentences]
    ]

    sources = collect_sources(selected)

    return {
        "answer": answer,
        "key_highlights": highlights,
        "sources": sources
    }


# ==================================================
# SOURCE COLLECTION
# ==================================================

def collect_sources(selected_candidates):
    sources = []

    for item in selected_candidates:
        source = {
            "filename": item["filename"],
            "document_id": item["document_id"],
            "page": item["page"]
        }

        if source not in sources:
            sources.append(source)

    return sources


# ==================================================
# GROUNDED ANSWER GENERATION
# ==================================================


def generate_grounded_answer(
    query,
    retrieved_results,
    max_sentences=5
):
    if not retrieved_results:
        return {
            "answer": "No relevant information was found.",
            "key_highlights": [],
            "sources": []
        }

    # Preserve dedicated course outcome extraction.
    if is_course_outcome_query(query):
        outcomes = extract_course_outcomes(
            retrieved_results
        )

        if outcomes:
            answer = "\n".join(
                item["text"]
                for item in outcomes
            )

            highlights = [
                {
                    "text": item["text"],
                    "filename": item["filename"],
                    "page": item["page"],
                    "relevance_score": 1.0
                }
                for item in outcomes
            ]

            sources = collect_sources(outcomes)

            return {
                "answer": answer,
                "key_highlights": highlights,
                "sources": sources
            }

    # Use LLM generation for other questions.
    return generate_llm_answer(
        query=query,
        retrieved_results=retrieved_results,
        max_sentences=max_sentences
    )
