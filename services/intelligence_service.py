
import re
import time
from collections import Counter

import requests
import math
from services.vector_store import get_document_chunks
import time
from datetime import date, datetime, timedelta, timezone

import requests
import os


OPENALEX_API = "https://api.openalex.org/works"
CROSSREF_API = "https://api.crossref.org/works"
USER_AGENT = "InfoMiner/1.0 (mailto:infominer@example.com)"
_RESEARCH_ANALYTICS_CACHE = None
_RESEARCH_ANALYTICS_CACHE_TIME = 0
RESEARCH_ANALYTICS_CACHE_SECONDS = 7200

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else",
    "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "without", "as", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "its",
    "their", "they", "them", "we", "our", "you", "your",
    "which", "who", "what", "when", "where", "how", "why",
    "can", "could", "may", "might", "will", "would", "should",
    "using", "use", "used", "based", "approach", "method",
    "methods", "technique", "techniques", "study", "studies",
    "paper", "research", "review", "introduction", "conclusion",
    "chapter", "section", "example", "examples", "case",
    "include", "includes", "including", "also", "such", "etc",
    "data", "problem", "problems", "algorithm", "algorithms",
    "system", "systems", "search", "searching", "performance",
    "dataset", "datasets", "optimal", "optimum", "solution",
    "solutions", "application", "applications", "analysis",
    "analyses", "analytical", "result", "results",
    "implementation", "implementations", "different",
    "various", "new", "general", "efficient", "effective",
    "advanced", "based", "approaches", "techniques"
}

TECHNICAL_PHRASES = [
    "branch and bound",
    "branch and price",
    "dynamic programming",
    "divide and conquer",
    "greedy algorithms",
    "greedy algorithm",
    "backtracking algorithms",
    "backtracking algorithm",
    "graph coloring",
    "graph algorithms",
    "binary search tree",
    "optimal binary search tree",
    "binary search",
    "knapsack problem",
    "knapsack",
    "multistage graph",
    "minimum spanning tree",
    "shortest path",
    "time complexity",
    "computational complexity",
    "space complexity",
    "linear programming",
    "integer programming",
    "network flow",
    "tree decomposition",
    "parallel algorithms",
    "sorting algorithms",
    "sorting algorithm",
    "string matching",
    "approximation algorithms",
    "approximation algorithm",
    "machine learning",
    "deep learning",
    "neural networks",
    "neural network",
    "natural language processing",
    "data mining",
    "database management",
    "operating systems",
    "computer networks"
]

INFORMATIVE_TERMS = {
    "programming", "graph", "graphs", "coloring", "knapsack",
    "backtracking", "greedy", "binary", "tree", "trees",
    "complexity", "optimization", "optimisation", "parallel",
    "scheduling", "sorting", "flow", "multistage", "search",
    "decomposition", "approximation", "integer", "linear",
    "network", "neural", "machine", "learning", "database",
    "compiler", "cryptography", "classification", "clustering",
    "regression", "prediction", "forecasting", "security",
    "distributed", "cloud", "wireless", "protocol"
}

REFERENCE_TERMS = {
    "encyclopedia", "encyclopaedia", "dictionary",
    "handbook", "glossary", "bibliography", "index"
}


def _tokenize(text):
    """Convert text into normalized word tokens."""
    if not text:
        return []

    return re.findall(r"[a-zA-Z][a-zA-Z0-9-]*", text.lower())


def _contains_phrase(text, phrase):
    """Check for a complete phrase rather than a partial substring."""
    if not text or not phrase:
        return False

    pattern = r"(?<![a-zA-Z0-9])" + re.escape(phrase.lower()) + r"(?![a-zA-Z0-9])"
    return re.search(pattern, text.lower()) is not None


def _extract_keywords(text, limit=12):
    """
    Extract meaningful technical topics.

    Known technical phrases are prioritized. Generic words and weak
    automatically generated phrases are excluded.
    """
    if not text:
        return []

    normalized = re.sub(r"\s+", " ", text.lower())
    tokens = _tokenize(normalized)
    token_counts = Counter(
        token for token in tokens
        if token not in STOP_WORDS and len(token) > 2
    )

    phrase_counts = Counter()

    for phrase in TECHNICAL_PHRASES:
        count = len(re.findall(
            r"(?<![a-zA-Z0-9])" + re.escape(phrase) + r"(?![a-zA-Z0-9])",
            normalized
        ))

        if count:
            phrase_counts[phrase] = count * 3.0

    # Generate selective bigrams and trigrams.
    for size in (3, 2):
        for index in range(len(tokens) - size + 1):
            phrase_tokens = tokens[index:index + size]

            if any(token in STOP_WORDS for token in phrase_tokens):
                continue

            if not any(token in INFORMATIVE_TERMS for token in phrase_tokens):
                continue

            phrase = " ".join(phrase_tokens)

            # Do not add a phrase already represented by a known topic.
            if any(
                phrase in known or known in phrase
                for known in TECHNICAL_PHRASES
            ):
                continue

            phrase_counts[phrase] += 1.0

    # Add informative individual terms.
    for token, count in token_counts.items():
        if token in INFORMATIVE_TERMS:
            phrase_counts[token] += count * 0.5

    ranked = sorted(
        phrase_counts.items(),
        key=lambda item: (item[1], len(item[0])),
        reverse=True
    )

    selected = []

    for phrase, _ in ranked:
        # Avoid returning both a broad phrase and its contained variant.
        if any(
            phrase in existing or existing in phrase
            for existing in selected
        ):
            continue

        selected.append(phrase)

        if len(selected) >= limit:
            break

    return selected


def _request_openalex(query, limit=50, page=1):
    params = {
        "search": query,
        "per-page": min(max(limit, 1), 50),
        "page": max(page, 1),
        "sort": "relevance_score:desc",
        "select": (
            "id,doi,title,publication_year,publication_date,type,"
            "cited_by_count,authorships,primary_location,open_access,topics"
        )
    }

    headers = {"User-Agent": USER_AGENT}

    for attempt in range(3):
        try:
            response = requests.get(
                OPENALEX_API,
                params=params,
                headers=headers,
                timeout=25
            )

            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue

            response.raise_for_status()
            return response.json().get("results", [])

        except requests.RequestException:
            if attempt == 2:
                raise

            time.sleep(2 * (attempt + 1))

    return []

def _request_crossref(query, limit=50, offset=0):
    params = {
        "query": query,
        "rows": min(max(limit, 1), 50),
        "offset": offset,
        "select": (
            "DOI,title,author,published,published-print,"
            "published-online,type,container-title,URL,is-referenced-by-count"
        )
    }

    headers = {"User-Agent": USER_AGENT}

    for attempt in range(3):
        try:
            response = requests.get(
                CROSSREF_API,
                params=params,
                headers=headers,
                timeout=25
            )

            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue

            response.raise_for_status()
            return response.json().get("message", {}).get("items", [])

        except requests.RequestException:
            if attempt == 2:
                raise

            time.sleep(2 * (attempt + 1))

    return []

def _get_document_text(document_id):
    """Retrieve indexed chunks belonging to a document."""
    chunks = get_document_chunks(document_id)

    if not chunks:
        return ""

    return " ".join(
        chunk.get("content", "")
        for chunk in chunks
        if chunk.get("content")
    )



def get_document_topic_profile(document_ids, user_id=None, guest_id=None):
    """Extract topics from each selected document and combine them."""
    selected_documents = []
    combined_topics = Counter()

    for document_id in document_ids:
        chunks = get_document_chunks(
            document_id,
            user_id=user_id,
            guest_id=guest_id
        )

        if not chunks:
            continue

        filename = chunks[0].get("filename", f"Document {document_id}")

        document_text = " ".join(
            chunk.get("content", "")
            for chunk in chunks
            if chunk.get("content")
        )

        topics = _extract_keywords(document_text, limit=12)

        selected_documents.append({
            "document_id": document_id,
            "filename": filename,
            "topics": topics
        })

        for rank, topic in enumerate(topics):
            combined_topics[topic] += 1.0 / (rank + 1)

    derived_topics = [
        topic
        for topic, _ in combined_topics.most_common(10)
    ]

    return selected_documents, derived_topics



def _build_search_query(topics):
    """Build a concise external research search query."""
    return " ".join(topics[:7])


def _format_openalex_results(works):
    """Normalize OpenAlex records into the application response format."""
    formatted = []

    for work in works:
        authors = []

        for authorship in work.get("authorships", []):
            author = authorship.get("author", {}).get("display_name")

            if author:
                authors.append(author)

        primary_location = work.get("primary_location") or {}
        source = primary_location.get("source") or {}

        open_access = work.get("open_access") or {}

        topics = [
            topic.get("display_name")
            for topic in work.get("topics", [])
            if topic.get("display_name")
        ]

        doi = work.get("doi")

        formatted.append({
            "title": work.get("title") or "Untitled",
            "authors": authors,
            "publication_year": work.get("publication_year"),
            "publication_date": work.get("publication_date"),
            "type": work.get("type"),
            "cited_by_count": work.get("cited_by_count", 0),
            "venue": source.get("display_name"),
            "doi": doi,
            "openalex_url": work.get("id"),
            "source_url": work.get("id"),
            "landing_page_url": (
                primary_location.get("landing_page_url")
                or doi
                or work.get("id")
            ),
            "is_open_access": open_access.get("is_oa"),
            "topics": topics
        })

    return formatted


def _format_crossref_results(works):
    """Normalize Crossref records into the application response format."""
    formatted = []

    for work in works:
        titles = work.get("title") or []
        title = titles[0] if titles else "Untitled"

        authors = []

        for author in work.get("author", []):
            name = " ".join(
                part for part in [
                    author.get("given"),
                    author.get("family")
                ]
                if part
            )

            if name:
                authors.append(name)

        date_parts = None

        for date_field in (
            "published",
            "published-print",
            "published-online"
        ):
            date_data = work.get(date_field, {})
            date_parts = date_data.get("date-parts")

            if date_parts:
                break

        publication_year = None
        publication_date = None

        if date_parts and date_parts[0]:
            parts = date_parts[0]
            publication_year = parts[0]

            if len(parts) >= 3:
                publication_date = (
                    f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
                )
            elif len(parts) == 2:
                publication_date = f"{parts[0]:04d}-{parts[1]:02d}"

        doi_value = work.get("DOI")
        doi = f"https://doi.org/{doi_value}" if doi_value else None

        containers = work.get("container-title") or []

        formatted.append({
            "title": title,
            "authors": authors,
            "publication_year": publication_year,
            "publication_date": publication_date,
            "type": work.get("type"),
            "cited_by_count": work.get("is-referenced-by-count", 0),
            "venue": containers[0] if containers else None,
            "doi": doi,
            "openalex_url": None,
            "source_url": doi or work.get("URL"),
            "landing_page_url": work.get("URL") or doi,
            "is_open_access": None,
            "topics": []
        })

    return formatted


def _get_topic_matches(work, topics):
    """
    Separate exact title matches from broad metadata matches.

    This distinction prevents generic OpenAlex topic categories from
    outweighing a publication's actual title.
    """
    title = (work.get("title") or "").lower()
    metadata_topics = " ".join(work.get("topics") or []).lower()

    exact_title_matches = []
    metadata_matches = []

    for topic in topics:
        topic = topic.lower().strip()

        if not topic:
            continue

        if _contains_phrase(title, topic):
            exact_title_matches.append(topic)

        elif _contains_phrase(metadata_topics, topic):
            metadata_matches.append(topic)

    return exact_title_matches, metadata_matches


def _calculate_relevance(work, topics):
    """
    Calculate a ranking score.

    Exact title matches receive the highest weight.
    Multiple distinct title matches receive an additional bonus.
    Broad metadata matches receive only a small contribution.
    """
    title = (work.get("title") or "").lower()
    metadata_topics = " ".join(work.get("topics") or []).lower()

    exact_matches, metadata_matches = _get_topic_matches(work, topics)

    score = 0.0

    # Exact technical phrase matches in the title.
    score += len(exact_matches) * 5.0

    # Reward papers that connect multiple selected concepts.
    if len(exact_matches) >= 2:
        score += min((len(exact_matches) - 1) * 2.0, 6.0)

    # Broad OpenAlex topic matches have much lower importance.
    score += len(metadata_matches) * 0.6

    # A title containing a meaningful individual topic can still match.
    matched_words = set()

    for topic in topics:
        topic_tokens = [
            token for token in _tokenize(topic)
            if token not in STOP_WORDS
        ]

        if len(topic_tokens) != 1:
            continue

        token = topic_tokens[0]

        if _contains_phrase(title, token):
            matched_words.add(token)

    # Avoid counting words already represented by exact phrases.
    exact_words = set()

    for phrase in exact_matches:
        exact_words.update(_tokenize(phrase))

    additional_words = matched_words - exact_words
    score += min(len(additional_words) * 0.8, 2.4)

    # Small metadata bonuses only.
    if work.get("doi"):
        score += 0.15

    if work.get("publication_year"):
        score += 0.1

    # Penalize broad, reference-like titles.
    if len(title) > 220:
        score -= 1.5

    if title.count(";") >= 3:
        score -= 2.0

    if _is_reference_entry(work):
        score -= 5.0

    return round(max(score, 0.0), 2)


def _is_reference_entry(work):
    """Identify broad encyclopedia and reference-style records."""
    title = (work.get("title") or "").lower()
    venue = (work.get("venue") or "").lower()
    combined = f"{title} {venue}"

    if any(_contains_phrase(combined, term) for term in REFERENCE_TERMS):
        if len(title) > 100:
            return True

    if len(title) > 220 and title.count(";") >= 2:
        return True

    if any(
        _contains_phrase(title, term)
        for term in ("encyclopedia chapter", "dictionary entry")
    ):
        return True

    return False


def _get_relevance_label(score):
    """Convert ranking score into a relevance category."""
    if score >= 8:
        return "High"

    if score >= 4:
        return "Moderate"

    return "Low"


def _rank_and_filter_works(works, topics, limit=15):
    """
    Score, deduplicate, and rank external research results.

    Weak matches are removed instead of being returned simply to fill
    the requested result count.
    """
    unique_works = {}
    
    for work in works:
        doi = (work.get("doi") or "").lower().strip()
        title = re.sub(
            r"\s+",
            " ",
            (work.get("title") or "").lower()
        ).strip()

        unique_key = doi or title

        if not unique_key or unique_key == "untitled":
            continue

        if unique_key not in unique_works:
            unique_works[unique_key] = work

    ranked = []

    for work in unique_works.values():
        if _is_reference_entry(work):
            continue

        score = _calculate_relevance(work, topics)

        work["relevance_score"] = score
        work["relevance"] = _get_relevance_label(score)

        ranked.append(work)

    ranked.sort(
        key=lambda item: (
            item["relevance_score"],
            item.get("publication_year") or 0,
            item.get("cited_by_count") or 0
        ),
        reverse=True
    )

    # Require at least one meaningful title or metadata match.
    # A metadata-only result must not be treated as a strong match.
    filtered = []

    for work in ranked:
        exact_matches, metadata_matches = _get_topic_matches(work, topics)

        if exact_matches:
            if work["relevance_score"] >= 3.0:
                filtered.append(work)

        elif metadata_matches and work["relevance_score"] >= 2.0:
            filtered.append(work)

    return filtered[:limit]


def find_related_works(
    document_ids,
    limit=15,
    page=1,
    user_id=None,
    guest_id=None
):
    """
    Find external research related to selected saved documents.

    Fetches multiple batches from OpenAlex and uses Crossref
    to supplement results when fewer than the requested number
    of relevant papers are found.
    """

    if (user_id is None) == (guest_id is None):
         raise ValueError(
        "Exactly one of user_id or guest_id must be provided."
    )

    selected_documents, derived_topics = get_document_topic_profile(
    document_ids,
    user_id=user_id,
    guest_id=guest_id
)

    if not selected_documents:
        return {
            "selected_documents": [],
            "derived_topics": [],
            "total_results": 0,
            "works": [],
            "source": None,
            "search_query": ""
        }

    search_query = _build_search_query(derived_topics)

    if not search_query:
        return {
            "selected_documents": selected_documents,
            "derived_topics": derived_topics,
            "total_results": 0,
            "works": [],
            "source": None,
            "search_query": ""
        }

    # Number of results needed up to the requested page.
    required_results = limit * page

    all_works = []
    sources_used = []

    # -----------------------------------
    # 1. Fetch OpenAlex results
    # -----------------------------------

    for provider_page in range(1, page + 1):
        try:
            openalex_results = _request_openalex(
                search_query,
                limit=50,
                page=provider_page
            )

            formatted_works = _format_openalex_results(
                openalex_results
            )

            all_works.extend(formatted_works)

            if formatted_works and "OpenAlex" not in sources_used:
                sources_used.append("OpenAlex")

        except requests.RequestException:
            break

    # Rank all OpenAlex results collected so far.
    ranked_works = _rank_and_filter_works(
        all_works,
        derived_topics,
        limit=required_results
    )

    # -----------------------------------
    # 2. Supplement with Crossref
    # -----------------------------------

    if len(ranked_works) < required_results:

        for provider_page in range(page):

            try:
                crossref_results = _request_crossref(
                    search_query,
                    limit=50,
                    offset=provider_page * 50
                )

                formatted_works = _format_crossref_results(
                    crossref_results
                )

                all_works.extend(formatted_works)

                if formatted_works and "Crossref" not in sources_used:
                    sources_used.append("Crossref")

            except requests.RequestException:
                break

            # Re-rank combined results after each batch.
            ranked_works = _rank_and_filter_works(
                all_works,
                derived_topics,
                limit=required_results
            )

            if len(ranked_works) >= required_results:
                break

    # -----------------------------------
    # 3. Return the requested page
    # -----------------------------------

    start_index = (page - 1) * limit
    end_index = start_index + limit

    page_works = ranked_works[start_index:end_index]
    total_results = len(ranked_works)

    total_pages = math.ceil(total_results / limit) if limit > 0 else 0

    has_next = page < total_pages

    return {
    "selected_documents": selected_documents,
    "derived_topics": derived_topics,
    "total_results": total_results,
    "total_pages": total_pages,
    "current_page": page,
    "has_next": has_next,
    "works": page_works,
    "source": " + ".join(sources_used) if sources_used else None,
    "search_query": search_query
}




_RESEARCH_ANALYTICS_CACHE = None
_RESEARCH_ANALYTICS_CACHE_TIME = 0
RESEARCH_ANALYTICS_CACHE_SECONDS = 7200




def get_research_analytics():
    """
    Generate global research analytics using OpenAlex.

    Popular Research Areas:
        Latest 365 days, research-field level.

    Popular Topics:
        Latest 365 days, subfield level.

    Emerging Topics:
        Latest 90 days vs previous 90 days.

    Fast-Growing Topics:
        Latest 180 days vs previous 180 days.

    All topics are grouped under their research fields.
    Successful results are cached for 120 minutes.
    """

    global _RESEARCH_ANALYTICS_CACHE
    global _RESEARCH_ANALYTICS_CACHE_TIME

    # --------------------------------------------------
    # CACHE
    # --------------------------------------------------

    if (
        _RESEARCH_ANALYTICS_CACHE is not None
        and time.monotonic() - _RESEARCH_ANALYTICS_CACHE_TIME
        < RESEARCH_ANALYTICS_CACHE_SECONDS
    ):
        return _RESEARCH_ANALYTICS_CACHE

    api_key = os.getenv("OPENALEX_API_KEY")

    if not api_key:
        raise RuntimeError("OPENALEX_API_KEY is missing.")

    base_url = "https://api.openalex.org/works"
    subfields_url = "https://api.openalex.org/subfields"

    headers = {
        "Authorization": f"Bearer {api_key}"
    }

    today = date.today()
    end_date = today - timedelta(days=1)

    # --------------------------------------------------
    # HELPERS
    # --------------------------------------------------

    def normalize_id(value):
        """Convert OpenAlex URLs and IDs to one consistent ID format."""

        if not value:
            return None

        return str(value).strip().rstrip("/").split("/")[-1]

    def get_period(days):
        current_start = end_date - timedelta(days=days - 1)
        previous_end = current_start - timedelta(days=1)
        previous_start = previous_end - timedelta(days=days - 1)

        return {
            "current_start": current_start,
            "current_end": end_date,
            "previous_start": previous_start,
            "previous_end": previous_end
        }

    def fetch_group_counts(start_date, end_date, group_by):
        """
        Fetch all grouped publication counts.

        IMPORTANT:
        Group IDs are normalized before being stored.
        This keeps all subsequent dictionary lookups consistent.
        """

        counts = {}
        cursor = "*"
        seen_cursors = set()

        while cursor:
            if cursor in seen_cursors:
                raise RuntimeError(
                    "Repeated OpenAlex pagination cursor."
                )

            seen_cursors.add(cursor)

            params = {
                "filter": (
                    f"from_publication_date:{start_date.isoformat()},"
                    f"to_publication_date:{end_date.isoformat()},"
                    "type:article|review|book|book-chapter"
                ),
                "group_by": group_by,
                "per_page": 200,
                "cursor": cursor
            }

            response = requests.get(
                base_url,
                params=params,
                headers=headers,
                timeout=45
            )

            response.raise_for_status()
            data = response.json()

            for item in data.get("group_by", []):
                group_id = normalize_id(item.get("key"))
                group_name = item.get("key_display_name")

                if not group_id or not group_name:
                    continue

                counts[group_id] = {
                    "name": group_name,
                    "count": int(item.get("count") or 0)
                }

            cursor = data.get("meta", {}).get("next_cursor")

            if len(seen_cursors) > 10:
                raise RuntimeError(
                    "OpenAlex grouping pagination exceeded safety limit."
                )

        return counts

    def fetch_subfield_metadata():
        """Fetch subfield-to-research-field classification."""

        metadata = {}
        cursor = "*"
        seen_cursors = set()

        while cursor:
            if cursor in seen_cursors:
                raise RuntimeError(
                    "Repeated OpenAlex subfield cursor."
                )

            seen_cursors.add(cursor)

            response = requests.get(
                subfields_url,
                params={
                    "per_page": 200,
                    "cursor": cursor
                },
                headers=headers,
                timeout=45
            )

            response.raise_for_status()
            data = response.json()

            for item in data.get("results", []):
                subfield_id = normalize_id(item.get("id"))
                field_data = item.get("field") or {}

                field_id = normalize_id(field_data.get("id"))
                field_name = field_data.get("display_name")

                if not subfield_id:
                    continue

                metadata[subfield_id] = {
                    "subfield": item.get("display_name"),
                    "field_id": field_id,
                    "field": field_name
                }

            cursor = data.get("meta", {}).get("next_cursor")

            if len(seen_cursors) > 10:
                raise RuntimeError(
                    "OpenAlex subfield pagination exceeded safety limit."
                )

        if not metadata:
            raise RuntimeError(
                "OpenAlex returned no subfield classification metadata."
            )

        return metadata

    def attach_field_information(topics, metadata):
        """Attach the correct research field to every topic."""

        enriched = []

        for topic in topics:
            subfield_id = normalize_id(
                topic.get("_subfield_id")
            )

            details = metadata.get(subfield_id)

            if not details:
                continue

            if not details.get("field_id"):
                continue

            item = {
                key: value
                for key, value in topic.items()
                if not key.startswith("_")
            }

            item["field"] = (
                details.get("field") or "Unclassified"
            )
            item["field_id"] = details["field_id"]

            enriched.append(item)

        return enriched

    def group_trends_by_field(topics):
        """Group qualifying topics by research field."""

        grouped = {}

        for topic in topics:
            field_id = topic.get("field_id")
            field_name = topic.get("field")

            if not field_id or not field_name:
                continue

            grouped.setdefault(
                field_id,
                {
                    "field": field_name,
                    "field_id": field_id,
                    "topics": []
                }
            )

            grouped[field_id]["topics"].append(topic)

        results = list(grouped.values())

        for item in results:
            item["topics"].sort(
                key=lambda topic: (
                    topic.get("growth_rate") or 0,
                    topic.get("current_publications") or 0
                ),
                reverse=True
            )

        results.sort(
            key=lambda item: item["field"].lower()
        )

        return results

    # --------------------------------------------------
    # PERIODS AND METADATA
    # --------------------------------------------------

    emerging_period = get_period(90)
    growth_period = get_period(180)

    popular_start = end_date - timedelta(days=364)

    subfield_metadata = fetch_subfield_metadata()

    research_fields_map = {}

    for details in subfield_metadata.values():
        field_id = details.get("field_id")
        field_name = details.get("field")

        if field_id and field_name:
            research_fields_map[field_id] = field_name

    research_fields = [
        {
            "field_id": field_id,
            "field": field_name
        }
        for field_id, field_name in sorted(
            research_fields_map.items(),
            key=lambda item: item[1].lower()
        )
    ]

    # --------------------------------------------------
    # 1. POPULAR RESEARCH AREAS
    # --------------------------------------------------

    popular_counts = fetch_group_counts(
        popular_start,
        end_date,
        "primary_topic.field.id"
    )

    popular_research_areas = [
        {
            "field": item["name"],
            "publication_count": item["count"]
        }
        for item in sorted(
            popular_counts.values(),
            key=lambda item: item["count"],
            reverse=True
        )[:10]
    ]

    # --------------------------------------------------
    # 2. POPULAR TOPICS
    # --------------------------------------------------

    popular_subfield_counts = fetch_group_counts(
        popular_start,
        end_date,
        "primary_topic.subfield.id"
    )

    popular_topics = []

    for subfield_id, item in popular_subfield_counts.items():
        popular_topics.append({
            "_subfield_id": subfield_id,
            "topic": item["name"],
            "current_publications": item["count"],
            "previous_publications": None,
            "growth_rate": None,
            "trend_type": "Popular"
        })

    popular_topics.sort(
        key=lambda item: item["current_publications"],
        reverse=True
    )

    popular_topics = attach_field_information(
        popular_topics,
        subfield_metadata
    )

    # --------------------------------------------------
    # 3. EMERGING TOPICS
    # --------------------------------------------------

    emerging_current = fetch_group_counts(
        emerging_period["current_start"],
        emerging_period["current_end"],
        "primary_topic.subfield.id"
    )

    emerging_previous = fetch_group_counts(
        emerging_period["previous_start"],
        emerging_period["previous_end"],
        "primary_topic.subfield.id"
    )

    emerging_topics = []

    for subfield_id, current_item in emerging_current.items():
        current_count = current_item["count"]

        # Both dictionaries now use normalized IDs.
        previous_item = emerging_previous.get(subfield_id)
        previous_count = (
            previous_item["count"] if previous_item else 0
        )

        if current_count < 20:
            continue

        if previous_count == 0:
            growth_rate = None
            trend_type = "New activity"

        else:
            growth_rate = round(
                ((current_count - previous_count) / previous_count) * 100,
                2
            )

            if (
                previous_count < 10
                or growth_rate < 35
                or current_count - previous_count < 10
            ):
                continue

            trend_type = "Rapidly emerging"

        emerging_topics.append({
            "_subfield_id": subfield_id,
            "topic": current_item["name"],
            "current_publications": current_count,
            "previous_publications": previous_count,
            "growth_rate": growth_rate,
            "trend_type": trend_type
        })

    emerging_topics.sort(
        key=lambda item: (
            item["growth_rate"] or 0,
            item["current_publications"]
        ),
        reverse=True
    )

    emerging_topics = attach_field_information(
        emerging_topics,
        subfield_metadata
    )

    emerging_topics_by_field = group_trends_by_field(
        emerging_topics
    )

    # --------------------------------------------------
    # 4. FAST-GROWING TOPICS
    # --------------------------------------------------

    growth_current = fetch_group_counts(
        growth_period["current_start"],
        growth_period["current_end"],
        "primary_topic.subfield.id"
    )

    growth_previous = fetch_group_counts(
        growth_period["previous_start"],
        growth_period["previous_end"],
        "primary_topic.subfield.id"
    )

    fast_growing_topics = []

    for subfield_id, current_item in growth_current.items():
        # Both dictionaries now use normalized IDs.
        previous_item = growth_previous.get(subfield_id)

        if previous_item is None:
            continue

        current_count = current_item["count"]
        previous_count = previous_item["count"]

        if previous_count < 20 or current_count < 30:
            continue

        growth_rate = round(
            ((current_count - previous_count) / previous_count) * 100,
            2
        )

        if growth_rate <= 0:
            continue

        fast_growing_topics.append({
            "_subfield_id": subfield_id,
            "topic": current_item["name"],
            "current_publications": current_count,
            "previous_publications": previous_count,
            "growth_rate": growth_rate,
            "trend_type": "Fast-growing"
        })

    fast_growing_topics.sort(
        key=lambda item: (
            item["growth_rate"],
            item["current_publications"]
        ),
        reverse=True
    )

    fast_growing_topics = attach_field_information(
        fast_growing_topics,
        subfield_metadata
    )

    fast_growing_topics_by_field = group_trends_by_field(
        fast_growing_topics
    )

    # --------------------------------------------------
    # 5. COMBINED FIELD-WISE RESEARCH TRENDS
    # --------------------------------------------------

    field_wise_research_trends = {
        item["field_id"]: {
            "field": item["field"],
            "field_id": item["field_id"],
            "popular_topics": [],
            "emerging_topics": [],
            "fast_growing_topics": []
        }
        for item in research_fields
    }

    def add_topics_to_fields(topics, category):
        for topic in topics:
            field_id = normalize_id(topic.get("field_id"))

            if field_id not in field_wise_research_trends:
                continue

            field_wise_research_trends[field_id][category].append(
                topic
            )

    add_topics_to_fields(
        popular_topics,
        "popular_topics"
    )

    add_topics_to_fields(
        emerging_topics,
        "emerging_topics"
    )

    add_topics_to_fields(
        fast_growing_topics,
        "fast_growing_topics"
    )

    field_wise_research_trends = list(
        field_wise_research_trends.values()
    )

    for field_item in field_wise_research_trends:

        field_item["popular_topics"].sort(
            key=lambda item: item["current_publications"],
            reverse=True
        )

        field_item["emerging_topics"].sort(
            key=lambda item: (
                item.get("growth_rate") or 0,
                item["current_publications"]
            ),
            reverse=True
        )

        field_item["fast_growing_topics"].sort(
            key=lambda item: (
                item.get("growth_rate") or 0,
                item["current_publications"]
            ),
            reverse=True
        )

        # Explicit category counts for this research field.
        field_item["popular_count"] = len(
            field_item["popular_topics"]
        )

        field_item["emerging_count"] = len(
            field_item["emerging_topics"]
        )

        field_item["fast_growing_count"] = len(
            field_item["fast_growing_topics"]
        )

    field_wise_research_trends.sort(
        key=lambda item: item["field"].lower()
    )

    # --------------------------------------------------
    # 6. FIELD-WISE DIAGNOSTICS
    # --------------------------------------------------

    all_subfield_ids = (
        set(emerging_current)
        | set(emerging_previous)
        | set(growth_current)
        | set(growth_previous)
    )

    fields = {}

    for subfield_id in all_subfield_ids:
        details = subfield_metadata.get(subfield_id)

        if not details or not details.get("field"):
            continue

        field_name = details["field"]
        field_id = details["field_id"]

        current_90 = emerging_current.get(
            subfield_id, {}
        ).get("count", 0)

        previous_90 = emerging_previous.get(
            subfield_id, {}
        ).get("count", 0)

        current_180 = growth_current.get(
            subfield_id, {}
        ).get("count", 0)

        previous_180 = growth_previous.get(
            subfield_id, {}
        ).get("count", 0)

        emerging_growth = None

        if previous_90 > 0:
            emerging_growth = round(
                ((current_90 - previous_90) / previous_90) * 100,
                2
            )

        growth_rate = None

        if previous_180 > 0:
            growth_rate = round(
                ((current_180 - previous_180) / previous_180) * 100,
                2
            )

        emerging_qualified = (
            current_90 >= 20
            and (
                previous_90 == 0
                or (
                    previous_90 >= 10
                    and emerging_growth is not None
                    and emerging_growth >= 35
                    and current_90 - previous_90 >= 10
                )
            )
        )

        fast_qualified = (
            previous_180 >= 20
            and current_180 >= 30
            and growth_rate is not None
            and growth_rate > 0
        )

        topic_name = (
            growth_current.get(subfield_id, {}).get("name")
            or emerging_current.get(subfield_id, {}).get("name")
            or growth_previous.get(subfield_id, {}).get("name")
            or emerging_previous.get(subfield_id, {}).get("name")
        )

        if not topic_name:
            continue

        candidate = {
            "topic": topic_name,
            "current_90_day_publications": current_90,
            "previous_90_day_publications": previous_90,
            "emerging_growth_rate": emerging_growth,
            "emerging_qualified": emerging_qualified,
            "current_180_day_publications": current_180,
            "previous_180_day_publications": previous_180,
            "fast_growth_rate": growth_rate,
            "fast_growing_qualified": fast_qualified
        }

        field_entry = fields.setdefault(
            field_id,
            {
                "field": field_name,
                "field_id": field_id,
                "subfields": []
            }
        )

        field_entry["subfields"].append(candidate)

    field_trend_diagnostics = []

    for field_entry in fields.values():
        candidates = field_entry["subfields"]

        candidates.sort(
            key=lambda item: (
                item["current_180_day_publications"],
                item["current_90_day_publications"]
            ),
            reverse=True
        )

        field_trend_diagnostics.append({
            "field": field_entry["field"],
            "field_id": field_entry["field_id"],
            "subfields_evaluated": len(candidates),
            "emerging_qualifying_count": sum(
                item["emerging_qualified"]
                for item in candidates
            ),
            "fast_growing_qualifying_count": sum(
                item["fast_growing_qualified"]
                for item in candidates
            ),
            "candidate_subfields": candidates[:5]
        })

    field_trend_diagnostics.sort(
        key=lambda item: item["field"].lower()
    )

    # --------------------------------------------------
    # 7. FINAL RESPONSE
    # --------------------------------------------------

    generated_at = datetime.now(timezone.utc)

    result = {
        "generated_at": generated_at.isoformat(),

        "next_refresh_at": (
            generated_at + timedelta(
                seconds=RESEARCH_ANALYTICS_CACHE_SECONDS
            )
        ).isoformat(),

        "refresh_interval_minutes": 120,
        "source": "OpenAlex",

        "classification": {
            "popular_research_areas": "Research fields",
            "popular_topics": "Research subfields",
            "emerging_topics": "Research subfields",
            "fast_growing_topics": "Research subfields",
            "field_wise_trends": (
                "Research subfields grouped by research field"
            )
        },

        "research_fields": research_fields,

        "comparison_period": {
            "emerging_topics": {
                "current": {
                    "from": emerging_period["current_start"].isoformat(),
                    "to": emerging_period["current_end"].isoformat()
                },
                "previous": {
                    "from": emerging_period["previous_start"].isoformat(),
                    "to": emerging_period["previous_end"].isoformat()
                }
            },

            "popular_research_areas": {
                "from": popular_start.isoformat(),
                "to": end_date.isoformat()
            },

            "popular_topics": {
                "from": popular_start.isoformat(),
                "to": end_date.isoformat()
            },

            "fast_growing_topics": {
                "current": {
                    "from": growth_period["current_start"].isoformat(),
                    "to": growth_period["current_end"].isoformat()
                },
                "previous": {
                    "from": growth_period["previous_start"].isoformat(),
                    "to": growth_period["previous_end"].isoformat()
                }
            }
        },

        "popular_research_areas": popular_research_areas,

        "popular_topics": popular_topics,
        "emerging_topics": emerging_topics,
        "fast_growing_topics": fast_growing_topics,

        "emerging_topics_by_field": emerging_topics_by_field,
        "fast_growing_topics_by_field": fast_growing_topics_by_field,

        "field_wise_research_trends": field_wise_research_trends,

        "field_trend_diagnostics": field_trend_diagnostics
    }

    # --------------------------------------------------
    # CACHE SUCCESSFUL RESULT
    # --------------------------------------------------

    _RESEARCH_ANALYTICS_CACHE = result
    _RESEARCH_ANALYTICS_CACHE_TIME = time.monotonic()

    return result
