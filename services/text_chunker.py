
import re
from collections import Counter


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def normalize_line(line):
    return re.sub(r"\s+", " ", line).strip().lower()


def remove_repeated_headers(pages):
    """
    Removes identifiable institutional headers and lines repeated
    across multiple pages without removing normal document content.
    """

    line_counts = Counter()

    for _, page_text in pages:
        for line in page_text.splitlines():
            normalized = normalize_line(line)

            if normalized:
                line_counts[normalized] += 1

    cleaned_pages = []

    header_patterns = [
        r"^ips academy\b",
        r"^institute of engineering\b",
        r"^computer science\s*&\s*engineering\b",
        r"^computer science and engineering\b"
    ]

    for page_number, page_text in pages:
        cleaned_lines = []

        for line in page_text.splitlines():
            normalized = normalize_line(line)

            if not normalized:
                continue

            is_header = any(
                re.search(pattern, normalized, re.IGNORECASE)
                for pattern in header_patterns
            )

            is_repeated = (
                line_counts[normalized] >= 3
                and len(normalized) < 120
            )

            if is_header or is_repeated:
                continue

            cleaned_lines.append(line.strip())

        cleaned_pages.append(
            (page_number, "\n".join(cleaned_lines))
        )

    return cleaned_pages


def split_into_units(text):
    if not text or not text.strip():
        return []

    # Preserve common abbreviations and course outcome labels.
    protected = {
        "e.g.": "e<PERIOD>g<PERIOD>",
        "i.e.": "i<PERIOD>e<PERIOD>",
        "Mr.": "Mr<PERIOD>",
        "Dr.": "Dr<PERIOD>",
        "CO1.": "CO1<PERIOD>",
        "CO2.": "CO2<PERIOD>",
        "CO3.": "CO3<PERIOD>",
        "CO4.": "CO4<PERIOD>",
        "CO5.": "CO5<PERIOD>"
    }

    for original, replacement in protected.items():
        text = text.replace(original, replacement)

    units = re.split(
        r"(?<=[.!?])\s+|\n+",
        text
    )

    return [
        unit.replace("<PERIOD>", ".").strip()
        for unit in units
        if unit.strip()
    ]


def split_long_unit(unit, chunk_size):
    """
    Splits an individual long sentence or paragraph by words.
    """

    words = unit.split()
    parts = []
    current_words = []
    current_length = 0

    for word in words:
        additional_length = len(word) + (
            1 if current_words else 0
        )

        if current_words and current_length + additional_length > chunk_size:
            parts.append(" ".join(current_words))
            current_words = []
            current_length = 0

        current_words.append(word)
        current_length += additional_length

    if current_words:
        parts.append(" ".join(current_words))

    return parts


def chunk_units(units, chunk_size, chunk_overlap):
    chunks = []
    current_units = []
    current_length = 0

    for unit in units:

        # Split oversized units before adding them.
        if len(unit) > chunk_size:
            if current_units:
                chunks.append(" ".join(current_units))
                current_units = []
                current_length = 0

            long_parts = split_long_unit(unit, chunk_size)

            chunks.extend(long_parts)
            continue

        additional_length = len(unit) + (
            1 if current_units else 0
        )

        if current_units and current_length + additional_length > chunk_size:
            chunks.append(" ".join(current_units))

            # Retain previous units within the overlap limit.
            overlap_units = []
            overlap_length = 0

            for previous in reversed(current_units):
                required_length = len(previous) + (
                    1 if overlap_units else 0
                )

                if overlap_length + required_length > chunk_overlap:
                    break

                overlap_units.insert(0, previous)
                overlap_length += required_length

            current_units = overlap_units
            current_length = overlap_length

        current_units.append(unit)

        current_length += len(unit) + (
            1 if len(current_units) > 1 else 0
        )

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def chunk_text(
    text,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
):
    if not text or not text.strip():
        return []

    if chunk_size < 1:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be non-negative and smaller than chunk size."
        )

    # Identify page-wise content.
    page_parts = re.split(
        r"\[Page (\d+)\]",
        text
    )

    pages = []

    if len(page_parts) > 1:
        for index in range(1, len(page_parts), 2):
            page_number = page_parts[index]
            page_text = page_parts[index + 1].strip()

            if page_text:
                pages.append((page_number, page_text))
    else:
        pages.append((None, text))

    # Clean repeated headers and institutional text.
    pages = remove_repeated_headers(pages)

    chunks = []

    for page_number, page_text in pages:
        if not page_text.strip():
            continue

        units = split_into_units(page_text)

        page_chunks = chunk_units(
            units,
            chunk_size,
            chunk_overlap
        )

        for chunk in page_chunks:
            if not chunk.strip():
                continue

            if page_number is not None:
                chunks.append(
                    f"[Page {page_number}]\n{chunk}"
                )
            else:
                chunks.append(chunk)

    return chunks
