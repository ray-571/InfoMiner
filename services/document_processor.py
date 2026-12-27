
from pathlib import Path
import pymupdf
from docx import Document


def extract_text(file_path):
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    elif extension == ".docx":
        return extract_docx(file_path)

    elif extension == ".txt":
        return extract_txt(file_path)

    else:
        raise ValueError(f"Unsupported file format: {extension}")


def extract_pdf(file_path):
    text = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text("text")

            if page_text.strip():
                text.append(f"\n[Page {page_number}]\n{page_text}")

    return "\n".join(text).strip()


def extract_docx(file_path):
    document = Document(file_path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def extract_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="replace") as file:
        return file.read().strip()
