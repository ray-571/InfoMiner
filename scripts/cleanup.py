
from pathlib import Path

from core.database import get_connection
from services.vector_store import delete_document_chunks


LATEST_DOCUMENT_ID = 4
TARGET_FILENAME = "DBMS Manual 2026-27.pdf"


def cleanup_old_documents():
    with get_connection() as connection:
        old_documents = connection.execute(
            """
            SELECT id, filename, file_path
            FROM documents
            WHERE filename = ?
            AND id < ?
            """,
            (TARGET_FILENAME, LATEST_DOCUMENT_ID),
        ).fetchall()

        for document in old_documents:
            document_id = document["id"]
            file_path = Path(document["file_path"])

            # Remove old vectors from ChromaDB
            delete_document_chunks(document_id)

            # Remove the uploaded file
            file_path.unlink(missing_ok=True)

            # Remove SQLite metadata
            connection.execute(
                "DELETE FROM documents WHERE id = ?",
                (document_id,),
            )

            print(f"Removed old document ID: {document_id}")

    print("\nCleanup completed.")
    print(f"Preserved document ID: {LATEST_DOCUMENT_ID}")


if __name__ == "__main__":
    cleanup_old_documents()
