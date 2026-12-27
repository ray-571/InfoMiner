
import sqlite3
from config import BASE_DIR
from contextlib import closing
import hashlib

from pathlib import Path


DATABASE_PATH = BASE_DIR / "data" / "infominer.db"


def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _get_columns(connection, table_name):
    rows = connection.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()

    return {row["name"] for row in rows}


def _add_column_if_missing(connection, table_name, column_name, definition):
    columns = _get_columns(connection, table_name)

    if column_name not in columns:
        connection.execute(
            f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
        )


def _remove_saved_papers_doi_uniqueness(connection):
    """
    Remove the old global UNIQUE constraint on DOI.

    Different users must be able to save the same research paper
    independently.
    """

    indexes = connection.execute(
        "PRAGMA index_list(saved_papers)"
    ).fetchall()

    has_unique_doi = False

    for index in indexes:
        if not index["unique"]:
            continue

        index_name = index["name"]

        columns = connection.execute(
            f"PRAGMA index_info('{index_name}')"
        ).fetchall()

        indexed_columns = [column["name"] for column in columns]

        if indexed_columns == ["doi"]:
            has_unique_doi = True
            break

    if not has_unique_doi:
        return

    connection.execute("""
        CREATE TABLE saved_papers_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            authors TEXT,
            publication_year INTEGER,
            publication_date TEXT,
            paper_type TEXT,
            venue TEXT,
            doi TEXT,
            source_url TEXT,
            landing_page_url TEXT,
            cited_by_count INTEGER DEFAULT 0,
            is_open_access INTEGER,
            source_provider TEXT,
            saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            user_id INTEGER,
            guest_id TEXT
        )
    """)

    columns = [
        "id",
        "title",
        "authors",
        "publication_year",
        "publication_date",
        "paper_type",
        "venue",
        "doi",
        "source_url",
        "landing_page_url",
        "cited_by_count",
        "is_open_access",
        "source_provider",
        "saved_at",
        "user_id",
        "guest_id"
    ]

    existing_columns = _get_columns(connection, "saved_papers")
    available_columns = [
        column for column in columns if column in existing_columns
    ]

    column_list = ", ".join(available_columns)

    connection.execute(f"""
        INSERT INTO saved_papers_new ({column_list})
        SELECT {column_list}
        FROM saved_papers
    """)

    connection.execute("DROP TABLE saved_papers")
    connection.execute(
        "ALTER TABLE saved_papers_new RENAME TO saved_papers"
    )


def _backfill_document_file_hashes(connection):
    """
    Backfill missing document hashes and report
    the exact reason for every skipped document.
    """

    rows = connection.execute("""
        SELECT id, filename, file_path, user_id, guest_id
        FROM documents
        WHERE file_hash IS NULL
        ORDER BY id ASC
    """).fetchall()

    updated_count = 0
    skipped_documents = []

    for row in rows:
        document_id = row["id"]
        file_path = Path(row["file_path"])

        user_id = row["user_id"]
        guest_id = row["guest_id"]

        reason = None
        duplicate_id = None

        if (user_id is None) == (guest_id is None):
            reason = "invalid_or_missing_owner"

        elif not file_path.is_file():
            reason = "file_missing"

        else:
            sha256 = hashlib.sha256()

            try:
                with open(file_path, "rb") as source:
                    while True:
                        data = source.read(1024 * 1024)

                        if not data:
                            break

                        sha256.update(data)

                content_hash = sha256.hexdigest()

            except OSError as error:
                reason = f"file_read_error: {error}"

            if reason is None:
                if user_id is not None:
                    duplicate = connection.execute("""
                        SELECT id
                        FROM documents
                        WHERE user_id = ?
                        AND file_hash = ?
                        LIMIT 1
                    """, (user_id, content_hash)).fetchone()

                else:
                    duplicate = connection.execute("""
                        SELECT id
                        FROM documents
                        WHERE guest_id = ?
                        AND file_hash = ?
                        LIMIT 1
                    """, (guest_id, content_hash)).fetchone()

                if duplicate:
                    reason = "duplicate_content"
                    duplicate_id = duplicate["id"]

        if reason:
            skipped_documents.append({
                "document_id": document_id,
                "filename": row["filename"],
                "reason": reason,
                "duplicate_of": duplicate_id
            })
            continue

        connection.execute("""
            UPDATE documents
            SET file_hash = ?
            WHERE id = ?
            AND file_hash IS NULL
        """, (content_hash, document_id))

        updated_count += 1

    return {
        "updated": updated_count,
        "skipped": len(skipped_documents),
        "skipped_documents": skipped_documents
    }


def initialize_database():

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(get_connection()) as connection:
        with connection:

            # ----------------------------------
            # REGISTERED USERS
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    password_hash TEXT NOT NULL,
                    is_active INTEGER DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # ----------------------------------
            # GUEST WORKSPACES
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS guest_sessions (
                    guest_id TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_activity TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP NOT NULL
                )
            """)

            # ----------------------------------
            # DOCUMENTS
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    processing_status TEXT DEFAULT 'pending',
                    user_id INTEGER,
                    guest_id TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (guest_id) REFERENCES guest_sessions(guest_id)
                        ON DELETE CASCADE
                )
            """)

            # Migrate existing documents table.
            _add_column_if_missing(
                connection, "documents", "user_id", "INTEGER"
            )

            _add_column_if_missing(
                connection, "documents", "guest_id", "TEXT"
            )

            _add_column_if_missing(
                connection, "documents", "file_hash", "TEXT"
            )

            # ----------------------------------
            # SAVED PAPERS
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS saved_papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    authors TEXT,
                    publication_year INTEGER,
                    publication_date TEXT,
                    paper_type TEXT,
                    venue TEXT,
                    doi TEXT,
                    source_url TEXT,
                    landing_page_url TEXT,
                    cited_by_count INTEGER DEFAULT 0,
                    is_open_access INTEGER,
                    source_provider TEXT,
                    saved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    user_id INTEGER,
                    guest_id TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                        ON DELETE CASCADE,
                    FOREIGN KEY (guest_id) REFERENCES guest_sessions(guest_id)
                        ON DELETE CASCADE
                )
            """)

            # Migrate existing saved papers table.
            _add_column_if_missing(
                connection, "saved_papers", "user_id", "INTEGER"
            )

            _add_column_if_missing(
                connection, "saved_papers", "guest_id", "TEXT"
            )

            _remove_saved_papers_doi_uniqueness(connection)

            # ----------------------------------
            # CONVERSATIONS
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    guest_id TEXT,
                    conversation_type TEXT NOT NULL,
                    title TEXT,
                    document_ids_json TEXT NOT NULL,
                    messages_json TEXT NOT NULL DEFAULT '[]',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    CHECK (
                        (user_id IS NOT NULL AND guest_id IS NULL)
                        OR
                        (user_id IS NULL AND guest_id IS NOT NULL)
                    ),

                    CHECK (
                        conversation_type IN ('document_analysis', 'comparison')
                    ),

                    FOREIGN KEY (user_id) REFERENCES users(id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (guest_id) REFERENCES guest_sessions(guest_id)
                        ON DELETE CASCADE
                )
            
            """)

            # ----------------------------------
            # WORKSPACE ACTIVITY LOGS
            # ----------------------------------

            connection.execute("""
                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    guest_id TEXT,
                    event_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT,
                    entity_type TEXT,
                    entity_id INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    CHECK (
                        (user_id IS NOT NULL AND guest_id IS NULL)
                        OR
                        (user_id IS NULL AND guest_id IS NOT NULL)
                    ),

                    FOREIGN KEY (user_id) REFERENCES users(id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (guest_id) REFERENCES guest_sessions(guest_id)
                        ON DELETE CASCADE
                )
            """)


            # ----------------------------------
            # INDEXES
            # ----------------------------------

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_user
                ON documents(user_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_documents_guest
                ON documents(guest_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_saved_papers_user
                ON saved_papers(user_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_saved_papers_guest
                ON saved_papers(guest_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_user
                ON conversations(user_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_guest
                ON conversations(guest_id)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations(updated_at)
            """)
            # Prevent duplicate file uploads per registered user.
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_user_hash
                ON documents(user_id, file_hash)
                WHERE user_id IS NOT NULL AND file_hash IS NOT NULL
            """)

            # Prevent duplicate file uploads per guest workspace.
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_guest_hash
                ON documents(guest_id, file_hash)
                WHERE guest_id IS NOT NULL AND file_hash IS NOT NULL
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_activity_user
                ON activity_logs(user_id, created_at DESC, id DESC)
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_activity_guest
                ON activity_logs(guest_id, created_at DESC, id DESC)
            """)

                        # ----------------------------------
            # BACKFILL EXISTING DOCUMENT HASHES
            # ----------------------------------

            result = _backfill_document_file_hashes(connection)

            print(
                "Document hash migration:",
                result
            )


initialize_database()
