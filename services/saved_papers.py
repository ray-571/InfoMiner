
import json

from core.database import get_connection


def _get_owner(user_id=None, guest_id=None):
    if (user_id is None) == (guest_id is None):
        raise ValueError(
            "Exactly one of user_id or guest_id must be provided."
        )

    if user_id is not None:
        return "user_id", user_id

    return "guest_id", guest_id


def save_paper(paper, user_id=None, guest_id=None):
    owner_column, owner_id = _get_owner(user_id, guest_id)

    connection = get_connection()

    try:
        doi = paper.get("doi")

        if doi:
            existing = connection.execute(
                f"""
                SELECT id
                FROM saved_papers
                WHERE doi = ?
                AND {owner_column} = ?
                """,
                (doi, owner_id)
            ).fetchone()

            if existing:
                return {
                    "success": True,
                    "message": "Paper is already saved.",
                    "paper_id": existing["id"]
                }

        cursor = connection.execute(
            f"""
            INSERT INTO saved_papers (
                title,
                authors,
                publication_year,
                publication_date,
                paper_type,
                venue,
                doi,
                source_url,
                landing_page_url,
                cited_by_count,
                is_open_access,
                source_provider,
                {owner_column}
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper.get("title"),
                json.dumps(paper.get("authors", [])),
                paper.get("publication_year"),
                paper.get("publication_date"),
                paper.get("type"),
                paper.get("venue"),
                doi,
                paper.get("source_url"),
                paper.get("landing_page_url"),
                paper.get("cited_by_count", 0),
                (
                    int(paper["is_open_access"])
                    if paper.get("is_open_access") is not None
                    else None
                ),
                paper.get("source_provider"),
                owner_id
            )
        )

        connection.commit()

        return {
            "success": True,
            "message": "Paper saved successfully.",
            "paper_id": cursor.lastrowid
        }

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def get_saved_papers(user_id=None, guest_id=None):
    owner_column, owner_id = _get_owner(user_id, guest_id)

    connection = get_connection()

    try:
        rows = connection.execute(
            f"""
            SELECT *
            FROM saved_papers
            WHERE {owner_column} = ?
            ORDER BY saved_at DESC
            """,
            (owner_id,)
        ).fetchall()

        papers = []

        for row in rows:
            paper = dict(row)

            paper["authors"] = json.loads(
                paper["authors"] or "[]"
            )

            paper["is_open_access"] = (
                bool(paper["is_open_access"])
                if paper["is_open_access"] is not None
                else None
            )

            papers.append(paper)

        return papers

    finally:
        connection.close()


def delete_saved_paper(
    paper_id,
    user_id=None,
    guest_id=None
):
    owner_column, owner_id = _get_owner(user_id, guest_id)

    connection = get_connection()

    try:
        cursor = connection.execute(
            f"""
            DELETE FROM saved_papers
            WHERE id = ?
            AND {owner_column} = ?
            """,
            (paper_id, owner_id)
        )

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()
