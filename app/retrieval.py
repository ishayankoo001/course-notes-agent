from app.db import get_conn
from app.embeddings import embed_texts
from pgvector.psycopg import register_vector


def retrieve(question: str, k: int = 5) -> list[dict]:
    """Embed the question, run a cosine-distance search over chunks,
    return the top-k with similarity scores and source metadata."""
    query_vec = embed_texts([question])[0]

    with get_conn() as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    c.id,
                    c.content,
                    d.course,
                    d.source_file,
                    1 - (c.embedding <=> %s::vector) AS similarity
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (query_vec, query_vec, k),
            )
            rows = cur.fetchall()

    return [
        {
            "chunk_id": row[0],
            "content": row[1],
            "course": row[2],
            "source_file": row[3],
            "similarity": row[4],
        }
        for row in rows
    ]


if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv
    load_dotenv()

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the highest value of this function"
    for r in retrieve(question):
        print(f"[{r['similarity']:.3f}] {r['course']}/{r['source_file']} "
              f"(chunk {r['chunk_id']}): {r['content'][:100]}")