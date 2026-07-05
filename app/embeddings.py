import time

from openai import OpenAI
from pgvector.psycopg import register_vector

from app.db import get_conn

# Client reads OPENAI_API_KEY from the environment (loaded via .env
# at app startup — never hardcode the key here).
client = OpenAI()

EMBEDDING_MODEL = "text-embedding-3-small"   # 1536-dim, matches your schema
BATCH_SIZE = 100                             # one API round-trip per batch


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings, batched, with retry on rate limits.
    Returns vectors in the SAME ORDER as the input texts."""
    all_embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        # Exponential backoff: 1s, 2s, 4s, 8s, 16s — then give up.
        for attempt in range(5):
            try:
                response = client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=batch,
                )
                break
            except Exception as e:
                if attempt == 4:
                    raise  # out of retries — fail loudly
                wait = 2 ** attempt
                print(f"Embedding call failed ({e}), retrying in {wait}s...")
                time.sleep(wait)

        # The API returns embeddings with an .index field. Sort by it
        # rather than trusting response ordering — defensive, cheap.
        sorted_data = sorted(response.data, key=lambda d: d.index)
        all_embeddings.extend(d.embedding for d in sorted_data)

    return all_embeddings


def embed_and_store_chunks():
    """Pull chunks with NULL embeddings, embed them, write vectors back.
    UPDATE, not INSERT — the rows already exist from ingestion.

    Connection comes from app.db.get_conn(): single source of truth,
    and the connection string is resolved at CALL time, not import
    time — avoids the frozen-default-argument gotcha."""
    with get_conn() as conn:
        register_vector(conn)   # teaches psycopg to speak pgvector's type

        with conn.cursor() as cur:
            # Only un-embedded chunks: makes the script re-runnable —
            # a crash halfway through just resumes where it stopped.
            cur.execute(
                "SELECT id, content FROM chunks "
                "WHERE embedding IS NULL ORDER BY id"
            )
            rows = cur.fetchall()

        if not rows:
            print("Nothing to embed — all chunks already have vectors.")
            return

        ids = [r[0] for r in rows]
        texts = [r[1] for r in rows]
        print(f"Embedding {len(texts)} chunks...")

        vectors = embed_texts(texts)

        with conn.cursor() as cur:
            for chunk_id, vec in zip(ids, vectors):
                cur.execute(
                    "UPDATE chunks SET embedding = %s WHERE id = %s",
                    (vec, chunk_id),
                )
        conn.commit()
        print(f"Stored {len(vectors)} embeddings.")


if __name__ == "__main__":
    embed_and_store_chunks()