import psycopg
from dotenv import load_dotenv

load_dotenv()

DB_URL = "postgresql://notes:notes@localhost:5432/notes"


def get_conn():
    return psycopg.connect(DB_URL)


def init_schema():
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    course TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    full_text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id SERIAL PRIMARY KEY,
                    document_id INT REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(1536),
                    created_at TIMESTAMP DEFAULT NOW()
                )
            """)
        conn.commit()


if __name__ == "__main__":
    init_schema()
    print("Schema initialized.")