import pymupdf
from pathlib import Path
from app.db import get_conn
from app.chunking import chunk_text



def extract_text(pdf_path: Path) -> str:
    doc = pymupdf.open(str(pdf_path))
    return "\n\n".join(page.get_text() for page in doc)


def ingest_pdfs(course: str, pdf_dir: Path):
    with get_conn() as conn:
        with conn.cursor() as cur:
            for pdf in pdf_dir.glob("*.pdf"):
                cur.execute(
                    "DELETE FROM documents WHERE course = %s AND source_file = %s",
                    (course, pdf.name),
                )
                text = extract_text(pdf)
                cur.execute(
                    "INSERT INTO documents (course, source_file, full_text) VALUES (%s, %s, %s) RETURNING id",
                    (course, pdf.name, text),
                )
                doc_id = cur.fetchone()[0]
                print(f"Inserted {pdf.name} as document {doc_id} ({len(text)} chars)")
        conn.commit()

def populate_chunks(chunk_size: int = 500):
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, full_text FROM documents")
            docs = cur.fetchall()

            for doc_id, full_text in docs:
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
                pieces = chunk_text(full_text, chunk_size)
                for i, content in enumerate(pieces):
                    cur.execute(
                        "INSERT INTO chunks (document_id, chunk_index, content) VALUES (%s, %s, %s)",
                        (doc_id, i, content),
                    )
                print(f"doc {doc_id}: {len(pieces)} chunks")
        conn.commit()



if __name__ == "__main__":
    ingest_pdfs("calculus-2", Path("../data/Calculus-2"))
    populate_chunks()