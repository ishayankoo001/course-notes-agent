import pymupdf
from pathlib import Path
from app.db import get_conn
from app.chunking import chunk_text



def extract_text(pdf_path: Path) -> str:
    doc = pymupdf.open(str(pdf_path))
    return "\n\n".join(page.get_text() for page in doc)


def ingest_pdfs(course: str, pdf_dir: Path):
    # Fail loudly on nothing-to-do. glob() over a missing or empty directory
    # yields an empty iterator, so without this the whole function completes
    # successfully having inserted zero documents — no error, no warning, and a
    # confusing afternoon wondering why the chunks table is empty.
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {pdf_dir.resolve()}")
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No *.pdf files in {pdf_dir.resolve()}")

    with get_conn() as conn:
        with conn.cursor() as cur:
            for pdf in pdfs:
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
    # Paths come from the command line, not a hardcoded relative string. The
    # previous default was "../data/Calculus-2", which only resolved correctly
    # when run from inside app/ — from the repo root it pointed outside the
    # project entirely.
    #
    # WARNING: re-ingesting DELETEs and re-INSERTs, so chunk ids are renumbered.
    # evals/dataset.jsonl anchors ground truth to source text rather than ids
    # precisely so it survives that — but any analysis written in terms of raw
    # chunk ids (e.g. older entries in decisions.md) becomes unreproducible.
    import argparse

    parser = argparse.ArgumentParser(description="Ingest PDFs into documents + chunks.")
    parser.add_argument("--course", default="calculus-2")
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/Calculus-2"))
    parser.add_argument("--chunk-size", type=int, default=500)
    args = parser.parse_args()

    ingest_pdfs(args.course, args.pdf_dir)
    populate_chunks(args.chunk_size)