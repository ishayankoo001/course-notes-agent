import tiktoken

# Load the encoding ONCE at module level — init is slow,
# and count_tokens gets called hundreds of times per document.
_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def chunk_text(text: str, chunk_size: int = 500) -> list[str]:
    # Hard ceiling: paragraphs up to 2x target stay intact (worked
    # examples / proofs). Beyond that they'd dilute the embedding.
    ceiling = chunk_size * 2

    # Paragraph-aware split: PyMuPDF preserved section structure,
    # so \n\n boundaries are meaningful in these notes.
    paragraphs = text.split("\n\n")

    chunks = []          # finished chunks (strings)
    buffer = []          # paragraphs accumulating toward the current chunk
    buffer_tokens = 0    # running count, so we don't re-tokenize the
                         # whole buffer on every iteration

    def flush():
        # Close the current buffer as a chunk, if it has anything.
        # Joining with \n\n keeps paragraphs readable and separated —
        # fixes the "end of proof.Definition 3.2" gluing bug.
        nonlocal buffer, buffer_tokens
        if buffer:
            chunks.append("\n\n".join(buffer))
            buffer = []
            buffer_tokens = 0

    for para in paragraphs:          # visit EVERY paragraph — no stride
        para = para.strip()
        if not para:                 # skip empty/whitespace paragraphs
            continue                 # (keeps junk rows out of the DB)

        para_tokens = count_tokens(para)

        if para_tokens > ceiling:
            # Pathological giant paragraph: emit it solo.
            # (Sentence-level fallback could go here later if evals
            # show these retrieve poorly.)
            flush()
            chunks.append(para)
        elif buffer_tokens + para_tokens > chunk_size:
            # Adding this paragraph would blow the budget:
            # close the current chunk, start fresh with this one.
            flush()
            buffer = [para]
            buffer_tokens = para_tokens
        else:
            # Fits — accumulate.
            buffer.append(para)
            buffer_tokens += para_tokens

    flush()      # the "missing final add": don't lose the last chunk
    return chunks