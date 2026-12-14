"""Retrieval metrics shared by the online and offline evaluations."""

def recall_at_k(retrieved_ids: list[int], requirements: list[set[int]], k: int) -> float:
    """Of the requirements that SHOULD have been met, what fraction were met in
    the top k?

        recall@k = (requirements with a chunk in top_k) / (total requirements)

    One requirement = one anchor = one location in the source document that the
    answer needs. It is satisfied by retrieving ANY chunk containing that anchor.

    Why a fraction and not a boolean: a genuine synthesis row has TWO
    requirements. Meeting one of two is half a success — the model gets half the
    story and writes a confident, incomplete answer. A boolean would score that
    identically to meeting both, hiding the failure mode those rows exist to
    catch.

    Note `retrieved_ids` is RANK-ORDERED (best first), so "the top k" is just
    the first k elements. Beyond that slice, order doesn't matter here — this is
    set membership. Rank is what reciprocal_rank() below is for.
    """

    sliced = set(retrieved_ids[:k])
    if not requirements:
        return 0.0
    # A requirement is satisfied if ANY chunk carrying its anchor was retrieved.
    # With one chunk per requirement this is identical to the plain set
    # intersection it replaced.
    return sum(1 for req in requirements if req & sliced) / len(requirements)



def reciprocal_rank(retrieved_ids: list[int], requirements: list[set[int]]) -> float:
    """1 / (rank of the FIRST correct chunk), 1-based. 0.0 if none were found.

        correct chunk at rank 1 -> 1.00
        rank 2                  -> 0.50
        rank 3                  -> 0.33
        not retrieved at all    -> 0.00

    WHY THIS EXISTS ALONGSIDE RECALL: recall@5 is blind to position. "Correct
    chunk at rank 1" and "correct chunk at rank 5" both score 1.0, but they are
    very different systems. If recall@5 is high while MRR is low, your embedding
    is finding the right NEIGHBOURHOOD and ranking badly inside it — a reranker
    problem. If recall@5 is also low, the chunk is invisible to the retriever
    and no reranker can save you. Different diagnosis, different fix. That
    contrast is the main thing this pair of numbers buys you.

    WHY ONLY THE *FIRST* HIT: MRR models "user scans a ranked list top-down and
    stops at the first useful result" — it measures scanning cost, deliberately
    not coverage. So it under-describes multi-requirement rows: it ignores
    whether the second needed location ever showed up. That blind spot is
    exactly why recall is reported too, and why neither number alone is enough.
    It also inflates on multi-requirement rows, which get more than one chance
    at a rank-1 hit — so MRR is only comparable between rows with the same
    number of requirements.
    """
    for i, val in enumerate(retrieved_ids, start=1):
        if any(val in req for req in requirements):
            return 1 / i
    return 0.0
