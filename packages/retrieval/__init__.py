"""Retrieval: getting the right rows out of the graph before anyone reasons.

Four stages, in this order, and the order is the whole design:

    rewrite  ->  hybrid search  ->  fuse  ->  rerank

`rewrite` runs *before the index is touched*, because the index cannot help with
the mismatch that matters. A person asks "am I any good at consensus stuff" and
their graph says "implemented Raft leader election with a randomised timeout".
No amount of ranking fixes that at read time; it has to be fixed at write time
of the query.

`search` runs three channels — vector, full-text, trigram — because each one
fails differently and they do not fail together. Vector loses exact identifiers
("Raft" is close to "draft"). Full-text loses paraphrase. Trigram catches the
typo neither of the others survive.

`fuse` is Reciprocal Rank Fusion, over ranks rather than scores, because cosine
similarity and `ts_rank_cd` are not commensurable and normalising them into a
shared range invents a relationship that is not there.

`rerank` reads the candidates against the actual question, which is the only
stage that can tell "mentions Kubernetes" from "is evidence of Kubernetes".
"""
