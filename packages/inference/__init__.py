"""Skill inference: answering questions about a person from their own graph.

Deliberately empty of imports. `intent` and `when` are leaves that
`packages.retrieval` reads, while `answer` reads `packages.retrieval` back — so
anything imported here would close that loop at package-load time.
"""
