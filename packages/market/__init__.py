"""The outside world.

Everything in `packages/graph` and `packages/ingest` is about one person's own
evidence. This package is the other half of the question — what the market is
actually asking for — and it is deliberately a separate package with no import
back into the graph, because the two must never be confused for one another.

A skill that a hiring page mentions is not a skill anybody holds. A salary
figure from a blog is not a fact about a career. The rule that keeps this
straight is the same one `packages.inference.attachments` follows: anything from
out here carries a `source:` citation key, which is a different namespace from
the graph's, and no amount of web reading can ever move a skill into `credited`.
"""
