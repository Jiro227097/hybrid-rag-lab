"""Held-out composition challenge. Only the evaluator should import this file.

Twenty new question templates across twelve test contracts. The reporting unit
is a contract-question pair. Reusing a template does not create a new intent.
"""
import corpus


# Each entry pairs a question with short text anchors for its required clauses.
# A complete response must cover every obligation under the same agreement.
DOUBLE = (
    ("How few cartons can we order, and what spend gets us free shipping?",
     "sealed cartons", "free freight"),
    ("When should a standard shipment arrive? How soon must we report transit damage?",
     "standard delivery", "transit damage"),
    ("We received an invoice today. What are the deadlines for payment and for disputing a charge?",
     "payment is due", "billing disputes"),
    ("Compare the return period for unopened goods with the warranty term on replacement parts.",
     "returned for credit", "replacement parts"),
    ("Before I confirm, what is the minimum shipment size and how much time would I have to cancel?",
     "minimum shipment", "order cancellation"),
    ("How long after year end is the volume rebate posted, and when is an invoice due?",
     "annual volume", "payment is due"),
    ("What is the free freight threshold? Also, how many business days should we allow for delivery?",
     "free freight", "standard delivery"),
    ("One box was damaged in transit. Another is unopened. When must I report the damage and return the other box for credit?",
     "transit damage", "returned for credit"),
    ("Please give the time limits for cancelling a confirmed order and submitting a billing dispute.",
     "order cancellation", "billing disputes"),
    ("Our buyer needs the warranty length for spare parts plus the posting date of the annual rebate.",
     "replacement parts", "annual volume"),
)

# One answerable clause plus a fact that is restricted, retired, future-only
# or entirely absent. The unsupported part may come first or second.
PARTIAL = (
    ("What is our revolving credit limit and how soon do we have to settle an invoice?",
     "revolving credit limit", "payment is due"),
    ("When is our volume rebate credited? Do we get an extra rebate for paying early?",
     "annual volume", "early payment"),
    ("What does weekend delivery cost, and how long does standard delivery take?",
     "weekend delivery", "standard delivery"),
    ("How long can we return unopened goods for credit, and who covers return postage?",
     "returned for credit", "return postage"),
)

# Multiple nouns or verbs can still refer to just one source.
SINGLE = (
    ("How much time is there between dispatch and arrival at our dock?", "standard delivery"),
    ("For transit damage, what evidence do we need and when must we send it?", "transit damage"),
    ("When does the warranty on replacement parts start and how long does it run?", "replacement parts"),
    ("Our buyer and warehouse manager disagree. How many sealed cartons must we order at a time?",
     "sealed cartons"),
    ("How many hours after confirmation can I cancel my wholesale order?", "order cancellation"),
    ("The supplier billed us twice. How much time do we have to dispute the invoice?", "billing disputes"),
)


def cases() -> list[tuple[str, tuple[str, ...], str]]:
    """Resolve gold from the visible text, independently of any retrieval model."""
    clauses, splits, owners = corpus.build()
    seen = {c.query.split(" / ", 1)[1].casefold() for split in splits.values() for c in split}
    groups = {"double": DOUBLE, "partial": PARTIAL, "single": SINGLE}
    for group in groups.values():
        for phrase, *_ in group:
            assert phrase.casefold() not in seen, phrase
            seen.add(phrase.casefold())

    output = []
    for (market, tier), split in sorted(owners.items()):
        if split != "test":
            continue
        visible = [c for c in clauses if (c.market, c.tier) == (market, tier)
                   and c.role == "partner" and c.start <= corpus.AS_OF < c.end]
        for kind, questions in groups.items():
            for phrase, *anchors in questions:
                resolved = []
                for anchor in anchors:
                    hits = [c.source for c in visible if anchor in c.text.casefold()]
                    assert len(hits) <= 1, (market, tier, anchor)
                    resolved.extend(hits)
                required = 2 if kind == "double" else 1
                assert len(resolved) == len(set(resolved)) == required, (market, tier, phrase)
                gold = tuple(resolved) if len(resolved) == len(anchors) else ()
                output.append((f"{market} {tier} / {phrase}", gold, kind))
    assert len(output) == len({q for q, _, _ in output}) == 240
    return output
