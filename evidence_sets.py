"""Evaluate complete evidence sets for unseen question templates.

This is an exploratory follow-up, separate from the original single-quote test.
No new training or threshold search is performed on the challenge cases.
"""
from collections import Counter
import json
import re

import rag
from corpus import AS_OF, build


def parts(query):
    scope, sep, body = query.partition(" / ")
    if not sep or not body:
        raise ValueError("Expected a scoped question")
    # Deliberately simple. Conjunctions within one obligation can over-split it.
    separator = r"[?;]+\s+|\s+(?:and(?: also)?|also|plus|as well as|then|but)\s+"
    fields = re.split(separator, body.strip(), flags=re.I)
    return [scope + sep + field.strip() for field in fields if field.strip()]


def issue(rows, threshold, sources):
    citations = {}
    for row in rows:
        result = rag.answer(row, threshold)
        key = result["citation"]
        if key is None:
            return {}
        if key not in sources or result["answer"] != sources[key]:
            raise ValueError("Invalid evidence")
        citations[key] = result["answer"]
    if len(citations) != len(rows):
        return {}  # Repeating a single quote cannot establish two obligations.
    return citations


def predict(model, threshold, index, sources, queries):
    pieces = [parts(q) for q in queries]
    unique = sorted(set(queries).union(*pieces))
    rows = rag.candidates(model, index, unique)
    lookup = dict(zip(unique, rows, strict=True))
    if any(row["query"] != text for text, row in lookup.items()):
        raise ValueError("Misaligned predictions")
    results = []
    for q, fields in zip(queries, pieces, strict=True):
        base = issue([lookup[q]], threshold, sources)
        hold = base if len(fields) == 1 else {}
        split = issue([lookup[part] for part in fields], threshold, sources)
        results.append(dict(single=base, defer_compound=hold, split=split))
    return results


def compare(examples):
    docs, _, _ = build()
    rows = rag.visible(docs, AS_OF, "partner")
    sources = {r.source: r.text for r in rows}
    queries = [e[0] for e in examples]
    if not queries or len(queries) != len(set(queries)):
        raise ValueError("Missing or repeated challenge queries")
    model, threshold, _, _ = rag.run()
    outputs = predict(model, threshold, rag.chunk(rows, "clause"), sources, queries)
    report, failures = {}, []
    for (q, gold, kind), variants in zip(examples, outputs, strict=True):
        expected = set(gold)
        if not expected <= sources.keys() or len(expected) != {"single": 1, "double": 2, "partial": 0}[kind]:
            raise ValueError("Invalid answer key")
        for strategy, citations in variants.items():
            outcome = ("held" if not citations else
                       "complete" if set(citations) == expected else "wrong")
            for group in ("all", kind):
                group_rows = report.setdefault(strategy, {})
                group_rows.setdefault(group, Counter(complete=0, wrong=0, held=0))[outcome] += 1
            if outcome == "wrong":
                failures.append(dict(strategy=strategy, query=q, required=gold, cited=citations))
    return dict(queries=len(queries), phrasings=len({q.split(" / ")[1] for q in queries}),
                threshold=threshold, outcomes=report, errors=failures)


if __name__ == "__main__":
    from challenge import cases

    print(json.dumps(compare(cases()), indent=2, allow_nan=False))
