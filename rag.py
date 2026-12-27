"""Offline retrieval, quote generation and evaluation over synthetic partner terms."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from corpus import AS_OF, MARKETS, TIERS, build
import grounding

TOP = 10
METHODS = ("bm25", "dense", "rrf", "rerank")
SCOPE = {s.lower() for s in MARKETS + TIERS}
STOP = set("a an and are at can do does for from have how i in is it many my of on our the to we what when who will within".split())


@dataclass(frozen=True)
class Chunk:
    text: str
    evidence: tuple  # Complete clauses only, never fragments.
    strategy: str = "clause"


def visible(rows, as_of, role):
    if role not in ("partner", "finance"):
        raise ValueError("Unknown role")
    return [r for r in rows if r.start <= as_of < r.end and r.role in {"partner", role}]


def chunk(rows, strategy, width=32, overlap=6):
    """Filter by permission and date before calling. Never cross a handbook boundary."""
    if strategy not in ("clause", "window") or not 0 <= overlap < width:
        raise ValueError("Invalid chunk settings")
    groups = {}
    for r in rows:
        groups.setdefault((r.market, r.tier, r.start, r.end, r.role), []).append(r)
    result = []
    for (market, tier, *_), clauses in groups.items():
        header = f"{market} {tier} / "
        if strategy == "clause":
            result.extend(Chunk(header + c.text, (c,)) for c in clauses)
            continue
        words, spans = [], []
        for c in clauses:
            start = len(words)
            words.extend(c.text.split())
            spans.append((start, len(words), c))
        for left in range(0, len(words), width - overlap):
            right = left + width
            whole = tuple(c for a, b, c in spans if left <= a and b <= right)
            result.append(Chunk(header + " ".join(words[left:right]), whole, "window"))
            if right >= len(words):
                break
    return result


def tokens(text):
    return [t for t in re.findall("[a-z]+", text.lower()) if t not in STOP]


def bm25(queries, documents):
    """Robertson term weighting, k1=1.2, b=0.75, positive IDF."""
    docs = [Counter(tokens(d)) for d in documents]
    size = np.array([sum(d.values()) for d in docs])
    index = {}
    for j, doc in enumerate(docs):
        for word, n in doc.items():
            index.setdefault(word, []).append((j, n))
    scores = np.zeros((len(queries), len(docs)))
    for i, query in enumerate(queries):
        for word in sorted(set(tokens(query))):
            postings = index.get(word)
            if not postings:
                continue
            cols, freq = np.array(postings).T
            idf = np.log1p((len(docs) - len(cols) + .5) / (len(cols) + .5))
            scores[i, cols] += idf * 2.2 * freq / (freq + 1.2 * (.25 + .75 * size[cols] / size.mean()))
    return scores


def unit(x):
    length = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x / length, length


def backward(y, length, grad):
    return (grad - y * (grad * y).sum(axis=1, keepdims=True)) / length


class Encoder:
    """Tied bag-of-words towers, cosine similarity and in-batch cross entropy."""
    def __init__(self, questions, passages, labels, epochs=80):
        words = {w for s in questions + passages for w in tokens(s)}
        self.vocab = {w: i for i, w in enumerate(sorted(words))}
        self.w = np.random.default_rng(91).normal(0, .1, (len(words), 48))
        x, y = self.count(questions), self.count(passages)
        first = second = 0.
        for step in range(1, epochs + 1):
            q, qn = unit(x @ self.w)
            d, dn = unit(y @ self.w)
            logits = q @ d.T / .07
            err = np.exp(logits - logits.max(axis=1, keepdims=True))
            err /= err.sum(axis=1, keepdims=True)
            err[np.arange(len(x)), labels] -= 1
            err /= .07 * len(x)
            grad = x.T @ backward(q, qn, err @ d) + y.T @ backward(d, dn, err.T @ q)
            first = .9 * first + .1 * grad
            second = .999 * second + .001 * grad**2
            self.w -= .01 * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)

    def count(self, texts):
        out = np.zeros((len(texts), len(self.vocab)))
        for i, text in enumerate(texts):
            for term in tokens(text):
                if term in self.vocab:
                    out[i, self.vocab[term]] += 1
        return out

    def encode(self, texts):
        return unit(self.count(texts) @ self.w)[0]


def rank(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def fuse(*scores, depth=60, k=20):
    fused = np.zeros_like(scores[0], dtype=float)
    for s in scores:
        order = rank(s)[:, :depth]
        fused[np.arange(len(order))[:, None], order] += 1 / (k + 1 + np.arange(order.shape[1]))
    return fused


def train_ranker(x, y):
    """L2 logistic pointwise reranker over the top fused hard negatives and positives."""
    weights = np.zeros(x.shape[1])
    penalty = np.eye(len(weights)) * .5
    penalty[0, 0] = 0
    for _ in range(25):
        p = sigmoid(x @ weights)
        gradient = x.T @ (p - y) + penalty @ weights
        hessian = (x.T * (p * (1 - p))) @ x + penalty
        update = np.linalg.solve(hessian, gradient)
        weights -= update
        if np.linalg.norm(update) < 1e-8:
            break
    return weights


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def pair_features(encoder, queries, texts, ids, lexical, dense):
    # Separate agreement on the contract identity from agreement on the question.
    qs = [set(tokens(q)) for q in queries]
    ds = [set(tokens(t)) for t in texts]
    def topic(rows):
        return [" ".join(sorted(s - SCOPE)) for s in rows]

    topical = encoder.encode(topic(qs)) @ encoder.encode(topic(ds)).T
    features = []
    for i, row in enumerate(ids):
        q = qs[i]
        for j in row:
            d = ds[j]
            overlap = len((q & d) - SCOPE)
            same = (q & SCOPE) == (d & SCOPE)
            features.append([1., same, lexical[i, j], dense[i, j], topical[i, j],
                             overlap / max(1, len(q - SCOPE)), len(q - d - SCOPE),
                             len(q - SCOPE), same * topical[i, j]])
    return np.asarray(features)


def retrieve(encoder, chunks, queries):
    texts = [c.text for c in chunks]
    lexical = bm25(queries, texts)
    dense = encoder.encode(queries) @ encoder.encode(texts).T
    combined = fuse(lexical, dense)
    orders = {k: rank(s)[:, :TOP] for k, s in zip(METHODS, (lexical, dense, combined))}
    pairs = pair_features(encoder, queries, texts, orders["rrf"], lexical, dense)
    return orders, pairs


def train_encoder(index, train):
    ref = {c.evidence[0].source: j for j, c in enumerate(index)}
    tagged = [q for q in train if q.gold]
    return Encoder([q.query for q in tagged], [c.text for c in index],
                   [ref[q.gold] for q in tagged])


def fit(rows, train):
    # Keep all questions about an agreement in the same fold. For each market,
    # alternate which of its two training agreements trains the encoder.
    index = chunk(rows, "clause")
    fold = {f"{c.market} {c.tier}": (MARKETS.index(c.market) + TIERS.index(c.tier)) % 4
            for c in rows}
    if set(fold.values()) != {0, 1}:
        raise ValueError("Unexpected contract in training data")
    features, labels = [], []
    for holdout in (0, 1):
        fold_queries = [q for q in train if fold[q.query.split(" / ")[0]] == holdout]
        other = [q for q in train if fold[q.query.split(" / ")[0]] != holdout]
        fold_index = [c for c in index if fold[c.text.split(" / ")[0]] != holdout]
        encoder = train_encoder(fold_index, other)
        # Mine hard negatives from the entire training corpus with an encoder
        # that never saw this question's agreement in its gradient updates.
        orders, x = retrieve(encoder, index, [q.query for q in fold_queries])
        features.append(x)
        labels.extend(int(q.gold == index[j].evidence[0].source)
                      for q, ids in zip(fold_queries, orders["rrf"]) for j in ids)
    weights = train_ranker(np.vstack(features), np.array(labels))
    return train_encoder(index, train), weights


def search(model, chunks, queries):
    encoder, weights = model
    orders, x = retrieve(encoder, chunks, queries)
    probs = sigmoid(x @ weights).reshape(orders["rrf"].shape)
    order = rank(probs)
    orders["rerank"] = np.take_along_axis(orders["rrf"], order, axis=1)
    return orders, np.take_along_axis(probs, order, axis=1)


def candidates(model, chunks, queries):
    if not chunks or any(c.strategy != "clause" or len(c.evidence) != 1 for c in chunks):
        raise ValueError("Extractive answers require a nonempty single-clause index")
    orders, scores = search(model, chunks, queries)
    rows = []
    for i, query in enumerate(queries):
        hit = chunks[orders["rerank"][i, 0]]
        source, quote = None, None
        fact = hit.evidence[0]
        if set(tokens(query)) & SCOPE == {fact.market.lower(), fact.tier.lower()}:
            source, quote = fact.source, fact.text
        rows.append(dict(query=query, proposed=source, quote=quote, score=float(scores[i, 0]),
                         runner_up=float(scores[i, 1]) if scores.shape[1] > 1 else None,
                         top_hits=[
                             chunks[j].evidence[0].source for j in orders["rerank"][i, :3]]))
    return rows


def answer(row, threshold):
    """Original score-only baseline. Use ask() for user-facing queries."""
    if not (0 <= threshold <= 1.01):
        raise ValueError("Invalid threshold")
    if row["proposed"] is None or not threshold <= row["score"] <= 1:
        return {"answer": None, "citation": None}
    return {"answer": row["quote"], "citation": row["proposed"]}


def assess(rows, cases, threshold, sources=None):
    if sources is None:
        sources = {d.source: d.text for d in visible(build()[0], AS_OF, "partner")}
    if len(rows) != len(cases) or any(r["query"] != c.query for r, c in zip(rows, cases)):
        raise ValueError("Missing or misaligned predictions")
    right = wrong = false_answer = unnecessary = 0
    failures = Counter()
    for r, c in zip(rows, cases):
        decision = answer(r, threshold)
        pred = decision["citation"]
        if pred is not None:
            if pred not in sources or sources[pred] != decision["answer"]:
                raise ValueError("Invalid citation or altered quote")
            right += pred == c.gold
            wrong += pred != c.gold
            false_answer += c.gold is None
            if pred != c.gold:
                failures[c.kind] += 1
        else:
            unnecessary += c.gold is not None
    return dict(queries=len(cases), supported=sum(bool(c.gold) for c in cases),
                right=right, wrong=wrong, false_answer=false_answer, missed=unnecessary,
                errors_by_kind=dict(failures), utility=right - 4 * wrong)


def calibrate(rows, dev):
    # Abstaining on everything is an admissible policy. Ties prefer fewer errors.
    sources = {d.source: d.text for d in visible(build()[0], AS_OF, "partner")}

    def key(t):
        m = assess(rows, dev, t, sources)
        return m["utility"], -m["wrong"], t

    return max([i / 100 for i in range(101)] + [1.01], key=key)


def evaluate_retrieval(model, chunks, cases):
    supported = [c for c in cases if c.gold]
    orders, _ = search(model, chunks, [c.query for c in supported])
    result = {}
    available = {f.source for chunk_ in chunks for f in chunk_.evidence}
    result["intact"] = sum(q.gold in available for q in supported)
    for method, matrix in orders.items():
        ranks = np.array([
            next((k for k, j in enumerate(row, 1) if q.gold in {r.source for r in chunks[j].evidence}), 0)
            for q, row in zip(supported, matrix)])
        result[method] = dict(hit1=int(sum(ranks == 1)), hit5=int(sum((ranks > 0) & (ranks <= 5))),
                              mrr10=round(float(np.mean(1 / np.where(ranks, ranks, np.inf))), 4))
    return result


def run():
    docs, cases, owners = build()
    rows = visible(docs, AS_OF, "partner")
    train_rows = [c for c in rows if owners[c.market, c.tier] == "train"]
    model = fit(train_rows, cases["train"])
    index = chunk(rows, "clause")
    dev = candidates(model, index, [q.query for q in cases["dev"]])
    threshold = calibrate(dev, cases["dev"])
    test = cases["test"]
    predictions = candidates(model, index, [q.query for q in test])
    report = dict(snapshot=str(AS_OF), visible=len(rows), threshold=threshold,
                  sizes={k: len(v) for k, v in cases.items()},
                  retrieval={strategy: evaluate_retrieval(model, chunk(rows, strategy), test)
                             for strategy in ("window", "clause")},
                  development=assess(dev, cases["dev"], threshold),
                  unthresholded=assess(predictions, test, 0), selected=assess(predictions, test, threshold))
    trace = []
    for q, pred in zip(test, predictions, strict=True):
        trace.append(dict(query=q.query, kind=q.kind, gold=q.gold, top_hits=pred["top_hits"],
                          score=pred["score"], runner_up=pred["runner_up"],
                          **answer(pred, threshold)))
    return model, threshold, report, trace


def checked_answer(row, threshold, sources, as_of):
    """A quote must pass both the unchanged score cutoff and the evidence check."""
    verdict = grounding.check(row, sources, as_of)
    base = answer(row, threshold)
    if verdict != "supported":
        return dict(answer=None, citation=None, reason=verdict)
    return dict(**base, reason="supported" if base["citation"] else "below_cutoff")


def ask(model, threshold, query, as_of=None):
    """Look up one partner-visible fact under a single unambiguous effective date."""
    try:
        clean, snapshot = grounding.dated_query(query, as_of)
    except ValueError as exc:
        return dict(answer=None, citation=None, reason=str(exc), as_of=None, score=None)
    rows = visible(build()[0], snapshot, "partner")
    if not rows:
        return dict(answer=None, citation=None, reason="no_version", as_of=str(snapshot), score=None)
    row = candidates(model, chunk(rows, "clause"), [clean])[0]
    decision = checked_answer(row, threshold, {r.source: r for r in rows}, snapshot)
    return dict(**decision, as_of=str(snapshot), score=row["score"])


# These are known regression probes. No requested attribute below is present
# in the partner view of the evaluation snapshot. Keep them out of training.
MISSING_ATTRIBUTES = (
    "What is the weight of a sealed carton?",
    "Which carrier handles standard delivery?",
    "What is the sales tax rate on freight?",
    "What payment methods do you accept?",
    "Where do I email a billing dispute?",
    "What is the return address for unopened merchandise?",
    "Who insures the shipment against damage?",
    "What does it cost to cancel a wholesale order?",
    "Who handles replacement parts under warranty?",
    "What is the annual volume rebate percentage?",
)


def attribute_suite(model, threshold):
    """Compare fixed policies on exactly the same ranked candidates, including misses."""
    docs, splits, _ = build()
    visible_rows = visible(docs, AS_OF, "partner")
    sources = {r.source: r for r in visible_rows}
    scopes = sorted({c.query.split(" / ")[0] for c in splits["test"]})
    queries = [c.query for c in splits["test"]]
    queries.extend(f"{scope} / {question}" for question in MISSING_ATTRIBUTES for scope in scopes)
    if len(queries) != len(set(queries)):
        raise ValueError("Duplicate probe")
    predictions = candidates(model, chunk(visible_rows, "clause"), queries)
    cases = {c.query: c for c in splits["test"]}
    trace = []
    for q, pred in zip(queries, predictions, strict=True):
        if pred["query"] != q:
            raise ValueError("Misaligned query")
        case = cases.get(q)
        if pred["proposed"] is not None and grounding.check(pred, sources, AS_OF) == "invalid_evidence":
            raise ValueError("Invalid proposed evidence")
        trace.append(dict(query=q, kind=case.kind if case else "missing_attribute",
                          gold=case.gold if case else None, proposed=pred["proposed"],
                          score=pred["score"], check=grounding.check(pred, sources, AS_OF),
                          baseline=answer(pred, threshold), strict_score=answer(pred, .90),
                          checked=checked_answer(pred, threshold, sources, AS_OF)))

    def summarize(group):
        counts = {}
        for policy in ("baseline", "strict_score", "checked"):
            issued = [r for r in group if r[policy]["citation"] is not None]
            right = sum(r[policy]["citation"] == r["gold"] for r in issued)
            counts[policy] = dict(correct=right, wrong=len(issued) - right, held=len(group) - len(issued))
        return counts

    report = dict(supported=summarize([r for r in trace if r["gold"]]),
                  outside=summarize([r for r in trace if not r["gold"] and r["kind"] != "missing_attribute"]),
                  missing=summarize([r for r in trace if r["kind"] == "missing_attribute"]))
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory for metrics, traces and source clauses")
    parser.add_argument("--ask", help="One question prefixed by Market Tier /")
    parser.add_argument("--as-of", help="Partner lookup date in YYYY-MM-DD, for --ask only")
    args = parser.parse_args()
    if args.as_of is not None and args.ask is None:
        parser.error("--as-of requires --ask")
    model, threshold, report, trace = run()
    if args.ask is None or args.out:
        report["attribute_check"], checks = attribute_suite(model, threshold)
        if args.ask is None:
            print(json.dumps(report, indent=2, allow_nan=False))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            data = {"metrics": report, "trace": trace, "attribute_trace": checks, "sources": {
                r.source: r.text for r in visible(build()[0], AS_OF, "partner")}}
            for name, values in data.items():
                (args.out / f"{name}.json").write_text(
                    json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.ask is not None:
        print(json.dumps(ask(model, threshold, args.ask, args.as_of), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
