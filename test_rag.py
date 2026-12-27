"""Regression checks for retrieval quality, boundaries and error accounting."""
from datetime import date
from itertools import combinations
import unittest

import rag
import numpy as np
from corpus import AS_OF, build


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.cases, cls.groups = build()
        cls.allowed = rag.visible(cls.docs, AS_OF, "partner")
        cls.index = rag.chunk(cls.allowed, "clause")
        cls.model, cls.threshold, cls.report, cls.trace = rag.run()

    def test_disjoint_agreements_and_question_wording(self):
        self.assertEqual(len(self.docs), len({c.source for c in self.docs}))
        for a, b in combinations(self.cases.values(), 2):
            for side in (0, 1):
                left = {c.query.split(" / ")[side] for c in a}
                right = {c.query.split(" / ")[side] for c in b}
                self.assertFalse(left & right)
        with self.assertRaisesRegex(ValueError, "training"):
            rag.fit(self.allowed, self.cases["train"])

    def test_version_boundaries_are_half_open(self):
        for month, version in [(3, "r1"), (4, "r2"), (9, "r2"), (10, "r3")]:
            docs = rag.visible(self.docs, date(2026, month, 1), "partner")
            self.assertTrue(docs)
            self.assertTrue(all(f"-{version}#" in d.source for d in docs))
        self.assertFalse(rag.visible(self.docs, date(2030, 1, 1), "partner"))

    def test_role_fails_closed(self):
        with self.assertRaises(ValueError):
            rag.visible(self.docs, AS_OF, "manager")
        full = rag.visible(self.docs, AS_OF, "finance")
        self.assertEqual(len(full) - len(self.allowed), 48)
        self.assertTrue(all(c.role == "partner" for c in self.allowed))
        self.assertNotIn("revolving", self.model[0].vocab)

    def test_window_grants_credit_only_for_intact_evidence(self):
        for item in rag.chunk(self.allowed, "window"):
            self.assertLessEqual(len(item.text.split(" / ")[1].split()), 32)
            for clause in item.evidence:
                self.assertIn(clause.text, item.text)
                self.assertTrue(item.text.startswith(f"{clause.market} {clause.tier} / "))
        self.assertFalse(any(c.evidence for c in rag.chunk(self.allowed[:2], "window", 3, 1)))
        with self.assertRaises(ValueError):
            rag.chunk(self.allowed, "window", 5, 5)

    def test_gradient_of_normalization(self):
        x = np.array([[1.5, 2., -1.2]])
        grad = np.array([[.1, .3, .7]])
        analytic = rag.backward(*rag.unit(x), grad)
        numeric = []
        for step in np.eye(3) * 1e-6:
            delta = np.sum((rag.unit(x + step)[0] - rag.unit(x - step)[0]) * grad)
            numeric.append(delta / 2e-6)
        np.testing.assert_allclose(analytic[0], numeric, atol=1e-8)

    def test_fusion_uses_rank_not_score(self):
        a = np.array([[9., 5., 0.]])
        b = np.array([[0., 1., 10.]])
        combined = rag.fuse(a, b, depth=2, k=1)
        np.testing.assert_allclose(combined, [[.5, 2 / 3, .5]])
        np.testing.assert_allclose(rag.fuse(a * 1000, b), rag.fuse(a, b))

    def test_missing_or_ambiguous_scope_stops_answer(self):
        queries = ["When do I pay?", "Amber invoice?", "Amber Core Plus invoice?"]
        for row in rag.candidates(self.model, self.index, queries):
            self.assertIsNone(rag.answer(row, 0)["citation"])
        with self.assertRaises(ValueError):
            rag.candidates(self.model, rag.chunk(self.allowed, "window"), queries)

    def test_nan_never_triggers_an_answer(self):
        row = {"proposed": "x", "score": float("nan"), "quote": "test"}
        self.assertIsNone(rag.answer(row, .5)["answer"])
        with self.assertRaises(ValueError):
            rag.answer(row, float("nan"))

    def test_every_returned_quote_is_verbatim_and_authorized(self):
        allowed = {c.source: c for c in self.allowed}
        seen = set()
        for case, row in zip(self.cases["test"], self.trace, strict=True):
            self.assertEqual(case.query, row["query"])
            self.assertNotIn(case.query, seen)
            seen.add(case.query)
            self.assertTrue(set(row["top_hits"]) <= allowed.keys())
            if row["citation"] is None:
                self.assertIsNone(row["answer"])
                continue
            doc = allowed[row["citation"]]
            self.assertEqual(doc.text, row["answer"])
            self.assertTrue(case.query.startswith(f"{doc.market} {doc.tier} / "))
        self.assertEqual(len(seen), 180)

    def test_errors_include_unsupported_answers(self):
        errors = [r for r in self.trace if r["citation"] and r["gold"] != r["citation"]]
        selected = self.report["selected"]
        self.assertEqual(len(errors), selected["wrong"])
        self.assertEqual(sum(not r["gold"] for r in errors), selected["false_answer"])
        self.assertEqual(selected["utility"], selected["right"] - 4 * len(errors))
        with self.assertRaises(ValueError):
            rag.assess(self.trace[:-1], self.cases["test"], self.threshold)

    def test_score_rejects_altered_or_disallowed_quotes(self):
        case = self.cases["test"][0]
        row = dict(query=case.query, score=1., proposed=case.gold, quote="altered")
        with self.assertRaisesRegex(ValueError, "citation"):
            rag.assess([row], [case], .15)
        hidden = next(d for d in self.docs if d.role == "finance")
        row.update(proposed=hidden.source, quote=hidden.text)
        with self.assertRaisesRegex(ValueError, "citation"):
            rag.assess([row], [case], .15)

    def test_snapshot_regression(self):
        self.assertEqual(self.report["sizes"], {"train": 720, "dev": 180, "test": 180})
        result = self.report["retrieval"]["clause"]
        self.assertEqual([result[k]["hit1"] for k in rag.METHODS], [72, 108, 115, 108])
        self.assertEqual(self.report["retrieval"]["window"]["intact"], 104)
        self.assertEqual(self.threshold, .15)
        self.assertEqual(self.report["selected"]["right"], 96)
        self.assertEqual(self.report["selected"]["errors_by_kind"], {"two_rules": 12})


class EvidenceSetTests(unittest.TestCase):
    def test_only_complete_evidence_is_credited(self):
        import evidence_sets
        import challenge

        report = evidence_sets.compare(challenge.cases())
        self.assertEqual((report["queries"], report["phrasings"]), (240, 20))
        for metrics in report["outcomes"].values():
            for group, count in [("all", 240), ("single", 72), ("double", 120), ("partial", 48)]:
                self.assertEqual(sum(metrics[group].values()), count)
        self.assertEqual(report["outcomes"]["single"]["double"]["complete"], 0)
        self.assertEqual(report["outcomes"]["split"]["double"],
                         dict(complete=48, wrong=10, held=62))
        self.assertEqual(report["outcomes"]["split"]["partial"]["held"], 48)

    def test_duplicate_or_incomplete_evidence_defers(self):
        from evidence_sets import issue

        sources = {"a": "first", "b": "second"}
        a = dict(proposed="a", quote="first", score=.9)
        b = dict(proposed="b", quote="second", score=.8)
        self.assertEqual(issue([a, b], .15, sources), sources)
        for rows in [[a, a], [a, dict(b, score=.1)]]:
            self.assertEqual(issue(rows, .15, sources), {})
        with self.assertRaises(ValueError):
            issue([a, dict(b, quote="wrong")], .15, sources)


if __name__ == "__main__":
    unittest.main()
