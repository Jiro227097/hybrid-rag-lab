"""Regression checks for retrieval quality, boundaries and error accounting."""
from datetime import date
from itertools import combinations
import unittest

import rag
import grounding
import numpy as np
from corpus import AS_OF, build

# Separately authored after the first failure review and without reading the
# field rules. The separate event-timing patch preserves these original counts.
# Repeating 20 phrasings across 12 markets does not produce 240 intents.
HELD_OUT_SUPPORTED = (
    ('How many cartons have to go in a single order?', 'sealed cartons'),
    ('After dispatch how many business days does transit normally take?', 'standard delivery'),
    ('Is there a minimum subtotal for free delivery?', 'free freight'),
    ('How many calendar days do we have to pay after invoicing?', 'payment is due'),
    ('Can you give me the deadline for filing a billing dispute?', 'billing disputes'),
    ('How long after delivery may I return an unopened order?', 'returned for credit'),
    ('How many hours after receipt can I report freight damage?', 'transit damage'),
    ('When is the latest time for cancelling a confirmed wholesale order?', 'order cancellation'),
    ('What is the warranty period on a replacement part?', 'replacement parts'),
    ('When is the annual volume rebate paid out?', 'annual volume'),
)
HELD_OUT_MISSING = (
    'How much does an additional carton cost?',
    'Does standard delivery include insurance?',
    'Who pays the tax on a free freight order?',
    'Which bank handles invoice payments?',
    'What documents are required to challenge a disputed invoice?',
    'What is the restocking charge on returned merchandise?',
    'Where do we upload photos for goods damaged in transit?',
    'How much will you charge me for cancelling the order?',
    'Can I extend my replacement parts warranty?',
    'How much do I need to spend to qualify for a volume rebate?',
)


# Separate writer, six adjacent events. Now regression cases, not fresh evidence.
EVENT_PAIRS = (
    ('Standard delivery takes',
     'How many business days does a standard shipment take to reach our dock once it leaves the warehouse?',
     'How many business days does it take for a standard shipment to leave the warehouse once we place the order?'),
    ('Billing disputes must',
     'After we receive an invoice, how long do we have to file a billing dispute?',
     'After we file a billing dispute, how long does the supplier have to resolve it?'),
    ('Unopened merchandise',
     'How soon after delivery do I need to return an unopened item to get a credit?',
     'How soon after I return an unopened item will the credit show up on my account?'),
    ('Transit damage must',
     'If a shipment arrives damaged, how soon must I report the damage and send photos?',
     'If a shipment arrives damaged, how soon will I get a replacement after I report the damage and send photos?'),
    ('Wholesale order cancellation',
     'Once a wholesale order is confirmed, how much time do I have to cancel it?',
     'Once I cancel a confirmed wholesale order, how much time will it take to get my money back?'),
    ('Replacement parts carry',
     'How many months after delivery does the warranty on a replacement part expire?',
     'How many months after delivery do I have to register a replacement part for warranty coverage?'),
)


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

    def test_attribute_ablation_on_identical_candidates(self):
        report, trace = rag.attribute_suite(self.model, self.threshold)
        self.assertEqual(len(trace), 300)
        self.assertEqual(len({r["query"] for r in trace}), len(trace))
        for key, n, metric, counts in [
            ("supported", 120, "correct", [96, 12, 96]),
            ("outside", 60, "wrong", [12, 0, 0]),
            ("missing", 120, "wrong", [56, 24, 0]),
        ]:
            for policy, expected in zip(("baseline", "strict_score", "checked"), counts):
                with self.subTest(group=key, policy=policy):
                    self.assertEqual(sum(report[key][policy].values()), n)
                    self.assertEqual(report[key][policy][metric], expected)
        for row in trace:
            if row["checked"]["citation"] is not None:
                self.assertEqual(row["check"], "supported")
                self.assertEqual(row["checked"]["citation"], row["gold"])
                self.assertEqual(row["checked"]["answer"], row["baseline"]["answer"])

    def test_held_out_paraphrases_without_tuning(self):
        """The same retrieved rows go through both policies. Gold is scoring-only."""
        known = {c.query.split(" / ")[1].casefold() for group in self.cases.values() for c in group}
        known.update(q.casefold() for q in rag.MISSING_ATTRIBUTES)
        scopes = sorted({c.query.split(" / ")[0] for c in self.cases["test"]})
        sources = {row.source: row for row in self.allowed}
        self.assertEqual(len(scopes), 12)
        expected = {
            "supported": {"baseline": [94, 0, 26], "checked": [94, 0, 26]},
            "missing": {"baseline": [0, 60, 60], "checked": [0, 0, 120]},
        }
        groups = {"supported": HELD_OUT_SUPPORTED, "missing": [(q, None) for q in HELD_OUT_MISSING]}
        for group, templates in groups.items():
            queries, labels = [], []
            for text, anchor in templates:
                self.assertNotIn(text.casefold(), known)
                known.add(text.casefold())
                for scope in scopes:
                    hits = [r.source for r in self.allowed if anchor and anchor in r.text.lower()
                            and scope == f"{r.market} {r.tier}"]
                    self.assertEqual(len(hits), int(anchor is not None))
                    queries.append(f"{scope} / {text}")
                    labels.append(hits[0] if hits else None)
            self.assertEqual(len(queries), 120)
            rows = rag.candidates(self.model, self.index, queries)
            totals = {"baseline": [0, 0, 0], "checked": [0, 0, 0]}
            for query, row, gold in zip(queries, rows, labels, strict=True):
                self.assertEqual(query, row["query"])
                before = rag.answer(row, self.threshold)
                after = rag.checked_answer(row, self.threshold, sources, AS_OF)
                for policy, result in [("baseline", before), ("checked", after)]:
                    key = result["citation"]
                    if key is not None:
                        self.assertEqual(result["answer"], sources[key].text)
                    # Columns are correct, wrong, held.
                    totals[policy][2 if key is None else int(key != gold)] += 1
            self.assertEqual(totals, expected[group])

    def test_wrong_attribute_fails_even_with_high_score(self):
        for body in ("What does it cost to cancel a wholesale order?",
                     "Who handles replacement parts under warranty?",
                     "How long to challenge a bill and cancel an order?"):
            query = "Amber Plus / " + body
            pred = rag.candidates(self.model, self.index, [query])[0]
            self.assertIsNotNone(rag.answer(pred, self.threshold)["citation"])
            result = rag.ask(self.model, 0, query)
            self.assertEqual(result["reason"], "unsupported_request")
            self.assertIsNone(result["citation"])
            self.assertIsNone(result["answer"])

    def test_refund_clock_is_not_a_cancellation_window(self):
        # A real review failure at a retrieval score of about 0.858.
        scope = "Amber Plus / "
        for text in ("When will I receive my refund after I cancel a wholesale order?",
                     "How many days until my billing dispute is resolved?",
                     "What is the deadline to activate a warranty on spare parts?",
                     "How long after payment until I receive a reimbursement?"):
            with self.subTest(text=text):
                held = rag.ask(self.model, 0, scope + text)
                self.assertEqual(held["reason"], "unsupported_request")
                self.assertIsNone(held["citation"])
                self.assertIsNone(held["answer"])

    def test_adjacent_events_on_identical_contracts(self):
        scopes = sorted({q.query.split(" / ")[0] for q in self.cases["test"]})
        sources = {r.source: r for r in self.allowed}
        self.assertEqual((len(scopes), len(EVENT_PAIRS)), (12, 6))
        for available in (True, False):
            queries, labels = [], []
            for prefix, supported, unavailable in EVENT_PAIRS:
                for scope in scopes:
                    key, = [r.source for r in self.allowed if r.text.startswith(prefix)
                            and scope == f"{r.market} {r.tier}"]
                    queries.append(scope + " / " + (supported if available else unavailable))
                    labels.append(key if available else None)
            rows = rag.candidates(self.model, self.index, queries)
            totals = [[0, 0, 0], [0, 0, 0]]
            for query, row, gold in zip(queries, rows, labels, strict=True):
                self.assertEqual(row["query"], query)
                before = rag.answer(row, self.threshold)
                after = rag.checked_answer(row, self.threshold, sources, AS_OF)
                for counts, result in zip(totals, (before, after), strict=True):
                    key = result["citation"]
                    counts[2 if key is None else int(key != gold)] += 1
                    if key is not None:
                        self.assertEqual(result["answer"], sources[key].text)
                if not available:
                    self.assertIsNone(after["citation"], query)
            expected = [[48, 0, 24], [48, 0, 24]] if available else [[0, 47, 25], [0, 0, 72]]
            self.assertEqual(totals, expected)

    def test_accurate_quote_can_still_be_off_topic(self):
        sources = {r.source: r for r in self.allowed}
        query = "Amber Plus / How long can I cancel my order?"
        result = rag.ask(self.model, self.threshold, query)
        self.assertIn("16 hours", result["answer"])
        row = dict(proposed=result["citation"], quote=result["answer"],
                   query="Amber Plus / How long are replacement parts covered?", score=.99)
        checked = rag.checked_answer(row, self.threshold, sources, AS_OF)
        self.assertEqual(checked["reason"], "attribute_mismatch")
        self.assertIsNone(checked["answer"])
        row.update(query=query, quote="No cancellation fee.")
        self.assertEqual(grounding.check(row, sources, AS_OF), "invalid_evidence")
        row.update(quote=result["answer"])
        self.assertEqual(grounding.check(row, sources, date(2025, 1, 1)), "invalid_evidence")

    def test_as_of_changes_both_source_and_value(self):
        question = "Amber Plus / At what subtotal does freight become free?"
        dated = question[:-1] + " on 2026-01-01?"
        first = rag.ask(self.model, self.threshold, dated)
        second = rag.ask(self.model, self.threshold, question)
        self.assertEqual(first["as_of"], "2026-01-01")
        self.assertIn("10 credits", first["answer"])
        self.assertIn("-r1#", first["citation"])
        self.assertIn("27 credits", second["answer"])
        self.assertIn("-r2#", second["citation"])
        self.assertEqual(first, rag.ask(self.model, self.threshold, question, "2026-01-01"))
        self.assertEqual(first, rag.ask(self.model, self.threshold, dated, date(2026, 1, 1)))

    def test_conflicting_invalid_and_out_of_range_dates_hold(self):
        question = "Amber Plus / At what subtotal does freight become free "
        for end, option, reason in [
            ("on 2026-01-01?", "2026-07-01", "conflicting_date"),
            ("on 2026-01-01 or 2026-10-01?", None, "ambiguous_date"),
            ("on 2026-02-30?", None, "invalid_date"),
            ("on 2026-1-2?", None, "unsupported_date"),
            ("in 2025?", None, "unsupported_date"),
            ("today?", None, "unsupported_date"),
            ("on 2027-04-01?", None, "no_version"),
            ("?", "bad", "invalid_date"),
        ]:
            with self.subTest(suffix=end):
                result = rag.ask(self.model, self.threshold, question + end, option)
                self.assertEqual(result["reason"], reason)
                self.assertIsNone(result["answer"])
                self.assertIsNone(result["citation"])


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
