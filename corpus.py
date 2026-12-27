"""Fictional reseller terms. No source records or external data files."""
from dataclasses import dataclass
from datetime import date
import random

MARKETS = "Amber Birch Cedar Dune Elm Flint Grove Hazel Iris Jade Larch Moss".split()
TIERS = "Core Select Prime Plus".split()
AS_OF = date(2026, 7, 1)
VERSIONS = (
    ("r1", date(2025, 1, 1), date(2026, 4, 1)),
    ("r2", date(2026, 4, 1), date(2026, 10, 1)),
    ("r3", date(2026, 10, 1), date(2027, 4, 1)),
)


@dataclass(frozen=True)
class Clause:
    source: str
    market: str
    tier: str
    start: date
    end: date
    role: str
    text: str


@dataclass(frozen=True)
class Case:
    query: str
    gold: str | None
    kind: str


# Each row has two training phrases, one development phrase, one test phrase.
# Questions deliberately use words such as "bill" when the policy says "invoice".
RULES = [
    ("Minimum shipment size is {n} sealed cartons per purchase order.",
     "What is the smallest order I can place?", "How many boxes must we buy at once?",
     "Is there a minimum number of boxes to buy?", "How many cartons in the smallest purchase?"),
    ("Standard delivery takes {n} business days from dispatch to the receiving dock.",
     "When will regular freight arrive?", "How many days does standard shipping take?",
     "What is the transit time for regular delivery?", "After dispatch when should regular shipping arrive?"),
    ("To receive free freight the merchandise subtotal must reach {n} credits before tax.",
     "At what spend do shipping charges disappear?", "What order value qualifies for free delivery?",
     "How much should we spend to waive delivery charges?", "At what subtotal does freight become free?"),
    ("Payment is due within {n} calendar days of the invoice date.",
     "How long until we have to pay the bill?", "When is invoice settlement due?",
     "How much time is allowed for settling the bill?", "When must we pay an invoice?"),
    ("Billing disputes must be submitted within {n} days of invoice receipt.",
     "How long do we have to challenge a bill?", "When must I report an incorrect invoice?",
     "How many days to dispute a charge on my bill?", "What is the deadline to challenge an incorrect bill?"),
    ("Unopened merchandise may be returned for credit within {n} days of delivery.",
     "How long can we send back unused goods?", "When does the return window for sealed goods close?",
     "How long after receipt can unopened goods go back?", "Can I send back sealed merchandise and by when?"),
    ("Transit damage must be reported with photographs within {n} hours of receipt.",
     "What is the reporting period for broken goods?", "How many hours to flag damage in shipping?",
     "When should I notify you of damaged merchandise?", "How soon do I report boxes broken in transit?"),
    ("Wholesale order cancellation is allowed for {n} hours after confirmation.",
     "How long can we call off an order?", "When can we still cancel a confirmed purchase?",
     "What is the order cancellation window?", "How many hours do I have to call off a purchase?"),
    ("Replacement parts carry a warranty of {n} months starting on the delivery date.",
     "How many months are spare parts covered?", "How long is the warranty for a replacement?",
     "When does protection for spare parts run out?", "How long are replacement parts covered?"),
    ("The rebate for annual volume is posted {n} days after year end.",
     "When will the annual discount appear?", "How long to get a year end rebate?",
     "When is my volume discount credited?", "When do we get our yearly rebate?"),
]
# Separate phrasings for the same failure families. Restricted, retired and
# future-only facts really do exist in the unfiltered corpus.
GAPS = {
    "restricted": ("What is my credit ceiling?", "What is our maximum credit line?",
                   "How much credit can we draw?", "What is our revolving credit limit?"),
    "retired": ("What was the prompt settlement bonus?", "What discount for early payment?",
                "Can we save on invoices by paying early?", "Is there a rebate for paying the invoice early?"),
    "future": ("Is weekend service available?", "What surcharge applies to Saturday deliveries?",
               "What is the fee for shipping on Saturday?", "How much extra is weekend delivery?"),
    "missing": ("Who will collect a return?", "Who pays for return postage?",
                "Which party covers transport for returns?", "Who pays the freight on returned goods?"),
    "two_rules": ("When to pay and how to report damage?", "What are the billing and delivery deadlines?",
                  "What are the return and warranty periods?", "How long to challenge a bill and cancel an order?"),
}


def partition(i, j):
    # Hold out combinations. Every market and tier individually occurs in train.
    return ("train", "train", "dev", "test")[(i + j) % 4]


def build():
    rng = random.Random(8051)
    clauses, splits = [], {name: [] for name in ("train", "dev", "test")}
    owners = {}
    for i, market in enumerate(MARKETS):
        for j, tier in enumerate(TIERS):
            group = partition(i, j)
            owners[market, tier] = group
            prefix = f"{market} {tier} / "
            for version, start, end in VERSIONS:
                texts = [(r[0], "partner", k) for k, r in enumerate(RULES)]
                texts.append(("The revolving credit limit is {n} thousand credits per partner.",
                              "finance", None))
                if version == "r1":
                    texts.append(("Early payment of an invoice earns a rebate of {n} credits.",
                                  "partner", None))
                if version == "r3":
                    texts.append(("Weekend delivery costs an extra {n} credits per order.",
                                  "partner", None))
                rng.shuffle(texts)
                for number, (template, role, key) in enumerate(texts, 1):
                    source = f"{market}-{tier}-{version}#{number}"
                    item = Clause(source, market, tier, start, end, role,
                                  template.format(n=rng.randint(2, 30)))
                    clauses.append(item)
                    if version == "r2" and key is not None:
                        for p in {"train": [1, 2], "dev": [3], "test": [4]}[group]:
                            splits[group].append(Case(prefix + RULES[key][p], source, "answerable"))
            for reason, questions in GAPS.items():
                for p in {"train": [0, 1], "dev": [2], "test": [3]}[group]:
                    splits[group].append(Case(prefix + questions[p], None, reason))
    return clauses, splits, owners
