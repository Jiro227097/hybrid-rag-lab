"""Small, inspectable evidence contract for the synthetic English handbooks.

The query must request one known attribute of one topic. The retrieved text
must independently contain that topic and a value of the right type. Rules
never inspect the answer key, document number, model score or question ID.
"""
from datetime import date
import re

from corpus import AS_OF, MARKETS, TIERS

ISO = re.compile(r"(?<!\w)\d{4}-\d{2}-\d{2}(?!\w)")
OTHER_DATE = re.compile(
    r"\b(?:\d{4}|\d{1,2}[/-]\d{1,2}|today|tomorrow|yesterday|last year|next year)\b", re.I
)
SCOPES = {f"{market} {tier}".lower(): f"{market} {tier}" for market in MARKETS for tier in TIERS}


def dated_query(query, as_of=None):
    """Resolve one explicit date before retrieval. Never select a conflicting version."""
    scope, sep, body = query.partition("/")
    name = SCOPES.get(scope.strip().lower())
    if not name or not sep or not body.strip():
        raise ValueError("scope_required")
    explicit = ISO.findall(body)
    if len(explicit) > 1:
        raise ValueError("ambiguous_date")
    try:
        if isinstance(as_of, str) and ISO.fullmatch(as_of):
            as_of = date.fromisoformat(as_of)
        if as_of is not None and type(as_of) is not date:
            raise ValueError
        embedded = date.fromisoformat(explicit[0]) if explicit else None
    except ValueError:
        raise ValueError("invalid_date") from None
    if embedded and as_of and embedded != as_of:
        raise ValueError("conflicting_date")
    if embedded:
        body = re.sub(r"(?:\b(?:as of|on|at|for)\s+)?" + explicit[0], " ", body, flags=re.I)
    if OTHER_DATE.search(body):
        raise ValueError("unsupported_date")
    return f"{name} / {' '.join(body.split())}", embedded or as_of or AS_OF


# Query topic, required value in the source, and expected measurement family.
# In particular, a cancellation deadline cannot support a cancellation fee.
FIELDS = {
    "minimum_cartons": (r"cartons?|boxes|minimum order|smallest order",
                        r"minimum shipment size is \d+ sealed cartons", "quantity"),
    "freight_threshold": (r"free (?:freight|shipping|delivery)|(?:freight|shipping|delivery) "
                          r"(?:is|becomes?|be) free|waive delivery charges|shipping charges disappear",
                          r"free freight .*subtotal must reach \d+ credits", "threshold"),
    "delivery_time": (r"regular (?:freight|shipping|delivery)|standard (?:freight|shipping|delivery)|"
                      r"transit time|arriv\w*|dispatch",
                      r"standard delivery takes \d+ business days", "time"),
    "payment_due": (r"pay(?:ment|ing)?|settle\w*|invoice due|bill due",
                    r"payment is due within \d+ calendar days", "time"),
    "dispute_window": (r"disput\w*|challeng\w*|incorrect (?:bill|invoice)|billing error",
                       r"billing disputes .*within \d+ days", "time"),
    "return_window": (r"returns?|send back|go back", r"returned .*within \d+ days", "time"),
    "damage_window": (r"damag\w*|broken", r"transit damage .*within \d+ hours", "time"),
    "cancellation_window": (r"cancel\w*|call off", r"order cancellation .*for \d+ hours", "time"),
    "warranty_period": (r"warrant\w*|(?:replacement|spare) parts",
                        r"warranty of \d+ months", "time"),
    "rebate_date": (r"rebates?|(?:annual|yearly|volume) discount",
                    r"rebate for annual volume is posted \d+ days", "time"),
}

TIME = r"when|how (?:soon|long|late|much time)|deadlines?|period|window|duration|time|days?|months?|hours?"
QUANTITY = r"(?:how many|minimum|smallest|fewest|few)"
THRESHOLD = r"threshold|subtotal|order value|minimum|spend|how much|qualif\w*"
# A question requesting these additional fields needs evidence outside this contract.
OTHER_FIELD = (
    r"who|whom|whose|where|why|contact|phone|address|email|e-mail|carrier|courier|provider|"
    r"forms?|methods?|channel|weight|percentage|percent|rate|tax|price|costs?|fees?|penalt\w*|"
    r"insurance|insurer|refund amount|documentation|evidence|exceptions?|exempt\w*"
)


def contains(pattern, text):
    return re.search(r"\b(?:" + pattern + r")\b", text) is not None


def requested_field(query):
    """A conservative single-field parser. Unsupported requests go to review."""
    text = query.partition("/")[2].strip().lower().rstrip("?.!")
    # A trailing time qualifier can modify the same action.
    text = re.sub(r"\band (?:by )?when$", " when", text)
    if re.search(r"[?;:%/]", text) or contains(r"and|or|also|both|compare|versus|plus", text):
        return None
    if contains(OTHER_FIELD, text):
        return None
    if contains(TIME, text):
        family = "time"
    elif contains(QUANTITY, text) and contains(r"cartons?|boxes|smallest (?:order|purchase)", text):
        family = "quantity"
    elif contains(THRESHOLD, text):
        family = "threshold"
    else:
        return None
    hits = [key for key, (topic, _, kind) in FIELDS.items()
            if kind == family and contains(topic, text)]
    return hits[0] if len(hits) == 1 else None


def evidence_field(text):
    hits = [key for key, (_, evidence, _) in FIELDS.items() if contains(evidence, text.lower())]
    return hits[0] if len(hits) == 1 else None


def check(row, sources, as_of):
    """Check the proposed quote against the authorized snapshot, before any cutoff."""
    source = row["proposed"]
    if source is None:
        return "scope_mismatch"
    clause = sources.get(source)
    if (not clause or clause.role != "partner" or not clause.start <= as_of < clause.end
            or clause.text != row["quote"] or clause.source != source
            or not row["query"].startswith(f"{clause.market} {clause.tier} / ")):
        return "invalid_evidence"
    field = requested_field(row["query"])
    if field is None:
        return "unsupported_request"
    if field != evidence_field(clause.text):
        return "attribute_mismatch"
    return "supported"
