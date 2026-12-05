"""Deterministic synthesis of the eight entity types, in Indian formats.

Entities are generated HERE, in code, not by a model. Three reasons, and the
third is the one that matters:

  1. Coverage. A model asked for "a sentence with a phone number" produces the
     two or three shapes it finds most likely. This walks the format taxonomy,
     so rare-but-real shapes (toll-free, STD landline, short codes) appear in
     proportion rather than not at all.
  2. Cost. Free, and instant, for all 42,000.
  3. GROUND TRUTH. The pipeline knows the exact string that must appear in the
     English sentence and survive into the Telugu. That turns entity
     preservation into `entity in telugu`, a deterministic check no judge can
     be talked out of -- a far stronger gate than anything scored 0.0-1.0.

Everything is seeded, so the same seed reproduces the same corpus.

INDIAN FORMATS ARE THE POINT. A corpus that teaches Western conventions to a
Telugu MT model is worse than no corpus:

    grouping   1,23,456     NOT 123,456      (2-2-3 from the right: lakh/crore)
    dates      15/08/2026   NOT 08/15/2026   (day first)
    large      Rs 25 lakh   NOT Rs 2,500,000
    phone      +91 98765 43210, 040-2345 6789, 1800-123-4567
    ids        ramesh@okhdfcbank (UPI), GSTIN 36... (36 = Telangana)

Regional detail is deliberate: STD codes and GSTIN state codes are weighted
toward Telugu-speaking states, so the corpus looks like the mail its readers
actually receive.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass

CATEGORIES = (
    "phone_numbers",
    "currencies",
    "dates",
    "times",
    "numbers",
    "urls",
    "emails",
    "user_ids",
)


@dataclass(frozen=True)
class Entity:
    """One synthesised entity and everything the pipeline needs to police it.

    `text` is the exact string that must appear in the English sentence and,
    subject to `policy`, in the Telugu translation.
    """
    category: str
    variant: str
    text: str
    # How this entity must survive translation. See entities/validate.py.
    #   "exact"   the whole string, byte for byte (urls, emails, ids)
    #   "digits"  every digit, in order; surrounding words may translate
    #             (dates: the month name SHOULD become Telugu; times: AM/PM)
    policy: str
    # What this entity is ABOUT, when that is knowable from the entity itself.
    # A pincode is postal; a GSTIN is tax; a flipkart.com URL is retail. The
    # composer uses it to pick a context the entity can actually appear in.
    #
    # Added after the first 42,000 run: contexts were assigned round-robin
    # regardless of variant, which produced "Add 2 crore grains of fine salt to
    # the mixing vat" and "verify your seat allotment at www.flipkart.com".
    # The judge rejected 2,675 of those, correctly.
    sector: str = ""


# --------------------------------------------------------------------------
# Indian numeric grouping -- the single most important function in this file
# --------------------------------------------------------------------------

def indian_group(number: int) -> str:
    """Group digits the Indian way: last three, then twos.

        1234      -> 1,234
        123456    -> 1,23,456
        12345678  -> 1,23,45,678

    Western grouping would give 123,456 and 12,345,678. A model trained on that
    writes rupee amounts wrongly for every Indian reader, which is precisely the
    failure this corpus exists to prevent.
    """
    sign = "-" if number < 0 else ""
    digits = str(abs(number))
    if len(digits) <= 3:
        return sign + digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return sign + ",".join(parts) + "," + tail


# --------------------------------------------------------------------------
# Reference data -- weighted toward Telugu-speaking India on purpose
# --------------------------------------------------------------------------

# Telugu-region STD codes first; the metros are included because national
# helplines and offices appear in everyday text too.
STD_CODES = [
    ("040", "Hyderabad"), ("040", "Hyderabad"), ("0866", "Vijayawada"),
    ("0891", "Visakhapatnam"), ("0863", "Guntur"), ("0877", "Tirupati"),
    ("0870", "Warangal"), ("0883", "Rajahmundry"), ("08554", "Anantapur"),
    ("011", "Delhi"), ("022", "Mumbai"), ("080", "Bengaluru"), ("044", "Chennai"),
]

# 36 = Telangana, 37 = Andhra Pradesh. Others included so the model does not
# learn that every GSTIN starts 36.
GST_STATE_CODES = ["36", "36", "37", "37", "29", "27", "33", "07"]

UPI_HANDLES = [
    "okhdfcbank", "okaxis", "oksbi", "okicici", "paytm", "ybl", "ibl",
    "upi", "apl", "axl",
]

INDIAN_FIRST = [
    "ramesh", "priya", "venkat", "lakshmi", "srinivas", "anitha", "kiran",
    "swathi", "rajesh", "divya", "naveen", "sravani", "harish", "padma",
    "manoj", "deepika", "sandeep", "keerthi", "arun", "meena", "suresh",
    "bhavani", "pavan", "sunitha", "chandra", "revathi", "mohan", "aruna",
    "vijay", "sirisha", "prakash", "jyothi", "santosh", "vasantha", "karthik",
    "nagaraju", "shirisha", "ravi", "sujatha", "gopal", "anusha", "bhaskar",
    "rithika", "yadagiri", "mounika", "srikanth", "hema", "balaji", "triveni",
]
INDIAN_LAST = [
    "reddy", "rao", "sharma", "naidu", "kumar", "varma", "chowdary", "patel",
    "iyer", "menon", "gupta", "prasad", "murthy", "shetty", "goud", "yadav",
    "acharya", "pillai", "nair", "desai", "joshi", "sastry", "raju", "babu",
]

EMAIL_PROVIDERS = ["gmail.com", "yahoo.in", "outlook.com", "rediffmail.com", "hotmail.com"]
CORP_DOMAINS = [
    "hdfcbank.co.in", "icicibank.com", "sbi.co.in", "flipkart.com", "myntra.com",
    "swiggy.in", "zomato.com", "tcs.com", "infosys.com", "airtel.in", "jio.com",
]
GOV_DOMAINS = ["nic.in", "gov.in", "india.gov.in", "incometax.gov.in", "uidai.gov.in"]

# Hosts grouped by what the site is FOR. A government notice that points at
# flipkart.com is nonsense however well the sentence is written, so the composer
# picks the context from the host's sector rather than at random.
URL_HOSTS_BY_SECTOR = {
    "government": ["services.india.gov.in", "apseva.ap.gov.in",
                   "meeseva.telangana.gov.in", "dhara.telangana.gov.in",
                   "www.indianrail.gov.in", "tsrtc.telangana.gov.in"],
    "retail": ["www.flipkart.com", "www.myntra.com", "www.amazon.in",
               "www.bigbasket.com"],
    "banking": ["sbi.co.in", "onlinesbi.sbi", "www.hdfcbank.com", "paytm.com"],
    "travel": ["www.irctc.co.in", "tsrtconline.in", "www.apsrtconline.in"],
    "food": ["www.swiggy.in", "www.zomato.com"],
    "news": ["eenadu.net", "www.sakshi.com"],
}
URL_HOSTS = [h for hosts in URL_HOSTS_BY_SECTOR.values() for h in hosts]
_HOST_SECTOR = {h: s for s, hosts in URL_HOSTS_BY_SECTOR.items() for h in hosts}

# Paths that make sense for each sector. "seat-availability" belongs on a
# travel site, "return-request" on a retail one.
URL_PATHS_BY_SECTOR = {
    "government": ["services", "apply", "grievance", "certificate", "status",
                   "ration-card", "property-tax", "pan-update", "schemes"],
    "retail": ["orders", "cart", "offers", "return-request", "order-history",
               "track", "refund"],
    "banking": ["account", "payment", "invoice", "bill-payment", "statement",
                "fee-receipt", "transactions"],
    "travel": ["booking", "tickets", "train-search", "bus-booking",
               "seat-availability", "pnr-status", "cancel"],
    "food": ["orders", "track", "offers", "cart", "support"],
    "news": ["search", "latest", "district", "sports", "archive"],
}
# Composed rather than listed: a fixed path list caps how many distinct URLs
# exist, and the shortfall lands on whichever variant needs the most.
URL_SEGMENTS = [
    "account", "orders", "booking", "track", "services", "status", "profile",
    "invoice", "payment", "support", "help", "search", "tickets", "schemes",
    "apply", "grievance", "certificate", "refund", "offers", "cart",
]
URL_SLUGS = [
    "train-search", "bus-booking", "bill-payment", "ration-card", "pan-update",
    "order-history", "return-request", "seat-availability", "fee-receipt",
    "gas-connection", "property-tax", "water-bill", "exam-result",
]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MONTHS_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"]

UNITS = ["kg", "km", "litres", "metres", "grams", "MB", "GB", "hours", "acres"]

# Pin codes: 5xxxxx is the Telugu belt (Telangana/AP), kept dominant.
PIN_PREFIXES = ["500", "500", "501", "502", "520", "530", "533", "560", "600", "110"]


# --------------------------------------------------------------------------
# Per-category synthesis
# --------------------------------------------------------------------------

def _mobile(rng: random.Random) -> str:
    """A plausible Indian mobile: 10 digits starting 6, 7, 8 or 9."""
    return rng.choice("6789") + "".join(rng.choice(string.digits) for _ in range(9))


def phone_numbers(rng: random.Random, variant: str) -> str:
    if variant == "mobile_e164":
        m = _mobile(rng)
        return f"+91 {m[:5]} {m[5:]}"
    if variant == "mobile_e164_tight":
        return f"+91{_mobile(rng)}"
    if variant == "mobile_plain":
        return _mobile(rng)
    if variant == "mobile_zero":
        return f"0{_mobile(rng)}"
    if variant == "landline_std":
        code, _ = rng.choice(STD_CODES)
        # An Indian landline is 10 digits once the trunk 0 is dropped, so the
        # local part shrinks as the STD code grows: 040 -> 8 digits,
        # 0866 -> 7, 08554 -> 6. Getting this wrong produces numbers no Indian
        # reader would recognise as dialable.
        local_len = 10 - (len(code) - 1)
        body = "".join(rng.choice(string.digits) for _ in range(local_len))
        half = (local_len + 1) // 2
        return f"{code}-{body[:half]} {body[half:]}"
    if variant == "tollfree":
        return f"1800-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    if variant == "shortcode":
        return rng.choice(["100", "108", "112", "139", "1091", "1098", "181"])
    raise ValueError(f"unknown phone variant {variant!r}")


def currencies(rng: random.Random, variant: str) -> str:
    if variant == "rupee_symbol":
        return f"₹{indian_group(rng.randint(1000, 9999999))}"
    if variant == "rupee_paise":
        return f"₹{indian_group(rng.randint(100, 99999))}.{rng.randint(0, 99):02d}"
    if variant == "rupee_small":
        return f"₹{rng.randint(5, 999)}"
    if variant == "rs_prefix":
        return f"Rs. {indian_group(rng.randint(500, 500000))}"
    if variant == "inr_code":
        return f"INR {indian_group(rng.randint(10000, 5000000))}"
    if variant == "lakh_word":
        whole = rng.randint(1, 99)
        return f"₹{whole} lakh" if rng.random() < 0.6 else f"₹{whole}.{rng.randint(1, 9)} lakh"
    if variant == "crore_word":
        return f"₹{rng.randint(1, 99)}.{rng.randint(1, 9)} crore"
    if variant == "range":
        low = rng.randint(1, 40) * 100
        return f"₹{indian_group(low)} to ₹{indian_group(low * rng.randint(2, 5))}"
    if variant == "foreign":
        sym, amt = rng.choice([("$", rng.randint(10, 5000)), ("€", rng.randint(10, 3000)),
                               ("£", rng.randint(10, 2000))])
        return f"{sym}{amt:,}"
    raise ValueError(f"unknown currency variant {variant!r}")


def _dmy(rng: random.Random) -> tuple[int, int, int]:
    # 1-28 only, so every (day, month) pair is a real date without needing a
    # calendar. Years span a decade rather than four, which multiplies the
    # distinct dates available to each variant.
    return rng.randint(1, 28), rng.randint(1, 12), rng.randint(2019, 2030)


def dates(rng: random.Random, variant: str) -> str:
    d, m, y = _dmy(rng)
    if variant == "dmy_slash":
        return f"{d:02d}/{m:02d}/{y}"
    if variant == "dmy_dash":
        return f"{d:02d}-{m:02d}-{y}"
    if variant == "dmy_short_year":
        return f"{d:02d}/{m:02d}/{str(y)[2:]}"
    if variant == "d_month_y":
        return f"{d} {MONTHS[m - 1]} {y}"
    if variant == "month_d_y":
        return f"{MONTHS[m - 1]} {d}, {y}"
    if variant == "d_shortmonth_y":
        return f"{d} {MONTHS_SHORT[m - 1]} {y}"
    if variant == "weekday_date":
        return f"{rng.choice(WEEKDAYS)}, {d} {MONTHS[m - 1]} {y}"
    if variant == "iso":
        return f"{y}-{m:02d}-{d:02d}"
    if variant == "financial_year":
        start = rng.randint(2023, 2026)
        return f"FY {start}-{str(start + 1)[2:]}"
    raise ValueError(f"unknown date variant {variant!r}")


def times(rng: random.Random, variant: str) -> str:
    h24 = rng.randint(0, 23)
    # Round minutes dominate real text, but every minute has to be reachable or
    # the category cannot fill its share with distinct values.
    minute = (rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50])
              if rng.random() < 0.55 else rng.randint(0, 59))
    h12 = h24 % 12 or 12
    ampm = "AM" if h24 < 12 else "PM"
    if variant == "h12":
        return f"{h12}:{minute:02d} {ampm}"
    if variant == "h12_lower":
        return f"{h12}.{minute:02d} {ampm.lower()}"
    if variant == "h24":
        return f"{h24:02d}:{minute:02d}"
    if variant == "with_seconds":
        return f"{h24:02d}:{minute:02d}:{rng.randint(0, 59):02d}"
    if variant == "with_ist":
        return f"{h12}:{minute:02d} {ampm} IST"
    if variant == "range":
        end = (h12 % 12) + rng.randint(1, 6)
        return f"{h12}:00 {ampm} to {end}:00 {ampm}"
    if variant == "oclock":
        return f"{h12} o'clock"
    raise ValueError(f"unknown time variant {variant!r}")


def numbers(rng: random.Random, variant: str) -> str:
    if variant == "small_int":
        # Small counts are the common case, but the tail has to exist or this
        # variant tops out at 98 distinct values.
        return str(rng.randint(2, 99) if rng.random() < 0.6 else rng.randint(100, 9999))
    if variant == "grouped":
        return indian_group(rng.randint(10000, 999999999))
    if variant == "decimal":
        return f"{rng.randint(1, 9999)}.{rng.randint(1, 99):02d}"
    if variant == "percent":
        base = rng.choice([5, 12, 18, 28])  # the GST slabs, which dominate
        return f"{base}%" if rng.random() < 0.3 else (
            f"{rng.randint(1, 99)}.{rng.randint(1, 9)}%" if rng.random() < 0.3
            else f"{rng.randint(1, 100)}%")
    if variant == "ordinal":
        n = rng.randint(1, 120)
        suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"
    if variant == "range":
        low = rng.randint(5, 5000)
        return f"{low} to {low + rng.randint(5, 5000)}"
    if variant == "measurement":
        whole = rng.randint(1, 5000)
        frac = rng.choice(["", "", ".5", f".{rng.randint(1, 9)}"])
        return f"{whole}{frac} {rng.choice(UNITS)}"
    if variant == "pincode":
        return rng.choice(PIN_PREFIXES) + f"{rng.randint(0, 999):03d}"
    if variant == "lakh_crore":
        whole = rng.randint(1, 99)
        frac = rng.choice(["", "", f".{rng.randint(1, 9)}"])
        return f"{whole}{frac} {rng.choice(['lakh', 'crore'])}"
    if variant == "version":
        return f"v{rng.randint(1, 20)}.{rng.randint(0, 40)}.{rng.randint(0, 40)}"
    raise ValueError(f"unknown number variant {variant!r}")


def _url_path(rng: random.Random, sector: str, depth: int = 0) -> str:
    """A path that belongs on this kind of site. A government portal does not
    serve /return-request, and a retail site does not serve /ration-card."""
    pool = URL_PATHS_BY_SECTOR.get(sector) or URL_SEGMENTS
    depth = depth or rng.randint(1, 3)
    parts = [rng.choice(pool) for _ in range(depth)]
    if rng.random() < 0.35:
        parts.append(str(rng.randint(100, 99999)))
    return "/" + "/".join(parts)


def urls(rng: random.Random, variant: str) -> str:
    host = rng.choice(URL_HOSTS)
    sector = _HOST_SECTOR.get(host, "")
    if variant == "https_host":
        # Bare hosts are few, so vary the one thing a bare host still can: a
        # leading path-free subdomain that real Indian sites do use.
        sub = rng.choice(["", "", "www.", "m.", "secure.", "my.", "online."])
        base = host[4:] if host.startswith("www.") and sub else host
        return f"https://{sub}{base}"
    if variant == "https_path":
        return f"https://{host}{_url_path(rng, sector)}"
    if variant == "https_query":
        keys = rng.sample(["id", "ref", "page", "lang", "q", "utm_source", "txn"],
                          k=rng.randint(1, 3))
        query = "&".join(
            f"{k}=" + (rng.choice(["te", "en", "hi"]) if k == "lang"
                       else str(rng.randint(100, 9999999)))
            for k in keys)
        return f"https://{host}{_url_path(rng, sector)}?{query}"
    if variant == "https_fragment":
        return f"https://{host}{_url_path(rng, sector)}#{rng.choice(URL_SEGMENTS)}-{rng.randint(1, 99)}"
    if variant == "gov_in":
        return (f"https://{rng.choice(['services', 'status', 'apply', 'portal', 'citizen'])}"
                f".{rng.choice(GOV_DOMAINS)}{_url_path(rng, 'government', depth=1)}")
    if variant == "no_scheme":
        return f"{host}{_url_path(rng, sector, depth=1) if rng.random() < 0.5 else ''}"
    if variant == "http_plain":
        return f"http://{host}{_url_path(rng, sector, depth=1) if rng.random() < 0.6 else ''}"
    if variant == "shortened":
        token = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(7))
        return f"{rng.choice(['bit.ly', 'tinyurl.com', 'rb.gy'])}/{token}"
    raise ValueError(f"unknown url variant {variant!r}")


def emails(rng: random.Random, variant: str) -> str:
    first, last = rng.choice(INDIAN_FIRST), rng.choice(INDIAN_LAST)
    # An optional initial or year suffix multiplies the distinct locals well
    # past the name pool, which is what real inboxes look like anyway.
    tail = rng.choice(["", "", "", str(rng.randint(1, 99)), str(rng.randint(1970, 2005))])
    if variant == "personal_dot":
        return f"{first}.{last}{tail}@{rng.choice(EMAIL_PROVIDERS)}"
    if variant == "personal_numeric":
        return f"{first}{rng.randint(1, 99999)}@{rng.choice(EMAIL_PROVIDERS)}"
    if variant == "personal_underscore":
        return f"{first}_{last}{tail}@{rng.choice(EMAIL_PROVIDERS)}"
    if variant == "corporate":
        team = rng.choice(["support", "care", "info", "sales", "helpdesk",
                           "billing", "accounts", "careers", "orders", "feedback"])
        region = rng.choice(["", "", ".hyd", ".ap", ".ts", ".south"])
        return f"{team}{region}@{rng.choice(CORP_DOMAINS)}"
    if variant == "government":
        office = rng.choice(["helpdesk", "grievance", "contact", "nodal", "ro", "cpio"])
        return f"{office}{rng.choice(['', '', '-' + str(rng.randint(1, 40))])}@{rng.choice(GOV_DOMAINS)}"
    if variant == "plus_tag":
        return (f"{first}.{last}+{rng.choice(['alerts', 'bills', 'news', 'otp', 'receipts'])}"
                f"@{rng.choice(EMAIL_PROVIDERS)}")
    if variant == "subdomain":
        box = rng.choice(["no-reply", "noreply", "alerts", "updates", "donotreply"])
        return f"{box}@{rng.choice(['mail', 'alerts', 'notify', 'email', 'txn'])}.{rng.choice(CORP_DOMAINS)}"
    raise ValueError(f"unknown email variant {variant!r}")


def user_ids(rng: random.Random, variant: str) -> str:
    first, last = rng.choice(INDIAN_FIRST), rng.choice(INDIAN_LAST)
    if variant == "upi_name":
        return f"{first}{rng.choice(['', '.' + last, str(rng.randint(1, 99))])}@{rng.choice(UPI_HANDLES)}"
    if variant == "upi_mobile":
        return f"{_mobile(rng)}@{rng.choice(UPI_HANDLES)}"
    if variant == "handle":
        return f"@{first}_{rng.choice(['telugu', 'hyd', 'official', str(rng.randint(10, 99))])}"
    if variant == "order_id":
        return f"ORD-{rng.randint(2024, 2027)}-{rng.randint(100000, 999999)}"
    if variant == "pnr":
        return str(rng.randint(1000000000, 9999999999))
    if variant == "ticket":
        return f"INC{rng.randint(1000000, 9999999)}"
    if variant == "employee_id":
        return f"EMP-{rng.randint(10000, 99999)}"
    if variant == "gstin":
        # 2-digit state + 10-char PAN-shaped block + entity digit + 'Z' + check
        pan = ("".join(rng.choice(string.ascii_uppercase) for _ in range(5))
               + f"{rng.randint(1000, 9999)}"
               + rng.choice(string.ascii_uppercase))
        return (f"{rng.choice(GST_STATE_CODES)}{pan}{rng.randint(1, 9)}Z"
                f"{rng.choice(string.ascii_uppercase + string.digits)}")
    if variant == "customer_ref":
        return f"CUST/{rng.randint(2024, 2027)}/{rng.randint(1000, 9999)}"
    raise ValueError(f"unknown user_id variant {variant!r}")


# --------------------------------------------------------------------------
# Variant registry
# --------------------------------------------------------------------------
# weight: how much of that category's share this variant takes. Everyday shapes
# outweigh rare ones, because a corpus that over-represents toll-free numbers
# teaches a skewed prior -- but every variant keeps a non-zero share so none is
# simply absent.
#
# policy: "exact" means the whole string must survive translation unchanged.
# "digits" means the digits must survive but surrounding words may legitimately
# be translated -- "15 August 2026" should become "15 ఆగస్టు 2026", and
# demanding byte-identity there would teach the model to leave English in the
# Telugu. See entities/validate.py.

_REGISTRY: dict[str, list[tuple[str, int, str]]] = {
    "phone_numbers": [
        ("mobile_e164", 26, "digits"), ("mobile_plain", 22, "digits"),
        ("mobile_e164_tight", 12, "digits"), ("mobile_zero", 8, "digits"),
        ("landline_std", 16, "digits"), ("tollfree", 10, "digits"),
        ("shortcode", 6, "digits"),
    ],
    "currencies": [
        ("rupee_symbol", 24, "digits"), ("rupee_small", 16, "digits"),
        ("rupee_paise", 12, "digits"), ("rs_prefix", 12, "digits"),
        ("lakh_word", 12, "digits"), ("crore_word", 8, "digits"),
        ("inr_code", 6, "digits"), ("range", 6, "digits"), ("foreign", 4, "digits"),
    ],
    "dates": [
        ("dmy_slash", 22, "digits"), ("d_month_y", 20, "digits"),
        ("d_shortmonth_y", 12, "digits"), ("dmy_dash", 10, "digits"),
        ("weekday_date", 10, "digits"), ("month_d_y", 8, "digits"),
        ("iso", 8, "digits"), ("dmy_short_year", 5, "digits"),
        ("financial_year", 5, "digits"),
    ],
    "times": [
        ("h12", 32, "digits"), ("h24", 20, "digits"), ("with_ist", 14, "digits"),
        ("range", 12, "digits"), ("h12_lower", 10, "digits"),
        ("with_seconds", 6, "digits"), ("oclock", 6, "digits"),
    ],
    "numbers": [
        ("small_int", 18, "digits"), ("grouped", 16, "digits"),
        ("percent", 14, "digits"), ("measurement", 12, "digits"),
        ("decimal", 10, "digits"), ("lakh_crore", 8, "digits"),
        ("ordinal", 8, "digits"), ("pincode", 6, "digits"),
        ("range", 5, "digits"), ("version", 3, "exact"),
    ],
    "urls": [
        ("https_path", 24, "exact"), ("https_host", 20, "exact"),
        ("https_query", 14, "exact"), ("gov_in", 12, "exact"),
        ("no_scheme", 12, "exact"), ("shortened", 8, "exact"),
        ("https_fragment", 6, "exact"), ("http_plain", 4, "exact"),
    ],
    "emails": [
        ("personal_dot", 26, "exact"), ("corporate", 22, "exact"),
        ("personal_numeric", 16, "exact"), ("government", 12, "exact"),
        ("subdomain", 10, "exact"), ("personal_underscore", 8, "exact"),
        ("plus_tag", 6, "exact"),
    ],
    "user_ids": [
        ("upi_name", 20, "exact"), ("order_id", 16, "exact"),
        ("upi_mobile", 14, "exact"), ("handle", 12, "exact"),
        ("pnr", 10, "exact"), ("gstin", 10, "exact"),
        ("ticket", 8, "exact"), ("employee_id", 6, "exact"),
        ("customer_ref", 4, "exact"),
    ],
}

_BUILDERS = {
    "phone_numbers": phone_numbers, "currencies": currencies, "dates": dates,
    "times": times, "numbers": numbers, "urls": urls, "emails": emails,
    "user_ids": user_ids,
}


def variants(category: str) -> list[tuple[str, int, str]]:
    return _REGISTRY[category]


# What a variant is ABOUT, where the variant alone decides it. Used by the
# composer to pick a context the entity can plausibly appear in.
_VARIANT_SECTOR = {
    ("numbers", "pincode"): "postal",
    ("numbers", "measurement"): "measurement",
    ("numbers", "percent"): "finance",
    ("numbers", "lakh_crore"): "largescale",
    ("numbers", "grouped"): "largescale",
    ("numbers", "version"): "software",
    ("numbers", "ordinal"): "ranking",
    ("user_ids", "upi_name"): "payment",
    ("user_ids", "upi_mobile"): "payment",
    ("user_ids", "order_id"): "retail",
    ("user_ids", "pnr"): "travel",
    ("user_ids", "ticket"): "support",
    ("user_ids", "employee_id"): "workplace",
    ("user_ids", "gstin"): "tax",
    ("user_ids", "handle"): "social",
    ("user_ids", "customer_ref"): "support",
    ("emails", "corporate"): "workplace",
    ("emails", "government"): "government",
    ("phone_numbers", "shortcode"): "emergency",
    ("phone_numbers", "tollfree"): "support",
    ("currencies", "foreign"): "foreign",
    ("currencies", "crore_word"): "largescale",
    ("dates", "financial_year"): "finance",
    ("urls", "gov_in"): "government",
}


def make(category: str, variant: str, rng: random.Random) -> Entity:
    policy = next(p for v, _, p in _REGISTRY[category] if v == variant)
    text = _BUILDERS[category](rng, variant)
    sector = _VARIANT_SECTOR.get((category, variant), "")
    if category == "urls":
        # A URL's sector comes from its host, not its variant: the same
        # "https_path" shape is a government portal or a shopping site
        # depending on where it points.
        for host, host_sector in _HOST_SECTOR.items():
            if host in text:
                sector = host_sector
                break
    return Entity(category=category, variant=variant, text=text,
                  policy=policy, sector=sector)


def allocate(category: str, total: int) -> list[tuple[str, int]]:
    """Split `total` entities across a category's variants by weight.

    Largest-remainder, so the parts sum to exactly `total` and every variant
    gets at least one even when its weight rounds to zero.
    """
    spec = _REGISTRY[category]
    weight_sum = sum(w for _, w, _ in spec)
    raw = [(v, total * w / weight_sum) for v, w, _ in spec]
    counts = {v: max(1, int(x)) for v, x in raw}
    # Hand out or claw back whatever rounding left over, biggest fraction first.
    drift = total - sum(counts.values())
    order = sorted(raw, key=lambda t: t[1] - int(t[1]), reverse=True)
    i = 0
    while drift != 0 and order:
        v = order[i % len(order)][0]
        if drift > 0:
            counts[v] += 1
            drift -= 1
        elif counts[v] > 1:
            counts[v] -= 1
            drift += 1
        i += 1
    return [(v, counts[v]) for v, _, _ in spec]


def synthesise(category: str, total: int, seed: int) -> list[Entity]:
    """`total` entities for one category, spread across its variants.

    Deduplicated by text: two identical phone numbers would let the same string
    appear in two "different" sentences, which inflates the corpus without
    teaching anything. Collisions are retried, then the shortfall is topped up
    from the widest variants.
    """
    rng = random.Random(f"{seed}:{category}")
    out: list[Entity] = []
    seen: set[str] = set()
    for variant, count in allocate(category, total):
        made = 0
        attempts = 0
        while made < count and attempts < count * 40:
            attempts += 1
            entity = make(category, variant, rng)
            if entity.text in seen:
                continue
            seen.add(entity.text)
            out.append(entity)
            made += 1
    # Some variants are finite by nature -- there are only seven emergency
    # short codes and a handful of financial years. Rather than emit duplicates
    # or fall short, redistribute the shortfall across the variants that still
    # have room, cycling by weight so the mix stays close to the intended one.
    shortfall = total - len(out)
    if shortfall > 0:
        pool = [v for v, _, _ in sorted(_REGISTRY[category], key=lambda t: -t[1])]
        budget = shortfall * 60 + 5000
        i = 0
        while len(out) < total and budget > 0:
            budget -= 1
            entity = make(category, pool[i % len(pool)], rng)
            i += 1
            if entity.text in seen:
                continue
            seen.add(entity.text)
            out.append(entity)
    return out
