"""Turn synthesised entities into the work items the generator writes around.

Two shapes of item, and the second is the point of the exercise:

  SINGLE  one entity, one sentence. Stratified by format variant (from synth)
          and by context, so "a phone number" is not always a phone number in
          a customer-support chat.

  MULTI   three to six entities from DIFFERENT categories in one sentence,
          arranged by a realistic scenario. Preserving one entity through
          translation is easy; preserving six without dropping, swapping or
          reordering them is the failure mode that actually bites, and no
          quantity of single-entity sentences teaches it.

Accounting: every category is the PRIMARY entity of an equal share of the
corpus. A fixed fraction of each category's share is multi, so the multi
proportion holds overall and each category appears as a lead entity and as a
supporting one. Secondary entities come from their own synthesis pool, so
promoting a sentence to multi never steals from another category's quota.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from entities.synth import CATEGORIES, Entity, synthesise


@dataclass(frozen=True)
class WorkItem:
    item_id: str
    category: str          # the primary entity's category
    variant: str           # the primary entity's format variant
    scenario: str          # the setting the sentence should read as
    entities: tuple[Entity, ...]   # primary first, then supporting
    is_multi: bool

    @property
    def primary(self) -> Entity:
        return self.entities[0]


# --------------------------------------------------------------------------
# Contexts for single-entity sentences
# --------------------------------------------------------------------------
# The second stratification axis. Without it the model settles into one or two
# framings per category and the corpus teaches the entity only in that setting.
# Written as everyday Indian situations, because that is where a Telugu reader
# meets these strings.

CONTEXTS: dict[str, list[str]] = {
    "phone_numbers": [
        "a customer support chat", "a missed-call message to a friend",
        "a bank fraud helpline notice", "a school circular to parents",
        "a shop's signboard description", "an emergency services announcement",
        "a job application form instruction", "a delivery agent's SMS",
        "a hospital appointment reminder", "a classified advertisement",
        "a government helpline notice", "a hotel booking confirmation",
    ],
    "currencies": [
        "a bank transaction SMS", "an online shopping cart", "a salary discussion",
        "an electricity bill notice", "a property listing", "a restaurant bill",
        "a loan EMI reminder", "a government subsidy announcement",
        "a school fee circular", "a market price report", "an insurance premium notice",
        "a refund confirmation",
    ],
    "dates": [
        "an exam timetable", "a wedding invitation", "a train ticket confirmation",
        "a bill due-date reminder", "a festival holiday notice",
        "a job interview call letter", "a medical report", "a rental agreement",
        "a news report", "a passport appointment", "a warranty card",
        "a school admission notice",
    ],
    "times": [
        "a train departure announcement", "a clinic's visiting hours",
        "a meeting invitation", "a temple darshan timing notice",
        "a delivery slot confirmation", "a TV programme schedule",
        "an office attendance rule", "a bank branch timing board",
        "a flight boarding announcement", "a tuition class schedule",
        "a power-cut notice", "a sports match schedule",
    ],
    "numbers": [
        "a product specification", "a census or survey report",
        "a GST invoice line", "a cricket score summary", "a postal address",
        "an exam result notice", "a recipe or measurement instruction",
        "a fitness tracking note", "a traffic or road report",
        "an app version release note", "a crop yield report", "a bus route notice",
    ],
    "urls": [
        "a government service portal notice", "an online booking confirmation",
        "a customer care instruction", "a news article reference",
        "a job posting", "an app download instruction", "a bill payment reminder",
        "a college admission notice", "an e-commerce return instruction",
        "a social media post", "a training course announcement",
        "a document download instruction",
    ],
    "emails": [
        "a job application instruction", "a customer complaint acknowledgement",
        "a college admission query", "a bank statement request",
        "a subscription confirmation", "an office circular",
        "a grievance redressal notice", "a newsletter signup",
        "an invoice delivery note", "a password reset message",
        "a vendor registration form", "a conference registration",
    ],
    "user_ids": [
        "a UPI payment confirmation", "an e-commerce order status",
        "a train PNR enquiry", "an IT support ticket update",
        "an employee attendance record", "a GST invoice header",
        "a social media mention", "a bank customer reference",
        "a warranty claim", "a courier tracking message",
        "an insurance policy note", "a helpdesk escalation",
    ],
}


# --------------------------------------------------------------------------
# Scenarios for multi-entity sentences
# --------------------------------------------------------------------------
# Each scenario names the categories that plausibly co-occur in it. A sentence
# is only built from categories the scenario actually admits -- a random mix of
# six entities produces text nobody would ever write, and the model would learn
# to translate noise.

# Contexts chosen by what the entity IS, not by rotation. An entity whose
# sector is known can only appear in settings that sector belongs to.
#
# This exists because the first 42,000 run assigned contexts round-robin and the
# judge rejected 2,675 of the results -- correctly. A pincode landed in "a
# recipe or measurement instruction" and produced "Mix exactly 533938 grams of
# organic jaggery powder"; "2 crore" landed in the same context and produced
# "Add 2 crore grains of fine salt". No prompt wording fixes a pairing that
# cannot be written sensibly.
SECTOR_CONTEXTS: dict[str, list[str]] = {
    "government": [
        "a government service portal notice", "a meeseva application update",
        "a ration card status message", "a property tax reminder",
        "a public grievance acknowledgement", "a certificate download instruction",
        "a government scheme announcement", "an RTI response",
    ],
    "retail": [
        "an e-commerce order confirmation", "a delivery tracking update",
        "a return or refund instruction", "a sale offer notification",
        "a cart abandonment reminder", "an order cancellation message",
        "a product exchange update", "a shopping app notification",
    ],
    "banking": [
        "a bank transaction alert", "a net banking instruction",
        "an account statement notice", "a bill payment reminder",
        "a loan EMI notification", "a KYC update request",
        "a debit card alert", "a cheque clearance message",
    ],
    "travel": [
        "a train booking confirmation", "a bus ticket message",
        "a PNR status enquiry", "a seat availability notice",
        "a journey cancellation update", "a boarding point instruction",
        "a travel refund message", "a platform change announcement",
    ],
    "food": [
        "a food delivery update", "a restaurant order confirmation",
        "a delivery partner message", "a food offer notification",
        "an order delay apology", "a dining reservation confirmation",
    ],
    "news": [
        "a news article reference", "a district news bulletin",
        "a newspaper e-paper link", "a sports result report",
        "a breaking news alert",
    ],
    "postal": [
        "a postal address", "a courier delivery form", "a speed post receipt",
        "a parcel tracking message", "an address verification request",
        "a post office enquiry",
    ],
    "measurement": [
        "a product specification", "a recipe or measurement instruction",
        "a construction site report", "a crop yield report",
        "a fitness tracking note", "a fuel consumption note",
        "a land record entry", "a warehouse stock note",
    ],
    "finance": [
        "a GST invoice line", "an income tax notice", "an interest rate notice",
        "a salary deduction note", "a discount announcement",
        "a mutual fund statement", "a budget report line",
    ],
    "largescale": [
        "a government budget announcement", "a population or census report",
        "a company turnover report", "an infrastructure project report",
        "a crowd attendance report", "a fund allocation notice",
        "a property valuation note",
    ],
    "software": [
        "an app version release note", "a software update prompt",
        "a bug report entry", "an installation instruction",
    ],
    "ranking": [
        "an exam rank announcement", "a sports league standing",
        "a queue position update", "an anniversary or edition mention",
        "a floor or building direction",
    ],
    "payment": [
        "a UPI payment confirmation", "a money transfer request",
        "a split-bill message among friends", "a merchant payment receipt",
        "a refund to UPI notification", "an autopay mandate notice",
    ],
    "support": [
        "a customer support chat", "an IT helpdesk ticket update",
        "a complaint escalation notice", "a warranty claim update",
        "a service request acknowledgement", "a toll-free helpline notice",
    ],
    "workplace": [
        "an office circular", "an employee attendance record",
        "a payroll notification", "a leave approval message",
        "an internal IT announcement", "a vendor registration form",
    ],
    "tax": [
        "a GST invoice header", "a tax filing reminder",
        "a vendor compliance notice", "an input credit statement",
    ],
    "social": [
        "a social media mention", "a community group post",
        "a creator collaboration message", "a public shout-out",
    ],
    "emergency": [
        "an emergency services announcement", "a police helpline notice",
        "a disaster helpline broadcast", "an ambulance contact instruction",
        "a women's safety helpline notice",
    ],
    "foreign": [
        "an international purchase note", "a foreign exchange rate report",
        "an overseas remittance message", "an international subscription bill",
    ],
}


@dataclass(frozen=True)
class Scenario:
    name: str
    setting: str
    categories: tuple[str, ...]
    # Sectors this scenario can carry. An entity with no sector is always
    # acceptable; one with a sector must match, so a school circular never gets
    # handed a PNR and a bank alert never gets an order ID.
    ok_sectors: tuple[str, ...] = ()


SCENARIOS: list[Scenario] = [
    Scenario("order_confirmation", "an e-commerce order confirmation message",
             ("user_ids", "currencies", "dates", "times", "urls", "numbers"),
             ("retail", "payment", "support", "finance", "foreign")),
    Scenario("bank_alert", "a bank transaction alert SMS",
             ("currencies", "dates", "times", "user_ids", "phone_numbers", "numbers"),
             ("banking", "payment", "finance", "support", "largescale", "foreign")),
    Scenario("appointment_reminder", "a hospital or clinic appointment reminder",
             ("dates", "times", "phone_numbers", "user_ids", "numbers", "urls"),
             ("support", "government", "ranking")),
    Scenario("delivery_update", "a courier delivery update",
             ("user_ids", "dates", "times", "phone_numbers", "urls"),
             ("retail", "postal", "support", "food")),
    Scenario("gst_invoice", "a GST invoice summary",
             ("user_ids", "currencies", "numbers", "dates", "emails"),
             ("tax", "finance", "workplace", "largescale")),
    Scenario("travel_booking", "a train or bus booking confirmation",
             ("user_ids", "dates", "times", "currencies", "numbers", "urls"),
             ("travel", "payment", "ranking", "finance", "foreign")),
    Scenario("utility_bill", "an electricity, water or gas bill reminder",
             ("currencies", "dates", "numbers", "urls", "phone_numbers"),
             ("banking", "payment", "government", "support", "measurement", "finance")),
    Scenario("account_registration", "an online account registration confirmation",
             ("emails", "phone_numbers", "user_ids", "dates", "urls"),
             ("retail", "banking", "support", "social", "workplace", "software")),
    Scenario("government_notice", "a government department public notice",
             ("dates", "times", "urls", "phone_numbers", "numbers", "emails"),
             ("government", "support", "emergency", "largescale", "postal")),
    Scenario("school_circular", "a school circular to parents",
             ("dates", "times", "currencies", "phone_numbers", "numbers"),
             ("support", "finance", "ranking", "measurement")),
    Scenario("job_posting", "a job vacancy advertisement",
             ("currencies", "dates", "emails", "urls", "phone_numbers", "numbers"),
             ("workplace", "support", "finance", "government", "ranking")),
    Scenario("insurance_renewal", "an insurance policy renewal notice",
             ("user_ids", "currencies", "dates", "phone_numbers", "urls"),
             ("banking", "payment", "support", "finance", "government")),
    Scenario("news_bulletin", "a district news bulletin",
             ("dates", "times", "numbers", "urls", "currencies", "phone_numbers"),
             ("news", "government", "largescale", "emergency", "finance",
              "measurement", "ranking")),
    Scenario("app_update", "a mobile app update notification",
             ("numbers", "urls", "dates", "times", "user_ids", "emails"),
             ("software", "support", "retail", "banking", "social")),
    Scenario("parcel_dispatch", "a speed post or parcel dispatch receipt",
             ("user_ids", "numbers", "dates", "times", "currencies", "phone_numbers"),
             ("postal", "retail", "support", "payment", "measurement", "finance")),
]


def sector_coverage_gaps() -> list[tuple[str, str]]:
    """(category, sector) pairs that can lead a multi item but have no scenario.

    Per PAIR, not per sector: a scenario carrying "software" is no help to a
    `numbers` item if that scenario does not admit `numbers`. That exact gap let
    a version string lead an appointment reminder.

    Checked at import because the consequence is silent -- the composer falls
    back to any scenario when none fits, which is how a foreign-currency amount
    came to lead a bank alert and a version string an appointment reminder.
    """
    from entities.synth import _VARIANT_SECTOR, URL_HOSTS_BY_SECTOR
    pairs = {(c, sec) for (c, _v), sec in _VARIANT_SECTOR.items() if sec}
    pairs |= {("urls", sec) for sec in URL_HOSTS_BY_SECTOR}
    gaps = []
    for category, sector in sorted(pairs):
        if not any(category in s.categories and sector in s.ok_sectors
                   for s in SCENARIOS):
            gaps.append((category, sector))
    return gaps


_GAPS = sector_coverage_gaps()
if _GAPS:
    raise RuntimeError(
        f"no scenario can carry these (category, sector) pairs: {_GAPS}. "
        f"Add the category to a Scenario that lists the sector, or the "
        f"multi-entity composer will silently pair them with a scenario they "
        f"do not belong in."
    )


# --------------------------------------------------------------------------
# Building the work list
# --------------------------------------------------------------------------

def _plan(per_category: int, multi_fraction: float) -> tuple[int, int]:
    multi = round(per_category * multi_fraction)
    return per_category - multi, multi


def build(
    per_category: int = 5250,
    multi_fraction: float = 0.12,
    min_entities: int = 3,
    max_entities: int = 6,
    seed: int = 20260918,
) -> list[WorkItem]:
    """The full work list: `per_category` items for each of the eight categories.

    `multi_fraction` of each category's share carries several entity types.
    Defaults give 42,000 items of which 12% are multi -- inside the 10-15% band,
    and a round number that divides evenly enough to keep every category's mix
    identical.
    """
    if not 0.0 <= multi_fraction <= 1.0:
        raise ValueError(f"multi_fraction must be 0..1, got {multi_fraction}")
    if min_entities < 2 or max_entities < min_entities:
        raise ValueError("need 2 <= min_entities <= max_entities")

    rng = random.Random(seed)
    singles_n, multi_n = _plan(per_category, multi_fraction)

    # Primary pool: one entity per item, so each category's quota is exact.
    #
    # SHUFFLED, and that is not cosmetic. synthesise() emits entities grouped by
    # variant, and multi items are taken from the tail of the pool -- so without
    # this every multi sentence would lead with whichever variant happens to be
    # last in the registry. The first build produced 5,040 multi items whose
    # phone number was a toll-free number every single time.
    primary = {}
    for c in CATEGORIES:
        pool = synthesise(c, per_category, seed=seed)
        random.Random(f"{seed}:shuffle:{c}").shuffle(pool)
        primary[c] = pool

    # Supporting pool: sized from the worst case (every multi item taking the
    # maximum) so a draw never runs dry. Shuffled for the same reason -- a
    # cursor walking a variant-ordered list hands out one variant until it is
    # exhausted, so the corpus would pair every lead entity with the same
    # supporting shapes.
    support_needed = max(1, multi_n * (max_entities - 1))
    support = {}
    for c in CATEGORIES:
        pool = synthesise(c, support_needed, seed=seed + 1)
        random.Random(f"{seed}:shuffle:support:{c}").shuffle(pool)
        support[c] = pool
    support_cursor = {c: 0 for c in CATEGORIES}

    def take_support(category: str, used: set[str],
                     ok_sectors: tuple[str, ...] = ()) -> Entity | None:
        """Next unused supporting entity that suits this scenario.

        Skips any text already in the item -- the primary and supporting pools
        are generated independently and can collide on short values, and two
        identical entities in one sentence make preservation ambiguous to check.

        Also skips entities whose sector the scenario cannot carry, so a school
        circular is never handed a PNR and a bank alert never an order ID. An
        entity with no sector fits anywhere.
        """
        pool = support[category]
        start = support_cursor[category]
        i = start
        while i < len(pool):
            entity = pool[i]
            fits = (not entity.sector or not ok_sectors
                    or entity.sector in ok_sectors)
            if entity.text not in used and fits:
                # Swap the chosen entity to the cursor so the pool stays a
                # simple queue and nothing is skipped permanently.
                pool[start], pool[i] = pool[i], pool[start]
                support_cursor[category] += 1
                return pool[start]
            i += 1
        return None

    items: list[WorkItem] = []
    for category in CATEGORIES:
        pool = primary[category]
        contexts = CONTEXTS[category]
        # Scenarios this category can actually lead. Every category appears in
        # several, so none is stuck with a single framing.
        usable = [s for s in SCENARIOS if category in s.categories]

        for i, entity in enumerate(pool):
            is_multi = i >= singles_n
            item_id = f"{category}_{i + 1:05d}"

            if not is_multi:
                # An entity that knows what it is about gets a context it can
                # appear in; the rest fall back to the category's own list.
                pool = SECTOR_CONTEXTS.get(entity.sector) or contexts
                items.append(WorkItem(
                    item_id=item_id, category=category, variant=entity.variant,
                    scenario=pool[i % len(pool)],
                    entities=(entity,), is_multi=False,
                ))
                continue

            # A multi item's scenario must also suit the LEAD entity's sector,
            # or the same mismatch reappears with five entities instead of one.
            fitting = [s for s in usable
                       if not entity.sector or not s.ok_sectors
                       or entity.sector in s.ok_sectors]
            scenario = (fitting or usable)[i % len(fitting or usable)]
            others = [c for c in scenario.categories if c != category]
            rng.shuffle(others)
            want = rng.randint(min_entities, min(max_entities, len(others) + 1)) - 1
            used = {entity.text}
            extra: list[Entity] = []
            for c in others[:want]:
                e = take_support(c, used, scenario.ok_sectors)
                if e is not None:
                    extra.append(e)
                    used.add(e.text)
            # A scenario too narrow to reach min_entities would silently emit a
            # two-entity "multi" item; widen beyond the scenario rather than
            # letting the count quietly fall short of what was asked for.
            if len(extra) + 1 < min_entities:
                for c in [c for c in CATEGORIES if c != category and c not in others[:want]]:
                    e = take_support(c, used, scenario.ok_sectors)
                    if e is not None:
                        extra.append(e)
                        used.add(e.text)
                    if len(extra) + 1 >= min_entities:
                        break
            items.append(WorkItem(
                item_id=item_id, category=category, variant=entity.variant,
                scenario=scenario.setting,
                entities=(entity, *extra), is_multi=True,
            ))

    return items


def summarise(items: list[WorkItem]) -> dict:
    """Counts worth checking before spending anything on generation."""
    import collections
    multi = [i for i in items if i.is_multi]
    return {
        "items": len(items),
        "single": len(items) - len(multi),
        "multi": len(multi),
        "multi_pct": round(len(multi) / len(items) * 100, 1) if items else 0.0,
        "by_category": dict(collections.Counter(i.category for i in items)),
        "entities_per_multi": dict(sorted(
            collections.Counter(len(i.entities) for i in multi).items())),
        "total_entity_slots": sum(len(i.entities) for i in items),
        "distinct_entity_texts": len({e.text for i in items for e in i.entities}),
    }
