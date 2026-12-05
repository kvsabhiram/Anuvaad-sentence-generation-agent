"""Offline regression tests for the multi-language pipeline.

    python3 tests/test_multilang.py

No network, no API calls, no cost. Runs the REAL orchestrator against a fake
Vertex client and asserts the things that have actually broken before.

THIS LIVES IN THE REPO ON PURPOSE. It was written twice in a scratchpad
directory and deleted twice when that was cleared, both times leaving a
refactor of a 12-language, multi-lakh pipeline with no regression cover at all.

Every check below corresponds to a bug that was real:

  M1  a language profile scoring another language's script as 0.00
  M2  a prompt reaching the model still saying "{{LANGUAGE}}", or telling Urdu
      it is written left to right
  M3  two languages overwriting each other's state file
  M4  te-IN's finished 200,165-row corpus being relocated by the {lang} paths
  M5  the script gate passing output in the wrong script
  M6  entity preservation breaking on a non-Telugu script
  M7  a model emitting unquoted JSON keys, which stranded 144 chunks on Hindi
  M8  the JSON repair corrupting a value that legitimately contains a colon
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import types as pytypes
from collections import Counter

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCR = os.path.join("/tmp", "anuvaad_multilang_test")
sys.path.insert(0, PROJ)
os.chdir(PROJ)

import logging
logging.disable(logging.CRITICAL)

import yaml

# The pipeline refuses to start without a project (see M15); the fake Vertex client
# below never contacts one, so any value will do.
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")

import agents.vertex_client as vertex_client
import pipeline.language as L
import pipeline.orchestrator as orch
import pipeline.validation as V
from agents.translator_gemini import _parse_translations, loads_tolerant

FAILS = []


def check(name, cond, detail=""):
    print(f"    {'PASS' if cond else 'FAIL'}  {name}"
          f"{('  -> ' + str(detail)) if detail != '' else ''}")
    if not cond:
        FAILS.append(name)


SCRIPT_SAMPLE = {
    "te-IN": "నేను దుకాణానికి వెళ్ళాను మరియు పుస్తకం కొన్నాను ఇవాళ",
    "hi-IN": "मैं दुकान गया और आज एक किताब खरीदी बहुत अच्छी",
    "ur-IN": "میں دکان گیا اور آج ایک کتاب خریدی بہت اچھی",
    "ta-IN": "நான் கடைக்குச் சென்று இன்று ஒரு புத்தகம் வாங்கினேன்",
}


class Resp:
    def __init__(self, payload=None, finish="STOP", raw=None):
        self.text = raw if raw is not None else (
            json.dumps(payload, ensure_ascii=False) if payload is not None else None)
        self.candidates = [pytypes.SimpleNamespace(finish_reason=finish)]


class Log:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []

    def add(self, **kw):
        with self.lock:
            self.calls.append(kw)


def records_in(contents):
    return json.loads(contents.split("records = ", 1)[1])


DIMS = V.DIMENSION_KEYS


def make_client(log, code, entities_by_id):
    sample = SCRIPT_SAMPLE[code]

    class FakeModels:
        def generate_content(self, *, model, contents, config=None):
            recs = records_in(contents)
            kind = "judge" if "translation" in recs[0] else "translate"
            log.add(kind=kind, model=model, system=config.system_instruction,
                    sids=[r["sentence_id"] for r in recs])
            if kind == "translate":
                out = []
                for r in recs:
                    text = sample
                    for e in entities_by_id.get(str(r["sentence_id"]), []):
                        text += " " + e["text"]
                    out.append({"sentence_id": r["sentence_id"], "translation": text})
                return Resp({"translations": out})
            return Resp({"evaluations": [
                {"sentence_id": r["sentence_id"], "romanized": "roman",
                 **{d: 1.0 for d in DIMS}, "overall_score": 1.0, "decision": "PASS"}
                for r in recs]})

    class FakeClient:
        def __init__(self, **kw):
            self.models = FakeModels()

    return FakeClient


def run_language(code, rows, tag):
    workdir = os.path.join(SCR, tag)
    os.makedirs(workdir, exist_ok=True)
    input_path = os.path.join(workdir, "input.jsonl")
    with open(input_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cfg = yaml.safe_load(open("config/config_gemini.yaml"))
    cfg["paths"] = {**cfg["paths"],
                    "input_file": input_path,
                    "prompts_dir": os.path.join(PROJ, "prompts"),
                    "data_raw": f"{workdir}/{{lang}}/raw",
                    "data_processed": f"{workdir}/{{lang}}/processed",
                    "data_rejected": f"{workdir}/{{lang}}/rejected",
                    "data_final": f"{workdir}/{{lang}}/final",
                    "logs_dir": f"{workdir}/logs",
                    "state_file": f"{workdir}/{{lang}}/state.json"}
    cfg["execution"] = {**cfg["execution"], "retry_pass_pause_seconds": 0}
    cfg["retry"] = {**cfg["retry"], "base_backoff_seconds": 0.001,
                    "max_backoff_seconds": 0.001}
    cfg["rules"] = {**cfg["rules"], "min_length_ratio": 0.0, "max_length_ratio": 100.0,
                    "max_latin_run_chars": 400, "require_digit_preservation": False}
    cfg_path = os.path.join(workdir, "config.yaml")
    yaml.safe_dump(cfg, open(cfg_path, "w"), allow_unicode=True)

    entities_by_id = {str(r["sentence_id"]): r.get("entities", []) for r in rows}
    log = Log()
    vertex_client.genai = pytypes.SimpleNamespace(Client=make_client(log, code, entities_by_id))
    vertex_client._clients.clear()
    import agents.translator_gemini as tg, agents.judge_translation_gemini as jg
    tg.load_system_prompt.cache_clear()
    jg.load_system_prompt.cache_clear()

    sim = orch.similarity
    saved = (sim.semantic_similarity_scores, sim.embed_translations,
             sim.near_duplicate_indices)
    sim.semantic_similarity_scores = lambda pairs, **k: [0.9] * len(pairs)
    sim.embed_translations = lambda texts, **k: [[1.0, 0.0]] * len(texts)
    sim.near_duplicate_indices = lambda *a, **k: []

    err = None
    try:
        orch.run(config_path=cfg_path, language=code)
    except Exception as exc:  # noqa: BLE001
        err = exc
    finally:
        (sim.semantic_similarity_scores, sim.embed_translations,
         sim.near_duplicate_indices) = saved

    state_path = os.path.join(workdir, code, "state.json")
    state = json.load(open(state_path))["sentences"] if os.path.exists(state_path) else {}
    return state, log, err, workdir


ROWS = [
    {"sentence_id": "1_1", "row_id": 1, "domain": "Shopping", "category": "Term",
     "word": "shop", "sentence": "I went to the shop and bought a book today."},
    {"sentence_id": "1_2", "row_id": 2, "domain": "Shopping", "category": "Term",
     "word": "book", "sentence": "The book cost me a fair amount of money today."},
    {"sentence_id": "urls_00001", "row_id": "urls_00001", "domain": "entities",
     "category": "urls", "sentence": "Check the status at https://sbi.co.in/track today.",
     "entities": [{"category": "urls", "variant": "https_path",
                   "text": "https://sbi.co.in/track", "policy": "exact"}]},
]

if os.path.exists(SCR):
    shutil.rmtree(SCR)

# ---------------------------------------------------------------- M1 --------
print("\n[M1. language registry]")
codes = L.enabled_codes()
# Named, not counted. A bare count passes just as happily when the wrong
# language is enabled, and what deserves protecting is that a language whose
# quality gate has been MEASURED AS DEAD cannot be switched on by an edit
# nobody reviews -- its translator works, so the run looks entirely normal
# while producing rows nothing has checked.
SHIPPED = {"te-IN", "hi-IN", "bn-IN", "ta-IN", "mr-IN", "gu-IN", "kn-IN",
           "ml-IN", "ur-IN", "pa-IN", "od-IN", "as-IN", "ne-IN", "sd-IN"}
# Floor MEASURED WORKING, so it keeps the 0.80 default and means something.
GATE_PROVEN = {"mai-IN", "kok-IN", "ks-IN"}
# Floor MEASURED DEAD, so it is explicitly neutralised rather than left at a
# default that would reject correct translations while looking like a
# translation fault. Both are Tibeto-Burman with no high-resource relative for
# multilingual-e5-base to borrow from, which is the shared root cause.
FLOOR_DEAD = {"mni-IN", "brx-IN"}
# Languages whose rows carry NO semantic check at all, because they run under a
# config with judge.enabled: false and _accept_unjudged applies no floor.
#
# This is deliberately NOT the same set as FLOOR_DEAD, and the difference is the
# thing most likely to be forgotten later: ks-IN's floor was measured WORKING
# and is still not applied, because judging is what used to carry the gate and
# judging is off. A language can have a healthy floor and no gate.
UNJUDGED = {"config/config_mni.yaml": {"mni-IN"}}
# config_sarvam.yaml (ks-IN, brx-IN) was in this table while judging was off. It
# is ON now -- "the standing design for these 2 languages", per that file's own
# comment -- so the claim to protect flipped: those languages' gate is the judge,
# and silently turning it back off would ship rows nothing independent checked.
JUDGED = {"config/config_sarvam.yaml": {"ks-IN", "brx-IN"}}
check("all 14 shipped languages still enabled",
      SHIPPED <= set(codes), sorted(SHIPPED - set(codes)))
check("the 3 gate-proven languages are enabled",
      GATE_PROVEN <= set(codes), sorted(GATE_PROVEN - set(codes)))
check("the 2 dead-floor languages are enabled on a deliberate decision",
      FLOOR_DEAD <= set(codes), sorted(FLOOR_DEAD - set(codes)))
check("no language is enabled that is not accounted for above",
      not (set(codes) - SHIPPED - GATE_PROVEN - FLOOR_DEAD),
      sorted(set(codes) - SHIPPED - GATE_PROVEN - FLOOR_DEAD))
# A dead floor MUST be lowered explicitly. Left at the 0.80 default it would
# reject three quarters of correct Meetei Mayek -- ~150k of 200,165 -- and half
# of all correct Bodo, neither of which is a translation problem.
for code in sorted(FLOOR_DEAD & set(codes)):
    check(f"CRITICAL: {code} floor is neutralised, not left at the default",
          L.get(code).semantic_similarity_threshold < 0.80,
          L.get(code).semantic_similarity_threshold)
    # The duplicate check runs cosine FIRST as a candidate filter. At 0.95 no
    # pair in either language is ever nominated, token overlap never runs, and
    # duplicate detection silently does nothing.
    check(f"{code} near-duplicate cosine is loosened so overlap can run",
          L.get(code).near_duplicate_similarity_threshold < 0.95,
          L.get(code).near_duplicate_similarity_threshold)
# The registry alone can no longer answer "does this language have a semantic
# gate" -- judge.enabled in the CONFIG decides that now. So the claim above has
# to be checked against the config files, or it is just a comment.
for cfg_path, langs in sorted(UNJUDGED.items()):
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           cfg_path), encoding="utf-8") as fh:
        _cfg = yaml.safe_load(fh)
    check(f"CRITICAL: {cfg_path} really has judging off ({', '.join(sorted(langs))})",
          _cfg["judge"].get("enabled", True) is False,
          _cfg["judge"].get("enabled", True))
for cfg_path, langs in sorted(JUDGED.items()):
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           cfg_path), encoding="utf-8") as fh:
        _cfg = yaml.safe_load(fh)
    check(f"CRITICAL: {cfg_path} really has judging on ({', '.join(sorted(langs))})",
          _cfg["judge"].get("enabled", True) is True,
          _cfg["judge"].get("enabled", True))
check("Urdu is right-to-left", L.get("ur-IN").direction == "rtl")
check("Hindi and Marathi share Devanagari",
      L.get("hi-IN").script_ranges == L.get("mr-IN").script_ranges)
# Every language EXCEPT a dead-floor one, whose floor is deliberately
# neutralised above. A silent drift elsewhere would re-calibrate a shipped
# language's gate without anyone noticing.
_floored = sorted(set(codes) - FLOOR_DEAD)
check("every enabled language except the dead-floor ones uses the 0.80 floor",
      all(L.get(c).semantic_similarity_threshold == 0.80 for c in _floored),
      {c: L.get(c).semantic_similarity_threshold for c in _floored
       if L.get(c).semantic_similarity_threshold != 0.80})
for code, text in SCRIPT_SAMPLE.items():
    check(f"{code} recognises its own script",
          V.target_script_ratio(text, L.get(code)) > 0.9,
          round(V.target_script_ratio(text, L.get(code)), 2))
check("CRITICAL: Hindi profile scores Telugu text as 0",
      V.target_script_ratio(SCRIPT_SAMPLE["te-IN"], L.get("hi-IN")) == 0.0)
check("CRITICAL: Tamil profile scores Hindi text as 0",
      V.target_script_ratio(SCRIPT_SAMPLE["hi-IN"], L.get("ta-IN")) == 0.0)
def refuses(code, registry_path="config/languages.yaml"):
    """A language the registry should refuse to run at all."""
    try:
        L.get(code, registry_path)
        return False
    except ValueError:
        return True


# Against a synthetic registry, not against brx-IN. Every language in
# languages.yaml is now enabled, so hardcoding one here made this check pass for
# as long as that language stayed parked and then fail the day it shipped --
# testing the roster, not the refusal. The refusal is the mechanism worth
# protecting: get() must not hand back a profile for a language somebody turned
# off, because the run would then look entirely normal.
os.makedirs(SCR, exist_ok=True)
_tmp_registry = os.path.join(SCR, "languages_with_a_disabled_one.yaml")
with open(_tmp_registry, "w", encoding="utf-8") as fh:
    yaml.safe_dump({"defaults": L.load_registry()["defaults"],
                    "languages": {"zz-IN": {"name": "Parked",
                                            "script": "Devanagari",
                                            "script_ranges": ["ऀ-ॿ"],
                                            "enabled": False}}}, fh,
                   allow_unicode=True)
check("CRITICAL: a disabled language is refused, not silently run",
      refuses("zz-IN", _tmp_registry))
check("the same disabled language IS available to pilot tools",
      L.profile_ignoring_enabled("zz-IN", _tmp_registry).name == "Parked")
check("an unknown language is refused", refuses("xx-IN"))
check("every language in the registry is currently enabled",
      set(L.load_registry()["languages"]) == set(codes),
      sorted(set(L.load_registry()["languages"]) - set(codes)))

# ---------------------------------------------------------------- M2 --------
print("\n[M2. prompts render per language]")
for code in ("hi-IN", "ur-IN", "te-IN", "ta-IN"):
    p = L.get(code)
    for name in ("translator.txt", "judge_translation.txt", "romanize.txt"):
        raw = open(os.path.join(PROJ, "prompts", name), encoding="utf-8").read()
        rendered = L.render_prompt(raw, p)
        check(f"{code} {name}: no placeholder survives", "{{" not in rendered,
              rendered[rendered.index("{{"):][:30] if "{{" in rendered else "")
        check(f"{code} {name}: names the language", p.name in rendered)
rtl = L.render_prompt(
    open(os.path.join(PROJ, "prompts", "translator.txt"), encoding="utf-8").read(),
    L.get("ur-IN"))
check("CRITICAL: Urdu prompt says RIGHT-TO-LEFT", "RIGHT-TO-LEFT" in rtl)
check("Urdu prompt never says LEFT-TO-RIGHT", "LEFT-TO-RIGHT" not in rtl)

# ---------------------------------------------------------------- M3 --------
print("\n[M3. Hindi end to end]")
state_hi, log_hi, err_hi, work_hi = run_language("hi-IN", ROWS, "hi")
check("run completed", err_hi is None, err_hi or "")
check("all sentences accepted", all(e["status"] == "complete" for e in state_hi.values()),
      dict(Counter(e["status"] for e in state_hi.values())))
check("state under the language directory",
      os.path.exists(os.path.join(work_hi, "hi-IN", "state.json")))
check("rows record the target language",
      all(json.loads(l)["target_language"] == "hi-IN"
          for l in open(os.path.join(work_hi, "hi-IN", "final",
                                     "final_translations.jsonl"), encoding="utf-8")))
systems = {c["system"] for c in log_hi.calls}
check("CRITICAL: the model was told Hindi", all("Hindi" in s for s in systems))
check("no unrendered placeholder reached the model", not any("{{" in s for s in systems))

# ---------------------------------------------------------------- M4 --------
print("\n[M4. Telugu keeps its original paths]")
state_te, log_te, err_te, work_te = run_language("te-IN", ROWS, "te")
check("run completed", err_te is None, err_te or "")
check("CRITICAL: te-IN state is NOT under a te-IN/ directory",
      not os.path.exists(os.path.join(work_te, "te-IN", "state.json")))
check("te-IN state is at the legacy path",
      os.path.exists(os.path.join(work_te, "state.json")))
check("the model was told Telugu", all("Telugu" in c["system"] for c in log_te.calls))

# ---------------------------------------------------------------- M5 --------
print("\n[M5. the script gate rejects the wrong script]")
rules = yaml.safe_load(open("config/config_gemini.yaml"))["rules"]
ok, reason = V.check_translation_rules(
    "I went to the shop.", SCRIPT_SAMPLE["te-IN"], rules, L.get("hi-IN"))
check("CRITICAL: Telugu output fails a Hindi run", not ok, reason[:60])
check("the failure names the right language", "Hindi" in reason)
ok2, _ = V.check_translation_rules(
    "I went to the shop.", SCRIPT_SAMPLE["hi-IN"], rules, L.get("hi-IN"))
check("Hindi output passes a Hindi run", ok2)

# ---------------------------------------------------------------- M6 --------
print("\n[M6. entity preservation is script-agnostic]")
ent = [{"category": "urls", "text": "https://sbi.co.in/track", "policy": "exact"},
       {"category": "currencies", "text": "₹1,23,456", "policy": "digits"}]
for code in ("hi-IN", "ur-IN", "ta-IN"):
    good = SCRIPT_SAMPLE[code] + " https://sbi.co.in/track ₹1,23,456"
    check(f"{code}: entities intact -> pass", V.entities_preserved(good, ent)[0])
bad = SCRIPT_SAMPLE["hi-IN"] + " https://sbi.co.in/track ₹123456"
okb, rb = V.entities_preserved(bad, ent)
check("CRITICAL: Indian grouping destroyed -> fail in any language", not okb, rb[:55])

# ---------------------------------------------------------------- M7/M8 -----
print("\n[M7. unquoted JSON keys are repaired (cost 144 chunks on Hindi)]")
unquoted = ('{"translations": [{ sentence_id: "1_1", translation: "ठीक है" },'
            '{ sentence_id: "1_2", translation: "बहुत अच्छा" }]}')
out = _parse_translations(unquoted, [{"sentence_id": "1_1"}, {"sentence_id": "1_2"}])
check("CRITICAL: both translations recovered", len(out) == 2, sorted(out))
check("valid JSON still parses",
      len(_parse_translations('{"translations":[{"sentence_id":"1_1","translation":"ok"}]}',
                              [{"sentence_id": "1_1"}])) == 1)

print("\n[M8. the repair does not corrupt valid content]")
colon = '{"translations":[{"sentence_id":"1_1","translation":"समय 6:30 PM है, ठीक"}]}'
check("CRITICAL: a colon inside a value survives untouched",
      _parse_translations(colon, [{"sentence_id": "1_1"}]).get("1_1")
      == "समय 6:30 PM है, ठीक")
check("truncated input is NOT falsely repaired",
      loads_tolerant('{"translations":[{"sentence_id":"x","transl')[0] is None)
check("non-JSON is NOT falsely repaired",
      loads_tolerant("I cannot translate this.")[0] is None)

print("\n[M9. Sarvam entity masking]")
# Sarvam takes no prompt, so entity rules cannot be instructed: entities are
# masked to placeholders and substituted back. Both bugs below were real and
# both reported success while losing entities, which is why they are pinned
# here rather than left to a scratch script.
from agents.entity_masking import (  # noqa: E402
    mask_entities_for_translation, restore_entities,
)


def masks_cleanly(text, texts):
    ents = [{"text": t, "policy": "digits"} for t in texts]
    masked, mapping = mask_entities_for_translation(text, ents)
    back, missing = restore_entities(masked, mapping)
    return back == text and not missing and bool(mapping)


# The corpus holds 565 entities of <=3 chars, some of length 1. Replacing those
# one at a time rewrote placeholders already in the string: entity "2" turned an
# earlier "[[2]]" into "[[[[N]]]]", losing both entities at once.
check("CRITICAL: a 1-char entity does not corrupt an existing placeholder",
      masks_cleanly("Call 9695182140 on line 2 at gate 2.", ["9695182140", "2"]))
check("a short entity inside a longer one survives",
      masks_cleanly("Order 10 shipped 2010-10-08.", ["10", "2010-10-08"]))
check("the same entity twice restores in both places",
      masks_cleanly("Ref INC48 and again INC48.", ["INC48"]))
check("regex metacharacters in an entity do not break the pattern",
      masks_cleanly("Amount is Rs.1,23,456 (final).", ["Rs.1,23,456", "(final)"]))
check("a real 5-entity corpus sentence round-trips",
      masks_cleanly(
          "For ticket INC4803927 track on 20/06/2029 at 8.51 am via "
          "https://x.co/a/97801 or call 9695182140.",
          ["9695182140", "20/06/2029", "8.51 am", "INC4803927",
           "https://x.co/a/97801"]))
# The entity field is `text`. Reading `value` masked NOTHING, sent every entity
# to the translator unprotected, then found no placeholder missing -- a silent
# pass that shipped exactly the damage masking exists to prevent.
_masked, _map = mask_entities_for_translation(
    "Ticket INC4803927 please.", [{"text": "INC4803927", "policy": "exact"}])
check("CRITICAL: masking reads the entity's `text` field, not `value`",
      len(_map) == 1 and "INC4803927" not in _masked, _masked)
# A lost or invented placeholder must be reported so the sentence is dropped
# rather than shipped with an entity in an unknown position.
check("a lost placeholder is detected",
      restore_entities("translated text", {"[[0]]": "INC48"})[1] == ["[[0]]"])
check("an invented placeholder is detected",
      restore_entities("[[0]] and [[9]]", {"[[0]]": "INC48"})[1] == ["[[9]]"])


def rejects_placeholder_source():
    try:
        mask_entities_for_translation("A [[0]] literal", [{"text": "x", "policy": "exact"}])
        return False
    except ValueError:
        return True


check("a placeholder-shaped source is refused, not masked ambiguously",
      rejects_placeholder_source())

print("\n[M10. Sarvam request batching]")
# /translate takes one string, so batching joins sentences with [[S0]] markers
# and splits the result back. Mis-pairing sentence 7's translation with
# sentence 8's source would be invisible downstream -- fluent, right script,
# passes every automated check -- so every way the markers can come back wrong
# must return None and force a one-at-a-time re-send.
import agents.translator_sarvam as _sv  # noqa: E402
_mk = _sv._SENTENCE_MARKER.format
check("a clean batch splits back in order",
      _sv._split_batch(f"{_mk(i=0)} alpha {_mk(i=1)} beta {_mk(i=2)} gamma", 3)
      == ["alpha", "beta", "gamma"])
check("CRITICAL: a dropped marker is refused, not guessed",
      _sv._split_batch(f"{_mk(i=0)} a {_mk(i=2)} c", 3) is None)
check("CRITICAL: reordered markers are refused",
      _sv._split_batch(f"{_mk(i=1)} b {_mk(i=0)} a {_mk(i=2)} c", 3) is None)
check("CRITICAL: duplicated markers are refused",
      _sv._split_batch(f"{_mk(i=0)} a {_mk(i=0)} a {_mk(i=2)} c", 3) is None)
check("a wrong segment count is refused",
      _sv._split_batch(f"{_mk(i=0)} a {_mk(i=1)} b", 3) is None)
check("a marker with an empty segment is refused",
      _sv._split_batch(f"{_mk(i=0)} a {_mk(i=1)}  {_mk(i=2)} c", 3) is None)
# The entity placeholders are [[0]], [[1]].. and the sentence markers [[S0]]..
# Confusing the two would silently shred entities inside batched sentences.
check("CRITICAL: entity [[0]] is not mistaken for a sentence marker",
      _sv._split_batch(f"{_mk(i=0)} [[0]] and [[12]] {_mk(i=1)} tail", 2)
      == ["[[0]] and [[12]]", "tail"])
_packed = _sv._pack([(f"s{i}", "x" * 900, {}) for i in range(5)],
                    _sv.MAX_INPUT_CHARS - _sv._MARKER_OVERHEAD, 20)
check("packing respects the character limit, not just the item count",
      all(sum(len(t[1]) for t in b) <= _sv.MAX_INPUT_CHARS for b in _packed),
      [sum(len(t[1]) for t in b) for b in _packed])

# --- M11 -------------------------------------------------------------------
# Request batching is ON as a CEILING (sarvam.batch_size), and the translator
# lowers it when it stops paying. The break-even is exact, not a preference: a
# surviving batch of n costs 1 request for n sentences and a failed one costs
# 1+n, so batching beats not batching exactly when the survival rate p > 1/n.
# These checks are that rule, and they exist because the FIRST version of this
# used "3 consecutive failures" and was measured under-reacting on the 19:47
# ks-IN run -- 12 failed batches of 4 in 80 seconds, one step down, because
# interleaved successes kept resetting the streak.
print("\n[M11. Sarvam batch size tracks the break-even survival rate]")


def _feed(pattern, times=1, ceiling=4, reset=True):
    """Feed a survival pattern and return the resulting batch size."""
    if reset:
        _sv._reset_batch_state()
        _sv._effective_batch_size(ceiling)
    for _ in range(times):
        for ok in pattern:
            _sv._note_batch_outcome(ok)
    return _sv._effective_batch_size(ceiling)


_sv_log = logging.getLogger("agents.translator_sarvam")
_sv_was = _sv_log.level
_sv_log.setLevel(logging.ERROR)

def _spread(rate, n):
    """`n` outcomes at `rate` survival, spread evenly so no long streaks form."""
    out, acc = [], 0.0
    for _ in range(n):
        acc += rate
        if acc >= 1.0:
            acc -= 1.0
            out.append(True)
        else:
            out.append(False)
    return out


check("starts at the configured ceiling", _feed([]) == 4)
# The streak shortcut exists to kill a plainly dead size without waiting out the
# whole sample, so it still fires -- but only BEFORE a sample exists.
check("a few failures are not yet evidence", _feed([False] * 9) == 4)
check("10 straight failures with no sample yet step down",
      _feed([False] * 10) == 2)
check("it keeps stepping: 4 -> 2 -> 1 on 20 straight failures",
      _feed([False] * 20) == 1)
check("CRITICAL: 1 is the floor, never 0", _feed([False] * 200) == 1)

# THE REGRESSION. On the ks-IN run of 2026-11-03 batch 4 held 38-44% survival
# over 200 batches -- paying, against a 25% break-even -- and was then discarded
# by a run of 10 consecutive failures. At a 58% failure rate those 200 batches
# hold 191 windows and the expected number of all-fail windows is 0.82, so the
# streak rule was more likely than not to fire on a configuration it had itself
# measured working. It cost about 1.1 days on that language.
_replay = _spread(0.42, 200)
check("the replay really is ~42% survival over 200 batches",
      195 <= len(_replay) * 1 <= 205 and 0.40 <= sum(_replay) / len(_replay) <= 0.44,
      f"{sum(_replay)}/{len(_replay)}")
check("CRITICAL: a losing streak AFTER a good sample is variance, not evidence",
      _feed(_replay + [False] * 10) == 4)
check("... and a longer one still is", _feed(_replay + [False] * 40) == 4)

# Below the sample threshold nothing is believed, so a size cannot be condemned
# on a handful of batches.
# 20 batches at 20% survival reads below the 25% break-even, but it is half the
# required sample and no streak reaches 10, so nothing is concluded yet. (An
# earlier version of this check was written with an `or` that made it pass
# either way, which is not a check.)
_thin = _spread(0.20, 20)
check("20 batches below break-even concludes nothing", _feed(_thin) == 4)
check("40% survival at n=4 is kept -- it beats the 25% break-even",
      _feed(_spread(0.40, 40)) == 4)
# Laplace smoothing (+1/+1) pulls a thin sample toward "keep", because a step
# down is permanent and keeping is the recoverable direction. At the exact
# break-even that means it keeps batching rather than flipping on noise.
check("exactly 25% at n=4 is KEPT -- smoothing reads 11/42 = 26%",
      _feed(_spread(0.25, 40)) == 4)
check("clearly below break-even at n=4 steps down", _feed(_spread(0.18, 40)) == 2)
# Same rule one rung down, where the bar is twice as high.
check("40% survival at n=2 steps down -- a batch of 2 needs 50%",
      _feed(_spread(0.40, 40), ceiling=2) == 1)
check("65% survival at n=2 is kept", _feed(_spread(0.65, 40), ceiling=2) == 2)

check("CRITICAL: it never climbs back after stepping down",
      _feed([False] * 10 + [True] * 100) == 2)
check("a ceiling of 1 means batching stays off", _feed([False] * 40, ceiling=1) == 1)
check("a nonsense ceiling of 0 is clamped to 1", _feed([], ceiling=0) == 1)
_feed([False] * 20)
check("at the floor, further outcomes are ignored",
      (_sv._note_batch_outcome(False), _sv._batch_stats())[1] == (1, 0, 0))

_feed([True, False], times=25)
_size, _tried, _survived = _sv._batch_stats()
check("the survival count is tracked, not just failures",
      _tried > 0 and _survived > 0, (_size, _tried, _survived))

# 16 worker threads report outcomes concurrently against one shared counter.
_sv._reset_batch_state()
_sv._effective_batch_size(4)
_threads = [threading.Thread(
    target=lambda: [_sv._note_batch_outcome(False) for _ in range(50)])
    for _ in range(16)]
for _t in _threads:
    _t.start()
for _t in _threads:
    _t.join()
check("CRITICAL: thread-safe under 16 concurrent workers",
      _sv._effective_batch_size(4) == 1)
_sv_log.setLevel(_sv_was)
_sv._reset_batch_state()

# --- M12 -------------------------------------------------------------------
# --judge / --no-judge override whether a run judges. That flag decides whether
# a language ships with two semantic gates or none, and it also moves the
# self-judge interlock, because whether a model is allowed to translate depends
# on whether it is also grading. So both directions get checked against the REAL
# config files rather than a fixture -- the thing that can break is a config, not
# the checker.
print("\n[M12. the --judge override moves with the self-judge interlock]")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg(path, code, judge=None):
    with open(os.path.join(_ROOT, path), encoding="utf-8") as fh:
        c = yaml.safe_load(fh)
    c["_language"] = L.get(code)
    if judge is not None:          # exactly what run() does for the CLI flag
        c["judge"]["enabled"] = judge
    return c


def _invariants_hold(cfg):
    try:
        orch.check_config_invariants(cfg)
        return True
    except (ValueError, KeyError):
        return False


check("ks-IN may be judged: Sarvam translates, Gemini grades",
      _invariants_hold(_cfg("config/config_sarvam.yaml", "ks-IN", judge=True)))
check("ks-IN may also run unjudged",
      _invariants_hold(_cfg("config/config_sarvam.yaml", "ks-IN", judge=False)))
# config_mni.yaml points tier 2 at gemini-3.7-flash, which is the judge's model.
# That is legal ONLY because judging is off there. Turning it back on with a
# flag must not slip past the interlock -- this is how 14,222 te-IN rows came to
# be graded by the model that wrote them.
check("mni-IN runs unjudged with the judge's model on tier 2",
      _invariants_hold(_cfg("config/config_mni.yaml", "mni-IN", judge=False)))
check("CRITICAL: --judge on mni-IN is REFUSED, not accepted silently",
      not _invariants_hold(_cfg("config/config_mni.yaml", "mni-IN", judge=True)))
# And the flag must actually be plumbed, not just accepted by argparse.
import inspect
check("run() takes the judge override",
      "judge" in inspect.signature(orch.run).parameters)
_main_src = open(os.path.join(_ROOT, "main.py"), encoding="utf-8").read()
check("main.py passes it through to run()", "judge=args.judge" in _main_src)
check("the two flags are mutually exclusive",
      "add_mutually_exclusive_group" in _main_src)

# --- M13 -------------------------------------------------------------------
# One process per state file. This is the only check here guarding against a
# mistake that has now been made four times -- 2x mai-IN, 4x mni-IN, 2x ks-IN --
# and every time it looked completely normal, because nothing is wrong with
# either run on its own. They just overwrite each other: each holds the whole
# state in memory and save() rewrites all of it, so the last saver wins and the
# other's finished, paid-for work is gone.
print("\n[M13. one process per state file]")
from pipeline.state import PipelineState, StateLockedError  # noqa: E402

_lockdir = os.path.join(SCR, "lock")
os.makedirs(_lockdir, exist_ok=True)
_lockpath = os.path.join(_lockdir, "state.json")


def _second_writer_refused(path):
    try:
        PipelineState(path)
        return False
    except StateLockedError:
        return True


_held = PipelineState(_lockpath)
check("CRITICAL: a second writer on the same state file is refused",
      _second_writer_refused(_lockpath))
check("a different language's state file is unaffected",
      not _second_writer_refused(os.path.join(_lockdir, "other.json")))
# Readers must not be locked out. The monitor is the one command you run when
# something is already going wrong, and it reads state.json directly.
_held.save()
check("the state file is still readable while locked",
      json.load(open(_lockpath, encoding="utf-8")).get("sentences") == {})
check("lock=False is available for read-only tooling",
      PipelineState(_lockpath, lock=False) is not None)
check("the lock names its holder for the error message",
      str(os.getpid()) in open(_lockpath + ".lock", encoding="utf-8").read())
_held.release_lock()
check("releasing hands it to the next writer",
      not _second_writer_refused(_lockpath))
# flock, not a pid file: the kernel drops it when the process dies, so a killed
# run leaves nothing stale to clean up or to override by hand.
_child = subprocess.run(
    [sys.executable, "-c",
     f"import sys; sys.path.insert(0, {_ROOT!r});"
     f"from pipeline.state import PipelineState;"
     f"s = PipelineState({_lockpath!r})"],
    capture_output=True, text=True)
check("CRITICAL: a dead process leaves no stale lock",
      _child.returncode == 0 and not _second_writer_refused(_lockpath),
      _child.stderr[-120:] if _child.returncode else "")

# --- M14 -------------------------------------------------------------------
# SARVAM_API_KEY is validated for SHAPE, not just presence, and never appears in
# a message. Both halves are from one incident: on 2026-11-03 the variable held
# a whole three-line shell block including the literal `sk_...` placeholder. It
# was non-empty so it passed, .strip() left the embedded newlines, and requests
# refused it as a header value four times per chunk for two and a half minutes
# while reporting it as a transient network error. With a REAL key that same
# path would have written the secret into the run log on every retry, because
# the HTTP layer puts the rejected header value in its exception text.
print("\n[M14. the Sarvam key is validated, and never logged]")

# Built from pieces so no key-shaped literal ever appears in the source. It only has
# to look plausible to the shape check -- it is not, and never was, a credential.
_REAL = "sk_" + "x" * 8 + "_" + "y" * 24


def _key_result(value):
    """(accepted, message) for this SARVAM_API_KEY value."""
    before = os.environ.get("SARVAM_API_KEY")
    os.environ.pop("SARVAM_API_KEY", None)
    if value is not None:
        os.environ["SARVAM_API_KEY"] = value
    try:
        return True, _sv._api_key()
    except RuntimeError as exc:
        return False, str(exc)
    finally:
        os.environ.pop("SARVAM_API_KEY", None)
        if before is not None:
            os.environ["SARVAM_API_KEY"] = before


_PASTED_BLOCK = ("cd /path/to/project\nexport SARVAM_API_KEY=sk_...\n"
                 "setsid nohup python3 main.py --language ks-IN &")

check("a missing key is refused", not _key_result(None)[0])
check("an empty key is refused", not _key_result("")[0])
check("CRITICAL: the example placeholder is refused, not used as a key",
      not _key_result("sk_...")[0])
check("CRITICAL: a whole pasted shell block is refused",
      not _key_result(_PASTED_BLOCK)[0])
check("the message says it spans several lines",
      "3 lines" in _key_result(_PASTED_BLOCK)[1])
check("an internal space is refused", not _key_result("sk_abc def_ghijklmnop")[0])
check("a too-short value is refused", not _key_result("sk_abc")[0])
check("a plausible key is accepted", _key_result(_REAL) == (True, _REAL))
# Surrounding whitespace is a paste artefact, not a wrong key.
check("surrounding whitespace is stripped, not rejected",
      _key_result("\n  " + _REAL + "  \n") == (True, _REAL))
# The whole point of the shape checks is that the value never becomes a header
# and therefore never reaches a log line.
for _name, _bad in (("pasted block", _PASTED_BLOCK),
                    ("key with a space", _REAL[:10] + " " + _REAL[10:])):
    _ok, _msg = _key_result(_bad)
    check(f"CRITICAL: the {_name} is not echoed in the error",
          not _ok and _bad.strip() not in _msg and _REAL not in _msg)

# --- M15 -------------------------------------------------------------------
# No GCP project identifier is committed. vertex.project holds an env reference
# and the client resolves it, failing loudly if it is unset, because an empty
# project otherwise surfaces as an opaque 4xx hours into a run.
print("\n[M15. vertex.project comes from the environment]")
_saved_proj = os.environ.pop("GOOGLE_CLOUD_PROJECT", None)
try:
    # Run from a directory with no .env above it, so the fallback cannot rescue it.
    _cwd = os.getcwd()
    os.makedirs(SCR, exist_ok=True)
    os.chdir(SCR)
    try:
        vertex_client.resolve_project("${GOOGLE_CLOUD_PROJECT}")
        _unset_refused = False
    except Exception as exc:  # noqa: BLE001
        import pipeline.retry as _retry
        # Named in the message AND classed permanent, so a run stops instead of
        # retrying every chunk and ending "successfully" with all work pending.
        _unset_refused = "GOOGLE_CLOUD_PROJECT" in str(exc) and _retry.is_permanent(exc)
    finally:
        os.chdir(_cwd)
    check("CRITICAL: an unset project is a PERMANENT failure that names the variable", _unset_refused)
    os.environ["GOOGLE_CLOUD_PROJECT"] = "demo-project"
    check("${VAR} is resolved from the environment",
          vertex_client.resolve_project("${GOOGLE_CLOUD_PROJECT}") == "demo-project")
    check("a bare $VAR is resolved too",
          vertex_client.resolve_project("$GOOGLE_CLOUD_PROJECT") == "demo-project")
    check("an empty value falls back to GOOGLE_CLOUD_PROJECT",
          vertex_client.resolve_project("") == "demo-project")
    check("a literal id is used as written",
          vertex_client.resolve_project("my-literal-id") == "my-literal-id")
finally:
    os.environ.pop("GOOGLE_CLOUD_PROJECT", None)
    if _saved_proj is not None:
        os.environ["GOOGLE_CLOUD_PROJECT"] = _saved_proj
for _cfg_name in sorted(os.listdir("config")):
    if _cfg_name.startswith("config_") and _cfg_name.endswith(".yaml"):
        with open(os.path.join("config", _cfg_name), encoding="utf-8") as fh:
            _project = yaml.safe_load(fh)["vertex"]["project"]
        check(f"config/{_cfg_name} commits no project identifier",
              str(_project).startswith("${"), _project)

shutil.rmtree(SCR, ignore_errors=True)
print("\n" + "=" * 64)
print("ALL CHECKS PASSED" if not FAILS
      else f"{len(FAILS)} FAILURE(S):\n  - " + "\n  - ".join(FAILS))
sys.exit(1 if FAILS else 0)
