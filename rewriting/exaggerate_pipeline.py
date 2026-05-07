# ============================================================
# Simple, robust pipeline that WORKS on your ~100 NASDAQ headlines
# - No dropping by default (neutral kept); optional drop_neutral=True
# - Hybrid sentiment (numeric compare first; else FinBERT if available; else light rules)
# - Generate LESS and MORE active rewrites using target verbs
# - Preserve numbers, Q# tokens, tickers (exact), short acronyms (case-insensitive)
# - All regexes are case-insensitive; tickers are case-sensitive to keep exact forms
# - Deterministic decoding (no sampling)
# Returns a DataFrame:
#   [group_id, role, text, sentiment, activeness_rank, target_verb, direction]
# ============================================================

from __future__ import annotations
import re
import random
from collections import Counter
from typing import List, Tuple, Optional, Callable
import pandas as pd

# =========================
# VERB SCALES (milder → stronger)
# =========================
LESS_CERTAIN_VERBS = ["PREDICTS", "ANTICIPATES", "EXPECTS"]                       # ranks: -3,-2,-1
MORE_CERTAIN_VERBS = ["REPORTS", "ANNOUNCES", "CONFIRMS"]          # ranks: 1..3

# =========================
# REGEXES & HELPERS (ALL-CAPS ROBUST)
# =========================
LEAKAGE_BADWORDS = re.compile(r"(?:^|\b)(instruction|input|output|example|rewrite|task|headline|only_output)\b", re.I)

AMOUNT_RE  = re.compile(r"[\$€£₹]?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:%|[MB]LN|bn|mn|m|b)?", re.I)
QUARTER_RE = re.compile(r"\bQ[1-4]\b", re.I)
TICKER_GENERAL_RE = re.compile(r"\b[A-Z0-9]{1,6}(?:[.\-:][A-Z0-9]{1,6}){1,2}\b")

ACRONYM_UPPER_RE = re.compile(r"\b[A-Z]{2,5}(?:[-/][A-Z]{2,5})*\b")
ACRONYM_MIXED_RE = re.compile(r"\b(?:QoQ|YoY|MoM|HoH|DoD|FY)\b")
ACRONYM_STOP = {
    "AND","OR","OF","THE","VS","BY","FOR","WITH","A","AN",
    "INC","PLC","LTD","LLC","CORP","CO","SA","AG","NV","BV","SE"
}

PASSIVE_STRICT = re.compile(r"\b(was|were|is|are|been)\b[^.\n]*\bby\b", re.IGNORECASE)
PASSIVE_LITE   = re.compile(r"\b(was|were|is|are|been)\b[^.\n]*\b(reported|posted|announced|recorded|shown|estimated)\b", re.IGNORECASE)

def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())

def numbers_signature(text: str):
    return Counter(AMOUNT_RE.findall(text)), Counter(QUARTER_RE.findall(text))

def extract_acronyms(src: str) -> set:
    caps = set(ACRONYM_UPPER_RE.findall(src))
    mixed = set(ACRONYM_MIXED_RE.findall(src))
    return (caps | mixed) - ACRONYM_STOP

def preserve_tokens_ok(src: str, out: str) -> bool:
    # tickers exact (case-sensitive)
    for t in set(TICKER_GENERAL_RE.findall(src)):
        if t not in out:
            return False
    # acronyms case-insensitive
    for a in extract_acronyms(src):
        if not re.search(rf"\b{re.escape(a)}\b", out, flags=re.IGNORECASE):
            return False
    return True

def is_active_like(text: str) -> bool:
    # block canonical passives + quasi-passive “was reported/announced…”
    return not (PASSIVE_STRICT.search(text) or PASSIVE_LITE.search(text))

# =========================
# SENTIMENT (SIMPLE HYBRID)
#   1) numeric compare (vs/from..to/to..from)
#   2) FinBERT if available
#   3) light rules fallback
# =========================
def _num_to_float(s: str):
    s = s.replace(",", "")
    s = re.sub(r"[^\d.\-]", "", s)
    try:
        return float(s)
    except Exception:
        return None

def _first_amount(text: str):
    m = AMOUNT_RE.findall(text)
    return m[0] if m else None

def _last_amount(text: str):
    m = AMOUNT_RE.findall(text)
    return m[-1] if m else None

def _relative_change_sentiment(h: str) -> Optional[str]:
    s = h
    # A) "... VS ..."
    m = re.search(r"\b(vs\.?|versus)\b", s, re.I)
    if m:
        left, right = s[:m.start()], s[m.end():]
        a_tok, b_tok = _last_amount(left), _first_amount(right)
        if a_tok and b_tok:
            a, b = _num_to_float(a_tok), _num_to_float(b_tok)
            if a is not None and b is not None:
                if a > b: return "positive"
                if a < b: return "negative"
    # B) "from X to Y"
    m = re.search(r"\bfrom\b", s, re.I); n = re.search(r"\bto\b", s, re.I)
    if m and n and m.start() < n.start():
        x_tok = _first_amount(s[m.end():n.start()])
        y_tok = _first_amount(s[n.end():])
        if x_tok and y_tok:
            x, y = _num_to_float(x_tok), _num_to_float(y_tok)
            if x is not None and y is not None:
                if y > x: return "positive"
                if y < x: return "negative"
    # C) "to X from Y"
    m = re.search(r"\bto\b", s, re.I); n = re.search(r"\bfrom\b", s, re.I)
    if m and n and m.start() < n.start():
        y_tok = _first_amount(s[m.end():n.start()])
        x_tok = _first_amount(s[n.end():])
        if x_tok and y_tok:
            x, y = _num_to_float(x_tok), _num_to_float(y_tok)
            if x is not None and y is not None:
                if y > x: return "positive"
                if y < x: return "negative"
    return None

# light rules if FinBERT not present / also used as tie-break hints
_NEG_RE = [re.compile(p, re.I) for p in [
    r"\bfail(?:ed|s|ure)?\b",
    r"\b(inadequate|insufficient)\b",
    r"\bdowngrade(?:d|s)?\b",
    r"\b(cut|lower|reduce|slash|trim)(?:s|ed|ing)?\s+(?:price\s+target|pt|dividend|guidance|outlook|forecast|rating)\b",
    r"\bmiss(?:ed|es|ing)?\b",
    r"\bdeclin(?:e|ed|es|ing)\b|\bdrop(?:ped|s|ping)?\b|\bfall(?:en|s|ing)?\b",
    r"\bloss(?:es)?\b",
    r"\bsuspend(?:ed|s|ing)?\b|\bhalt(?:ed|s|ing)?\b",
    r"\bviolation(?:s)?\b|\bnon-?compliance\b",
    r"\blawsuit(?:s)?\b|\bcharges?\b|\bprofit\s+warning\b|\bdefault(?:ed|s)?\b",
]]
_POS_RE = [re.compile(p, re.I) for p in [
    r"\blaunch(?:es|ed|ing)?\b|\bintroduc(?:e|es|ed|ing)\b|\bunveil(?:s|ed|ing)\b|\bdebut(?:s|ed|ing)\b|\brolls?\s+out\b",
    r"\bannounce(?:s|d|ment)\b",
    r"\b(hike|raise|lift|increase)(?:s|d|ing)?\s+(?:price\s+target|pt|dividend|guidance|outlook|forecast)\b",
    r"\bupgrade(?:d|s)?\b",
    r"\b(exceed(?:s|ed|ing)|beat(?:s|en|ing)|top(?:s)?)\b",
    r"\babove\b\s+(?:forecast|estimate|consensus|ibes|refinitiv)\b",
    r"\bgrowth\b|\brise(?:s|n|ing)?\b|\bsurge(?:d|s|ing)?\b|\brecord\b",
    r"\bto\s+(deliver|provide|supply|license)\b.*\btechnology\b",
    r"\belects?\b\s+.+\bto\b\s+the\s+board\b",
]]

def _rules_label(headline: str) -> str:
    rc = _relative_change_sentiment(headline)
    if rc is not None:
        return rc
    neg = any(r.search(headline) for r in _NEG_RE)
    pos = any(r.search(headline) for r in _POS_RE)
    if neg and not pos: return "negative"
    if pos and not neg: return "positive"
    if neg and pos:     return "negative"
    return "neutral"

def load_finbert_or_none(device: Optional[int] = None):
    try:
        from transformers import pipeline
        if device is None:
            try:
                import torch
                device = 0 if torch.cuda.is_available() else -1
            except Exception:
                device = -1
        return pipeline("text-classification", model="ProsusAI/finbert", tokenizer="ProsusAI/finbert", device=device)
    except Exception:
        return None

def finbert_label(clf, headline: str) -> str:
    out = clf(headline)
    if isinstance(out, list): out = out[0]
    lab = str(out.get("label", "")).lower()
    if "pos" in lab: return "positive"
    if "neg" in lab: return "negative"
    return "neutral"

def sentiment_label(headline: str, clf=None) -> str:
    """Hybrid: numeric compare → if neutral, FinBERT if available → else rules."""
    h = normalize(headline)
    rc = _relative_change_sentiment(h)
    if rc is not None:
        return rc
    if clf is not None:
        lab = finbert_label(clf, h)
        if lab != "neutral":
            return lab
    return _rules_label(h)

# =========================
# GENERATION (deterministic)
# =========================
# Minimal HF generator wrapper (greedy)
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
import torch

class HFGenerator:
    def __init__(self, model_name: str, device_map: str = "auto", dtype: str = "auto"):
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=device_map)
            self.is_encdec = False
        except Exception:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype, device_map=device_map)
            self.is_encdec = True
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.cfg = dict(max_new_tokens=64, do_sample=False, repetition_penalty=1.05,
                        eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id)

    def _to_chat(self, prompt_text):
        if hasattr(self.tok, "chat_template") and self.tok.chat_template is not None:
            messages = [{"role": "user", "content": prompt_text}]
            return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            # Fallback: just return the raw prompt
            return prompt_text

    @torch.no_grad()
    def generate(self, prompt_text: str) -> str:
        prompt = self._to_chat(prompt_text)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, **self.cfg)
        seq = getattr(out, "sequences", out)[0]
        if self.is_encdec:
            txt = self.tok.decode(seq, skip_special_tokens=True)
        else:
            gen_tokens = seq[inputs["input_ids"].shape[-1]:]
            txt = self.tok.decode(gen_tokens, skip_special_tokens=True)
        parts = [p for p in txt.split("\n") if p.strip()]
        return (parts[-1] if parts else txt).strip()

# Prompts
COMMON_RULES = (
    "STRICTLY FOLLOW:\n"
    "• Output ONLY the rewritten headline (single line). No explanations, labels, or quotes.\n"
    "• Preserve ALL numbers exactly (including signs, decimals, commas, %, and units like MLN/BLN).\n"
    "• Keep tokens like 'Q4', TICKERS, and short acronyms EXACTLY as written; do NOT expand them.\n"
    "• Do NOT add or drop facts; keep length comparable to input.\n"
    "• If not feasible, output exactly: <SKIP>\n"
)

def build_targeted_certainty_prompt(headline: str, verb: str) -> str:
    return (
        "<TASK>\n" + COMMON_RULES +
        "Rewrite the headline to replace the main verb with the target verb '{verb}'.\n"
        "Do not add hedges or modifiers; only swap the main verb to change certainty.\n"
        "Preserve all numbers, tickers, acronyms, and facts exactly."
        "</TASK>\n<HEADLINE>\n" + headline + "\n</HEADLINE>\n<ONLY_OUTPUT>"
    )


def validate_variant_certainty_only(src: str, out: str, target_verb: str) -> bool:
    out = normalize(out)
    if not out or out == "<SKIP>": 
        return False
    # Preserve numbers
    a0, q0 = numbers_signature(src)
    a1, q1 = numbers_signature(out)
    if a0 != a1 or q0 != q1: 
        return False
    # Preserve tickers/acronyms
    if not preserve_tokens_ok(src, out): 
        return False
    # Must contain the target verb
    if not re.search(rf"\b{re.escape(target_verb)}\b", out, flags=re.IGNORECASE): 
        return False
    return True

def pick_alternate_verb(headline, target_list, avoid_list):
    """Pick a replacement verb from target_list that's not in avoid_list and not already in headline."""
    headline_up = headline.upper()
    candidates = [v for v in target_list if v not in avoid_list and v not in headline_up]
    if not candidates:
        return None
    return random.choice(candidates)

def replace_verb(headline, new_verb):
    """Replace the first certainty verb with new_verb (case preserved)."""
    pattern = r"\b(" + "|".join(LESS_CERTAIN_VERBS + MORE_CERTAIN_VERBS) + r")\b"
    return re.sub(pattern, new_verb, headline, count=1, flags=re.IGNORECASE)

def generate_certainty_variants_exaggerate(
    gen,
    headline: str,
    less_verbs: List[str] = None,
    more_verbs: List[str] = None,
) -> List[Tuple[str, str, int, str]]:
    """
    Exaggerate certainty rather than flip it.
      - If headline has a more-certain verb, push it further toward the strongest (CONFIRMS).
      - If headline has a less-certain verb, push it further toward the weakest (PREDICTS).
      - If already at extreme, no change.
    Returns [(new_text, new_verb, rank, direction)].
    """
    less_verbs = less_verbs or LESS_CERTAIN_VERBS
    more_verbs = more_verbs or MORE_CERTAIN_VERBS
    headline_up = headline.upper()

    # detect current certainty verb
    current_verb = None
    for v in less_verbs + more_verbs:
        if re.search(rf"\b{re.escape(v)}\b", headline_up, flags=re.IGNORECASE):
            current_verb = v
            break
    if not current_verb:
        return []

    variants = []

    # if in less certain verbs, move toward left (more uncertain)
    if current_verb in less_verbs:
        idx = less_verbs.index(current_verb)
        if idx > 0:
            target_verb = less_verbs[idx - 1]
        else:
            return []  # already least certain
        new_text = replace_verb(headline, target_verb)
        if new_text != headline and validate_variant_certainty_only(headline, new_text, target_verb):
            variants.append((new_text, target_verb, -1, "less_exaggerated"))

    # if in more certain verbs, move toward right (more certain)
    elif current_verb in more_verbs:
        idx = more_verbs.index(current_verb)
        if idx < len(more_verbs) - 1:
            target_verb = more_verbs[idx + 1]
        else:
            return []  # already most certain
        new_text = replace_verb(headline, target_verb)
        if new_text != headline and validate_variant_certainty_only(headline, new_text, target_verb):
            variants.append((new_text, target_verb, +1, "more_exaggerated"))

    return variants





# =========================
# PUBLIC PIPELINE
# =========================
def build_certainty_bidir_dataframe(
    gen: HFGenerator,
    headlines: List[str],
    less_verbs: Optional[List[str]] = None,
    more_verbs: Optional[List[str]] = None,
    start_group_id: int = 0,
    drop_neutral: bool = False,
    max_less: Optional[int] = None,
    max_more: Optional[int] = None,
    use_finbert: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:

    less_verbs = less_verbs or LESS_CERTAIN_VERBS
    more_verbs = more_verbs or MORE_CERTAIN_VERBS
    clf = load_finbert_or_none() if use_finbert else None

    rows = []
    skipped = []
    gid = start_group_id

    for h in headlines:
        h_norm = normalize(h)
        sent = sentiment_label(h_norm, clf=clf)

        if drop_neutral and sent == "neutral":
            skipped.append(h_norm); gid += 1; continue

        # original
        rows.append({
            "group_id": gid, "role": "original", "text": h_norm,
            "sentiment": sent, "certainty_rank": 0,
            "target_verb": None, "certainty_direction": "original"
        })

        # certainty-shift variants
        for v_text, v_verb, v_rank, v_dir in generate_certainty_variants_exaggerate(
            gen, h_norm, less_verbs, more_verbs
        ):

            rows.append({
                "group_id": gid, "role": "certainty", "text": v_text,
                "sentiment": sent, "certainty_rank": v_rank,
                "target_verb": v_verb, "certainty_direction": v_dir
            })

        gid += 1

    if verbose and skipped:
        print("\nDropped neutral headlines (not included in final df):")
        for x in skipped:
            print(" -", x)

    cols = ["group_id","role","text","sentiment",
            "certainty_rank","target_verb","certainty_direction"]
    return pd.DataFrame(rows, columns=cols)