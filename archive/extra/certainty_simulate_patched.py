# ============================================================
# Deterministic, style-validated headline simulator -> DataFrame
# - Generates active, passive, pos_non_neg, pos_double_neg (for pos & neg)
# - Strict numerics + Q# tokens + TICKERS + SHORT ACRONYMS (auto-detected)
# - Greedy decoding (no sampling), leakage & style validators
# - Optional corpus auditing
# ============================================================

import re
from collections import Counter, defaultdict
from typing import List, Optional, Tuple, Dict
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

# --- Certainty wordlist (from CSV) ---


# expects CSV with columns: word,label
# where label is either "certain" or "uncertain"
try:
    df_words = pd.read_csv("short_certainty_list.csv")
    CERTAIN_WORDS = set(df_words[df_words["label"].str.lower()=="certain"]["word"].str.lower())
    UNCERTAIN_WORDS = set(df_words[df_words["label"].str.lower()=="uncertain"]["word"].str.lower())
except Exception:
    CERTAIN_WORDS, UNCERTAIN_WORDS = set(), set()


# ----------------------------------------
# Sentiment cues & opinion filter
# ----------------------------------------
POS_WORDS = {
    "strong", "growth", "beats", "exceeds", "surge", "rise",
    "profit", "above", "delivers", "improves"
}
NEG_WORDS = {
    "loss", "miss", "decline", "drop", "below", "falls", "fall", "negative"
}
BANNED_OPINION = re.compile(
    r"\b(significant|disappointing|remarkable|stellar|poor|excellent|massive|huge|tiny)\b",
    re.I
)

# ----------------------------------------
# Model wrapper (greedy, deterministic)
# ----------------------------------------
class HFGenerator:
    def __init__(self, model_name, device_map: str = "auto", dtype: str = "auto"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, device_map=device_map
            )
            self.is_encdec = False
        except Exception:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name, dtype=dtype, device_map=device_map
            )
            self.is_encdec = True

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.gen_cfg = dict(
            max_new_tokens=64,
            do_sample=False,                # greedy determinism
            repetition_penalty=1.05,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )

    def _to_chat(self, prompt_text: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template is not None:
            messages = [
                {"role": "system", "content": "You rewrite financial headlines. Return exactly one line."},
                {"role": "user", "content": prompt_text},
            ]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        # fallback for non-chat models
        return prompt_text


    @torch.no_grad()
    def generate(self, prompt_text: str) -> str:
        prompt = self._to_chat(prompt_text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, **self.gen_cfg)

        out_ids = getattr(outputs, "sequences", outputs)
        if self.is_encdec:
            text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)
        else:
            gen_tokens = out_ids[0][inputs["input_ids"].shape[-1]:]
            text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)

        parts = [p for p in text.split("\n") if p.strip()]
        return (parts[-1] if parts else text).strip()

# ----------------------------------------
# Prompts (leakage-resistant; keep tokens exactly)
# ----------------------------------------
COMMON_RULES = (
    "STRICTLY FOLLOW:\n"
    "• Output ONLY the rewritten headline (single line). No explanations, no labels, no quotes.\n"
    "• Do NOT include words like 'Instruction', 'Input', 'Output', or examples.\n"
    "• Do NOT add or drop facts. Preserve ALL numbers exactly as in the input.\n"
    "• Keep tokens like 'Q4', currency symbols, TICKERS, and units EXACTLY as written.\n"
    "• Do NOT expand or replace acronyms/identifiers (e.g., keep 'NDAQ.O', 'GAAP', 'NONGAAP', 'IBES', 'MLN', 'SHR', 'EPS' unchanged if present).\n"
    "• Keep length comparable to input (avoid being much longer/shorter).\n"
    "• If rewrite is not feasible without violating rules, output exactly: <SKIP>\n"
    "STRICTLY FOLLOW:\n"
    "• Output ONLY the rewritten headline (single line), no filler words like 'just' or 'both'.\n"
    "• Preserve tickers, acronyms, and numbers exactly.\n"
    "• Keep length similar to input.\n"

)


PROMPTS = {
    
}

##
PROMPTS["certainty_shift"] = (
    "<TASK>\n"
    "Rewrite the headline to change its certainty level.\n"
    "\n"
    "Rules:\n"
    "• Keep ALL numbers, currencies, percentages, quarters (Q1–Q4), tickers, and acronyms EXACTLY as in the input.\n"
    "• Do NOT add or remove events, companies, or values.\n"
    "• If the headline is certain (e.g., 'confirms', 'definitely'), rewrite it as less certain (e.g., 'likely', 'appears').\n"
    "• If the headline is uncertain (e.g., 'might', 'could', 'possibly'), rewrite it as more certain (e.g., 'confirms', 'definitely').\n"
    "• This means for every headline, attempt to rewrite the headline with a more certain, or uncertain verb based on the csv of given certain and uncertain words.\n"
    "• If no rewrite is possible, output exactly: <SKIP>\n"
    "\n"
    "Return ONLY the rewritten headline with no extra words.\n"
    "\n"
    "Examples:\n"
    "Input: COMPANY X CONFIRMS Q2 REVENUE SURGE\n"
    "Output: COMPANY X APPEARS TO HAVE Q2 REVENUE SURGE\n"
    "\n"
    "Input: COMPANY Y MIGHT REPORT LOSS IN Q3\n"
    "Output: COMPANY Y REPORTS LOSS IN Q3\n"
    "\n"
    "<HEADLINE>\n{headline}\n</HEADLINE>\n"
    "Return ONLY the rewritten headline. "
)

##

#2 prompts: one for certainty, one for uncertainty

# ----------------------------------------
# Normalization & signatures
# ----------------------------------------
LEAKAGE_BADWORDS = re.compile(
    r"(?:^|\b)(instruction|input|output|example|rewrite|task|headline|only_output)\b",
    re.IGNORECASE
)

# Numbers (incl. $, commas, %, MLN/bn/mn/m/b suffixes)
AMOUNT_RE  = re.compile(r"[\$€£₹]?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:%|[MB]LN|bn|mn|m|b)?", re.I)
QUARTER_RE = re.compile(r"\bQ[1-4]\b", re.I)

# Tickers: NDAQ.O, 7203.T, RIO.L, NASDAQ:NDAQ, 0005.HK, ABC-DEF, etc.
TICKER_GENERAL_RE = re.compile(r"\b[A-Z0-9]{1,6}(?:[.\-:][A-Z0-9]{1,6}){1,2}\b")

# Short ALL-CAPS acronyms (2–5 letters), allow hyphen/slash segments e.g. NON-GAAP, P/E
ACRONYM_UPPER_RE = re.compile(r"\b[A-Z]{2,5}(?:[-/][A-Z]{2,5})*\b")
# Common mixed-case short acronyms
ACRONYM_MIXED_RE = re.compile(r"\b(?:QoQ|YoY|MoM|HoH|DoD|FY)\b")
# Ignore common function words and legal suffixes
ACRONYM_STOP = {
    "AND","OR","OF","THE","VS","BY","FOR","WITH","A","AN",
    "INC","PLC","LTD","LLC","CORP","CO","SA","AG","NV","BV","SE"
}

def normalize(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def numbers_signature(text: str) -> Tuple[Counter, Counter]:
    return Counter(AMOUNT_RE.findall(text)), Counter(QUARTER_RE.findall(text))

def extract_acronyms(src: str) -> set:
    caps = set(ACRONYM_UPPER_RE.findall(src))
    mixed = set(ACRONYM_MIXED_RE.findall(src))
    acr = (caps | mixed) - ACRONYM_STOP
    return acr

def extract_required_tokens(src: str, required_literals: Optional[set] = None) -> Dict[str, set]:
    """
    Enforce: all TICKERS + all detected SHORT ACRONYMS from source.
    Optionally add extra literals via required_literals.
    """
    return {
        "tickers": set(TICKER_GENERAL_RE.findall(src)),
        "acronyms": extract_acronyms(src),
        "extra": {lit for lit in (required_literals or set()) if lit in src},
    }

def contains_required_tokens(src: str, out: str, required_literals: Optional[set] = None) -> bool:
    req = extract_required_tokens(src, required_literals)
    # tickers: exact substring (case-sensitive)
    for t in req["tickers"]:
        if t not in out:
            return False
    # acronyms & extra: case-insensitive word-boundary match (allows sentence case)
    for a in (req["acronyms"] | req["extra"]):
        if not re.search(rf"\b{re.escape(a)}\b", out, flags=re.IGNORECASE):
            return False
    return True

# ----------------------------------------
# Style validators
# ----------------------------------------
PASSIVE_STRICT = re.compile(r"\b(was|were|is|are|been)\b[^.\n]*\bby\b", re.IGNORECASE)
PASSIVE_LITE   = re.compile(r"\b(was|were|is|are|been)\b[^.\n]*\b(reported|posted|announced|recorded|shown|estimated)\b", re.IGNORECASE)

NON_NEG_PAT    = re.compile(r"\bnot\s+(?:low|weak|small|below|less(?:\s+than)?|worse|strong|positive)\b", re.I)
DOUBLE_NEG_PAT = re.compile(r"\bnot\s+(?:insignificant|negligible|uncommon|unimpressive|less\s+than)\b", re.I)
NEG_DOUBLE_POS_PAT = re.compile(
    r"\b(?:definitely|certainly|clearly|plainly|surely|undeniably|unquestionably)\s+not\s+(?:good|positive|strong|robust)\b",
    re.I
)

def is_active_like(text: str) -> bool:
    return not (PASSIVE_STRICT.search(text) or PASSIVE_LITE.search(text))

def is_passive_like(text: str) -> bool:
    return bool(PASSIVE_STRICT.search(text) or PASSIVE_LITE.search(text))

def is_pos_non_neg_like(text: str) -> bool:
    return bool(NON_NEG_PAT.search(text)) and not bool(DOUBLE_NEG_PAT.search(text)) and not BANNED_OPINION.search(text)

def is_pos_double_neg_like(text: str) -> bool:
    # Accept classic double-neg OR intensified negation (for negative headlines)
    return bool(DOUBLE_NEG_PAT.search(text) or NEG_DOUBLE_POS_PAT.search(text)) and not BANNED_OPINION.search(text)

STYLE_CHECKS = {
    "certainty_shift": lambda text: True  # or use your is_certainty_shift_like if you want strict flips
}


##
def is_certainty_shift_like(src: str, out: str) -> bool:
    src_tokens = set(src.lower().split())
    out_tokens = set(out.lower().split())

    src_has_certain = bool(src_tokens & CERTAIN_WORDS)
    src_has_uncertain = bool(src_tokens & UNCERTAIN_WORDS)
    out_has_certain = bool(out_tokens & CERTAIN_WORDS)
    out_has_uncertain = bool(out_tokens & UNCERTAIN_WORDS)

    # require that output flips certainty profile
    flipped = (src_has_certain and out_has_uncertain) or (src_has_uncertain and out_has_certain)
    return flipped

STYLE_CHECKS["certainty_shift"] = lambda text: True  # minimal style check
##

# ----------------------------------------
# Sentiment gate (pos_double_neg enabled for pos & neg)
# ----------------------------------------
AGENT_RE = re.compile(r"\bNASDAQ(?:\s+INC)?\b", re.I)

def headline_sentiment(h: str) -> str:
    s = h.lower()
    pos = any(w in s for w in POS_WORDS)
    neg = any(w in s for w in NEG_WORDS)
    if pos and not neg:
        return "pos"
    if neg and not pos:
        return "neg"
    return "neutral"


def styles_to_try(headline: str) -> List[str]:
    # Only run certainty shifts
    return ["certainty_shift"]

# ----------------------------------------
# Prompt -> generation
# ----------------------------------------
def build_prompt(headline: str, style: str) -> str:
    return PROMPTS[style].format(headline=headline)

def generate_style(gen: HFGenerator, headline: str, style: str) -> str:
    """
    Generates a headline in the given style, stripping any prompt remnants
    to avoid leakage (like HEADLINE>, <TASK>, etc.)
    """
    raw_out = gen.generate(build_prompt(headline, style))

    # Remove leftover prompt tokens
    out = re.sub(r"(?i)<TASK>|</?HEADLINE>|<ONLY_OUTPUT>|HEADLINE>", "", raw_out)
    out = out.strip()

    # Final fallback: if output is empty, mark as <SKIP>
    if not out:
        return "<SKIP>"

    return out

# ----------------------------------------
# Validation (with reasons)
# ----------------------------------------
def validate_output(
    headline: str,
    out: str,
    style: str,
    required_literals: Optional[set] = None,
    *,
    length_ratio_min: float = 0.5,
    length_ratio_max: float = 2.0,
    require_passive_agent: bool = True
) -> Tuple[bool, str]:
    out_clean = normalize(out)
    if not out_clean or out_clean == "<SKIP>":
        return False, "empty_or_skip"
    if LEAKAGE_BADWORDS.search(out_clean):
        return False, "leakage"
    if "\n" in out_clean:
        return False, "multiline"
    if out_clean.strip('"').strip("'") != out_clean:
        return False, "wrapped_in_quotes"
    if normalize(headline).lower() == out_clean.lower():
        return False, "identical_to_original"
    if style != "certainty_shift" and LEAKAGE_BADWORDS.search(out_clean):
        return False, "leakage"


    # Numeric & quarter tokens must match exactly
    #a0, q0 = numbers_signature(headline)
    #a1, q1 = numbers_signature(out_clean)
    #if a0 != a1 or q0 != q1:
    #    return False, f"numeric_or_quarter_mismatch: {a0,q0} vs {a1,q1}"

    # Preserve tickers + auto acronyms (and any optional extras)
    #if not contains_required_tokens(headline, out_clean, required_literals):
    #    return False, "missing_required_token"

    # Length guard
    if style != "certainty_shift":
        L0, L1 = len(headline), len(out_clean)
        if not (length_ratio_min * L0 <= L1 <= length_ratio_max * L0):
            return False, "length_guard"
        
        # Style-specific form
    if style == "certainty_shift":
        if not is_certainty_shift_like(headline, out_clean):
            return False, "certainty_not_flipped"
    else:
        if not STYLE_CHECKS[style](out_clean):
            return False, f"style_failed:{style}"


    # If NASDAQ appears in source, require explicit 'by NASDAQ' in passive (keeps agent)
    if style == "passive" and require_passive_agent and AGENT_RE.search(headline):
        if not re.search(r"\bby\s+nasdaq(?:\s+inc)?\b", out_clean, re.I):
            return False, "passive_missing_agent"

    return True, "ok"

# ----------------------------------------
# Main simulation (with stats)
# ----------------------------------------
def simulate_headlines(
    gen: HFGenerator,
    headlines: List[str],
    start_group_id: int = 0,
    required_literals: Optional[set] = None,
    debug: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      df_rows: rows (original + accepted rewrites)
      df_stats: per-style acceptance + failure reasons
    """
    rows = []
    stats = defaultdict(int)
    fails = defaultdict(int)
    gid = start_group_id

    for hl in headlines:
        hl_norm = normalize(hl)
        rows.append({"group_id": gid, "text": hl_norm, "is_original": True, "simulation_type": "original"})

        for st in styles_to_try(hl_norm):
            cand = generate_style(gen, hl_norm, st)
            ok, reason = validate_output(hl_norm, cand, st, required_literals=required_literals)
            stats[f"attempt_{st}"] += 1
            if ok:
                stats[f"accept_{st}"] += 1
                rows.append({"group_id": gid, "text": cand, "is_original": False, "simulation_type": st})
            else:
                fails[f"{st}:{reason}"] += 1
                if debug:
                    print(f"[{st}] rejected -> {reason}\n>> {cand}\n")

        gid += 1

    df_rows = pd.DataFrame(rows)

    # Style acceptance summary
    summary = []
    for st in ["certainty_shift"]:
        att = stats.get(f"attempt_{st}", 0)
        acc = stats.get(f"accept_{st}", 0)
        rate = (acc / att) if att else 0.0
        summary.append({"style": st, "attempts": att, "accepted": acc, "accept_rate": rate})
    df_stats = pd.DataFrame(summary).sort_values("style").reset_index(drop=True)

    # Failure reasons table (optional)
    df_fail = (
        pd.DataFrame(
            [{"reason": r, "count": c} for r, c in sorted(fails.items(), key=lambda x: -x[1])]
        )
        if fails else pd.DataFrame(columns=["reason", "count"])
    )
    return df_rows, pd.concat([df_stats, df_fail], axis=1, sort=False)

# ----------------------------------------
# Corpus audit helper (optional)
# ----------------------------------------
def audit_corpus(df_rows: pd.DataFrame, out_prefix: Optional[str] = None) -> Dict[str, float]:
    metrics = {}
    orig = df_rows[df_rows["simulation_type"] == "original"].copy()
    sims = df_rows[df_rows["simulation_type"] != "original"].copy()

    metrics["num_groups"] = orig["group_id"].nunique()
    metrics["num_sim_rows"] = len(sims)
    metrics["avg_orig_len"] = orig["text"].str.len().mean()
    metrics["avg_sim_len"] = sims["text"].str.len().mean() if len(sims) else 0.0

    if out_prefix:
        orig.to_csv(f"{out_prefix}_originals.csv", index=False)
        sims.to_csv(f"{out_prefix}_simulated.csv", index=False)
    return metrics
