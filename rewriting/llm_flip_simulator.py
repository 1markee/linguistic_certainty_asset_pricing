import random
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM


# === Load certainty dictionary ===
LEXICON_CSV = Path(__file__).resolve().parent.parent / "data" / "lexicons" / "short_certainty_list1.csv"
df = pd.read_csv(LEXICON_CSV)
CERTAIN_WORDS = df[df["label"] == "certain"]["word"].str.lower().tolist()
UNCERTAIN_WORDS = df[df["label"] == "uncertain"]["word"].str.lower().tolist()

# --- Cleaning helper ---
def clean_model_output(text: str) -> str:
    """Strip unwanted prefixes like 'Output:', 'Rewritten:', etc."""
    return re.sub(r'^(Output:|Rewritten:|Result:)\s*', '', text.strip(), flags=re.IGNORECASE)

# --- Certainty shift validator ---
def has_words(text: str, words: List[str]) -> bool:
    t = text.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", t) for w in words)

def is_certainty_shift_like(src: str, out: str) -> bool:
    src_certain, src_uncertain = has_words(src, CERTAIN_WORDS), has_words(src, UNCERTAIN_WORDS)
    out_certain, out_uncertain = has_words(out, CERTAIN_WORDS), has_words(out, UNCERTAIN_WORDS)
    return (src_certain and out_uncertain) or (src_uncertain and out_certain)

# --- HF generator wrapper ---
class HFGenerator:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
            self.is_seq2seq = True
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
            self.is_seq2seq = False

    def generate_one(self, prompt: str, max_new_tokens: int = 64) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_p=0.9,
            do_sample=True
        )
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return clean_model_output(text)
    



# --- Simulation pipeline ---
PROMPT_TEMPLATE = (
    "Rewrite the headline with the same facts but flip certainty words:\n"
    " - If it has a certain word (e.g., raises, announces, confirms, reports), rewrite with uncertainty "
    "   this can include inserting words like 'may', 'expected to', 'likely to', 'plans to'.\n"
    " - If it has an uncertain word (e.g., may, could, expected), rewrite with certainty "
    "   using words like  'announces', 'reports', 'appoints'.\n"
    "Guidelines:\n"
    " - Integrate the change directly into the sentence (e.g., 'raises' → 'may raise'), never add words at the end.\n"
    " - Keep the headline concise, fluent, and professional.\n"
    " - Do not change numbers, company names, or tickers.\n"
    " - Always change at least one certainty-related word.\n\n"
    " - Do not change 'will' or 'has' with certainty changes.\n"
    "Headline: {src}\nRewritten:"
)




def simulate_headlines(
    gen: HFGenerator,
    headlines: List[str],
    styles: List[str] = ["certainty_shift"],
    debug: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    rows = []
    for h in headlines:
        for style in styles:
            # First attempt with main prompt
            prompt = PROMPT_TEMPLATE.format(src=h)
            out = gen.generate_one(prompt)

            # Validate certainty shift
            valid = is_certainty_shift_like(h, out)

            # Retry with stricter repair prompt if invalid
            if not valid:
                repair_prompt = (
                    "Rewrite this headline again. It MUST flip certainty words "
                    "and remain grammatical.\n\n"
                    f"Original: {h}\nRewritten:"
                )
                out = gen.generate_one(repair_prompt)
                valid = is_certainty_shift_like(h, out)

            # If still invalid, fallback deterministic swap
            if not valid:
                out = force_certainty_swap(h)
                valid = is_certainty_shift_like(h, out)

            rows.append({
                "src": h,
                "rewritten": out,
                "simulation_type": style,
                "valid": valid
            })

            if debug:
                print(f"\n[{style.upper()}]\nSRC: {h}\nOUT: {out}\nVALID: {valid}")

    df = pd.DataFrame(rows)
    stats = df.groupby("simulation_type")["valid"].mean().reset_index(name="valid_rate")
    return df, stats


def force_certainty_swap(headline: str) -> str:
    words = headline.split()
    for i, w in enumerate(words):
        lw = w.lower()
        if lw in CERTAIN_WORDS:
            return headline.replace(w, "may " + w.lower().rstrip("s"))  # e.g., "raises" → "may raise"
        if lw in UNCERTAIN_WORDS:
            return headline.replace(w, w.replace("may", "raises").replace("could", "confirms"))
    # fallback if nothing matches
    return headline + " (uncertain)"




