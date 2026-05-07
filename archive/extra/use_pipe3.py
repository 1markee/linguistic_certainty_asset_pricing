from certainty_shift.extra.certainty_simulate_patched import HFGenerator, simulate_headlines

import re

def clean_model_output(text: str) -> str:
    """Strip unwanted prefixes like 'Output:', 'Rewritten:', etc."""
    return re.sub(r'^(Output:|Rewritten:|Result:)\s*', '', text.strip(), flags=re.IGNORECASE)


headlines = [
    "REGENERON ANNOUNCES SETTLEMENT OF PATENT LITIGATION WITH GENENTECH FOR U.S. OPHTHALMIC SALES OF EYLEA (AFLIBERCEPT) INJECTION",
    "CATERPILLARCO AND GOVERNMENTAL LEADERS FROM WUXI SIGNED AGREEMENT TO EXPAND CO'S MULTIFUNCTIONAL RD CENTER IN WUXI, CHINA"
]

# Initialize model
gen = HFGenerator("google/flan-t5-large")  # or any seq2seq/causal model

# Run simulation
df_rows, df_stats = simulate_headlines(gen, headlines, debug=True)

# Filter to only certainty shifts
df_certainty = df_rows[df_rows["simulation_type"] == "certainty_shift"].reset_index(drop=True)

print("\n--- Certainty Rewrites ---")
print(df_certainty)
