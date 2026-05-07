# use_pipe.py
from certainty_shift.extra.certainty_simulate_patched import HFGenerator, simulate_headlines

# --- Example headlines ---
headlines = [
    "CMERITOR INC MTOR.N SAYS TERMS OF THE SALE WERE NOT DISCLOSED",
    "GENESEE WYOMING UPDATE ON EDITH RIVER DERAILMENT",
]

# --- Initialize generator ---
gen = HFGenerator("facebook/bart-large-cnn")  # or "t5-large"

# --- Run simulation ---
df_rows, df_stats = simulate_headlines(gen, headlines, debug=True)

# --- Inspect results ---
print("\n--- Rewrites ---")
print(df_rows)

print("\n--- Stats ---")
print(df_stats)
