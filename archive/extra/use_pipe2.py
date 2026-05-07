from certainty_shift.extra.certainty_simulate_patched import HFGenerator, simulate_headlines

# Headlines to process
headlines = [
    "CMERITOR INC MTOR.N SAYS TERMS OF THE SALE WERE NOT DISCLOSED",
    "GENESEE WYOMING UPDATE ON EDITH RIVER DERAILMENT",
]

# Initialize generator
gen = HFGenerator("google/flan-t5-large")

# Only simulate certainty_shift style
def simulate_certainty_only(gen, headlines):
    from certainty_shift.extra.certainty_simulate_patched import build_prompt, generate_style, validate_output, normalize

    rows = []
    for gid, hl in enumerate(headlines):
        hl_norm = normalize(hl)
        rows.append({"group_id": gid, "text": hl_norm, "is_original": True, "simulation_type": "original"})

        # Only certainty_shift
        style = "certainty_shift"
        out = generate_style(gen, hl_norm, style)
        ok, reason = validate_output(hl_norm, out, style)
        if ok:
            rows.append({"group_id": gid, "text": out, "is_original": False, "simulation_type": style})
        else:
            print(f"[{style}] rejected -> {reason}\n>> {out}\n")
    return rows

# Run simulation
rows = simulate_certainty_only(gen, headlines)

# Convert to DataFrame and inspect
import pandas as pd
df_rows, df_stats = simulate_headlines(
    gen, 
    headlines, 
    debug=True, 
    only_styles=["certainty_shift"],   # only run certainty
    disable_filters=["leakage", "length_guard"]  # ignore other checks
)

print(df_rows)
