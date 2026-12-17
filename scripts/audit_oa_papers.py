import json
import os
import urllib.request

with open("data/openalex_candidates.json", "r", encoding="utf-8") as f:
    papers = json.load(f)

EXCLUDE = [
    "pedicle screw", "biopharmaceutical", "bologna biomechanical",
    "trauma devices", "korean society", "bioactive materials"
]

tier1 = []
tier2 = []
for p in papers:
    t = p["title"].lower()
    j = (p["journal"] or "").lower()
    if any(ek in t or ek in j for ek in EXCLUDE):
        continue
    # Tier 1: specifically mentions FDA + (blood pump OR pump) OR hemolysis modeling comparison on centrifugal blood pump
    is_pump = "blood pump" in t or "centrifugal" in t
    is_fda_hem = ("fda" in t and ("hemolysis" in t or "interlaboratory" in t or "benchmark" in t)) or (
        is_pump and ("hemolysis" in t or "turbulence" in t or "stochastic" in t or "probabilistic" in t or "power-law" in t or "power law" in t or "large-eddy" in t or "large eddy" in t)
    )
    if is_pump and ("fda" in t or "hemolysis" in t or "turbulence" in t):
        tier1.append(p)
    elif "nozzle" in t or "v&v" in t or "credibility" in t or "hemolysis" in t:
        tier2.append(p)

print(f"=== TIER 1: Direct Blood Pump CFD / Hemolysis / UQ Papers ({len(tier1)}) ===")
for i, p in enumerate(tier1, 1):
    print(f"{i:2d}. [{p['year']}] {p['title']}")
    print(f"    Journal: {p['journal']} | DOI: {p['doi']} | OA: {p['oa_url'] or 'NO (Paywalled)'}")

print(f"\n=== TIER 2: FDA Nozzle / V&V40 / Hemolysis Theory ({len(tier2)}) ===")
for i, p in enumerate(tier2, 1):
    print(f"{i:2d}. [{p['year']}] {p['title']} | DOI: {p['doi']} | OA: {'YES' if p['oa_url'] else 'NO'}")
