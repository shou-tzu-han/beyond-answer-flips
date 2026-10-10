# WHY: Figure 2 (Appendix D): how the generation budget changes what the evaluation sees. Three panels:
#      (A) why the marker is missing, truncation (cap hit before ####) vs. EOS without the marker;
#      (B) legacy accuracy (unreadable scored wrong) vs. accuracy on the items scorable at every budget
#          >= 200 (the shared set; no selection effect); (C) raw answer disagreement on perturbed pairs.
# PROCESS: read data/budget_regen/regen_<model>_b<budget>.jsonl, extract the last number after ####
#          (marker-only, as in the sweep), compute the three quantities per model and budget, plot.
# RESULT: figures/fig_budget_sweep.pdf and .png. Shared-set sizes are printed (paper: 283/992/360).
import json, re, glob
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
HASH = re.compile(r"####[\s\$*]*(-?\d[\d,]*\.?\d*)")
def norm(a):
    if a is None: return None
    t = str(a).replace(",", "").replace("$", "").strip().strip(".")
    try:
        v = float(t); return str(int(v)) if v.is_integer() else str(v)
    except (ValueError, TypeError): return t.strip() or None
def ext(text):
    m = HASH.findall(text or ""); return norm(m[-1]) if m else None

data = defaultdict(dict)
for f in sorted(glob.glob(str(ROOT / "data/budget_regen/regen_*_b*.jsonl"))):
    m = re.search(r"regen_(.+)_b(\d+)\.jsonl", f)
    data[m.group(1)][int(m.group(2))] = [json.loads(l) for l in open(f) if l.strip()]
SHORT = {"Qwen2.5-7B-Instruct": "Qwen", "Meta-Llama-3-8B-Instruct": "Llama", "Mistral-7B-Instruct-v0.2": "Mistral"}
COL = {"Qwen": "#1f77b4", "Llama": "#2ca02c", "Mistral": "#d62728"}

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for model, byb in data.items():
    s = SHORT.get(model, model); budgets = sorted(byb)
    gens = {b: [(r["original_generation"], r.get("original_finish_reason"), r["pair_id"], norm(r["gold_answer"])) for r in byb[b]] for b in budgets}
    trunc = [100 * sum(fr == "length" and "####" not in g for g, fr, _, _ in gens[b]) / len(gens[b]) for b in budgets]
    eos = [100 * sum(fr == "stop" and "####" not in g for g, fr, _, _ in gens[b]) / len(gens[b]) for b in budgets]
    legacy = [100 * sum(ext(g) == gold for g, _, _, gold in gens[b]) / len(gens[b]) for b in budgets]
    scor = {b: {pid for g, _, pid, _ in gens[b] if ext(g) is not None} for b in budgets}
    shared = set.intersection(*[scor[b] for b in budgets if b >= 200])
    acc_sh = [100 * sum(ext(g) == gold for g, _, pid, gold in gens[b] if pid in shared) / max(1, len(shared)) for b in budgets]
    F = []
    for b in budgets:
        pert = [r for r in byb[b] if r.get("perturbation_type") != "none"]
        F.append(100 * sum(str(ext(r["original_generation"])) != str(ext(r["perturbed_generation"])) for r in pert) / len(pert))
    print(f"{s}: shared-set n={len(shared)}")
    ax[0].plot(budgets, trunc, "-o", color=COL[s], label=f"{s} cap hit, no marker")
    ax[0].plot(budgets, eos, "--s", color=COL[s], label=f"{s} EOS, no marker")
    ax[1].plot(budgets, acc_sh, "-o", color=COL[s], label=f"{s} shared items (n={len(shared)})")
    ax[1].plot(budgets, legacy, "--s", color=COL[s], label=f"{s} legacy (unreadable = wrong)")
    ax[2].plot(budgets, F, "-o", color=COL[s], label=s)
for a, t in zip(ax, ["(A) Why the marker is missing", "(B) Accuracy on the same items", "(C) Raw answer disagreement F"]):
    a.set_title(t, loc="left", fontsize=10); a.set_xscale("log"); a.set_xticks([128, 200, 256, 512, 1024]); a.set_xticklabels([128, 200, 256, 512, 1024]); a.minorticks_off()
    a.set_xlabel("max_new_tokens"); a.grid(alpha=0.3); a.legend(fontsize=6)
ax[0].set_ylabel("% of generations"); ax[1].set_ylabel("accuracy (%)"); ax[2].set_ylabel("% of perturbed pairs")
fig.tight_layout()
fig.savefig(OUT / "fig_budget_sweep.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_budget_sweep.png", dpi=150, bbox_inches="tight")
print("wrote", OUT / "fig_budget_sweep.pdf")
