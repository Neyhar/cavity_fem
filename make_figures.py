"""Turn results/results.json into the convergence and resonance figures and the LaTeX table."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "../paper/figures")
out.mkdir(parents=True, exist_ok=True)
data = json.loads((res / "results.json").read_text())
plt.rcParams.update({"font.size": 10, "font.family": "serif"})

# Convergence
fig, ax = plt.subplots(figsize=(4.6, 3.4))
names = {"cube": "unit cube", "box": r"$2\times1\times1$ box", "l-shape": "L-shaped prism"}
marks = {"cube": "o", "box": "s", "l-shape": "^"}
for case in names:
    r = [x for x in data["runs"] if x["case"] == case]
    ax.loglog([x["h"] for x in r], [x["hcurl_pct"] for x in r], marker=marks[case],
              label=names[case], lw=1.2, ms=5, fillstyle="none")
h = np.array([min(x["h"] for x in data["runs"]), max(x["h"] for x in data["runs"])])
ax.loglog(h, 70*h, "k--", lw=0.8, label=r"slope 1 ($\propto h$)")
ax.set_xlabel("mesh size $h$")
ax.set_ylabel(r"relative $H(\mathrm{curl})$ error (%)")
ax.legend(frameon=False, fontsize=8)
ax.grid(True, which="both", lw=0.3, alpha=0.5)
fig.tight_layout()
fig.savefig(out / "convergence.pdf")

# Resonance sweep
if "sweep" in data:
    s = data["sweep"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for sig, norms in s["norms"].items():
        ax.semilogy(s["omegas"], norms, lw=1.1, label=rf"$\sigma={float(sig):g}$")
    ax.axvline(np.pi*np.sqrt(2), color="gray", lw=0.6, ls=":")
    ax.text(np.pi*np.sqrt(2)+0.04, ax.get_ylim()[1]*0.3, r"$\pi\sqrt{2}$", fontsize=8, color="gray")
    ax.axvline(np.pi*np.sqrt(3), color="gray", lw=0.6, ls=":")
    ax.text(np.pi*np.sqrt(3)+0.04, ax.get_ylim()[1]*0.3, r"$\pi\sqrt{3}$", fontsize=8, color="gray")
    ax.set_xlabel(r"frequency $\omega$")
    ax.set_ylabel(r"$\|E_h\|_{L^2(U)}$")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out / "resonance.pdf")

# Table
lines = []
for case in names:
    r = [x for x in data["runs"] if x["case"] == case]
    for i, x in enumerate(r):
        label = names[case].replace("$2\\times1\\times1$", "$2\\times1\\times1$") if i == 0 else ""
        rate = "--" if x["rate"] is None else f"{x['rate']:.3f}"
        lines.append(f"{label} & {x['m']} & {x['dofs']} & {x['field_pct']:.2f} & "
                     f"{x['curl_pct']:.2f} & {x['hcurl_pct']:.2f} & {rate}\\\\")
    lines.append("\\addlinespace")
head = ("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nCavity & $m$ & Unknowns & $L^2$ (\\%) & curl (\\%) & $X$ norm (\\%) & Rate\\\\\n\\midrule\n")
(out / "table.tex").write_text(head + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
print("figures written to", out)
