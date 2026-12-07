"""Turn results/results.json into the convergence and resonance figures and the LaTeX table."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "../paper/figures")
out.mkdir(parents=True, exist_ok=True)
data = json.loads((res / "results.json").read_text())
plt.rcParams.update({"font.size": 10, "font.family": "serif"})


def h_ticks(ax, ticks):
    """Plain decimal tick labels on a log mesh-size axis."""
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def save(fig, name):
    """PDF for the paper, PNG for viewing on GitHub."""
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)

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
h_ticks(ax, [0.05, 0.1, 0.2, 0.4])
ax.set_ylabel(r"relative $H(\mathrm{curl})$ error (%)")
ax.legend(frameon=False, fontsize=8)
ax.grid(True, which="both", lw=0.3, alpha=0.5)
fig.tight_layout()
save(fig, "convergence")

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
    save(fig, "resonance")

# Cavity, sigma = 0 (from sigma_zero.py)
sz_path = res / "sigma_zero.json"
if sz_path.exists():
    sz = json.loads(sz_path.read_text())
    exact = np.array(sz["exact"])

    # discrete resonances converge to the exact ones
    ms = sorted(int(m) for m in sz["discrete"])
    hs = np.sqrt(3) / np.array(ms)
    errs = [sz["discrete"][str(m)]["max_rel_err"] for m in ms]
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.loglog(hs, errs, "o-", lw=1.2, ms=5, fillstyle="none",
              label="largest relative error, 5 lowest resonances")
    ax.loglog(hs, errs[0] * (hs / hs[0])**2, "k--", lw=0.8, label=r"slope 2 ($\propto h^2$)")
    ax.set_xlabel("mesh size $h$")
    h_ticks(ax, [0.1, 0.2, 0.4])
    ax.set_ylabel(r"relative error in $\omega^2$")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "sigma0_eigenvalues")

    # blow-up near the first discrete resonance
    ap = sz["approach"]
    d = np.array([x["delta"] for x in ap])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.loglog(d, [x["norm"] for x in ap], "o-", lw=1.2, ms=5, fillstyle="none",
              label=r"$\|E_h\|_{L^2}$, $\sigma=0$")
    ax.loglog(d, [x["smin"] for x in ap], "s-", lw=1.2, ms=5, fillstyle="none",
              label=r"smallest $|\mathrm{eig}|$ of $C-\omega^2M$")
    for x in sz["with_conductivity"]:
        ax.axhline(x["norm"], color="gray", lw=0.6, ls=":")
        ax.text(d.min()*1.1, x["norm"]*1.15, rf"$\sigma={x['sigma']:g}$ at resonance",
                fontsize=7, color="gray")
    ax.set_xlabel(r"distance to resonance $\omega-\omega_{\rm res}$")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, "sigma0_blowup")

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
