"""
Figure 11 — the composite-CV degeneracy that explains protein_trajs.npz.

CV1 = |r_P - r_Mg|         start 3.32 -> target 12.0 A   => w1 = -1
CV2 = Arg789:NH1-Glu63:OE2 start 9.41 -> target  7.5 A   => w2 = +1

  template_linear   s = (12 - cv1) + (cv2 - 7.5)          <- both terms live
  threshold_clipped s = max(0, 12-cv1) + max(0, 7.5-cv2)  <- CV2 term dead at start

A single Gaussian is deposited on the scalar s (ACTION_DIM=3 = amp/sigma/offset),
so the bias is 1-D along a FIXED direction in (CV1, CV2) space -- never independent
per-CV. Under template_linear the two terms trade off 1:1, so the policy can lower s
by collapsing the cheap salt bridge instead of paying ~40-60 kJ/mol to break Mg-Pi
coordination. It does exactly that.

Usage:  PYTHONPATH=src python src/analyze_cv_hacking.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
FIGDIR = os.path.join(ROOT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

S1, T1 = 3.3213197678031543, 12.0    # CV1 start/target
S2, T2 = 9.409952, 7.5               # CV2 start/target
W1, W2 = -np.sign(T1 - S1), -np.sign(T2 - S2)   # -1, +1
DT = 40 * 0.002


def s_linear(c1, c2):
    return W1 * (c1 - T1) + W2 * (c2 - T2)


def s_clipped(c1, c2):
    return np.maximum(0.0, T1 - c1) + np.maximum(0.0, T2 - c2)


def load(fn):
    return list(np.load(os.path.join(ROOT, fn), allow_pickle=True)["trajs"])


def main():
    raw = load("protein_trajs.npz")            # template_linear
    clip = load("protein_trajs_clipped.npz")   # threshold_clipped

    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.28)

    # ---- (a) the composite landscape, template_linear ----
    ax = fig.add_subplot(gs[0, 0])
    c1 = np.linspace(3, 13, 220); c2 = np.linspace(3, 11, 220)
    C1, C2 = np.meshgrid(c1, c2)
    Z = s_linear(C1, C2)
    cf = ax.contourf(C1, C2, Z, levels=30, cmap="RdYlBu_r")
    plt.colorbar(cf, ax=ax, label="composite $s$", pad=0.01)
    ax.contour(C1, C2, Z, levels=[0], colors="k", linewidths=2)
    for t in raw:
        if t["policy"] != "hand":
            continue
        ax.plot(t["cv"], t["feat"], lw=1.4, color="k", alpha=0.9)
        ax.plot(t["cv"][0], t["feat"][0], "o", color="w", mec="k", ms=8, zorder=5)
        ax.annotate("", xy=(t["cv"][-1], t["feat"][-1]), xytext=(t["cv"][0], t["feat"][0]),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
    ax.plot(T1, T2, "*", color="#f1c40f", mec="k", ms=20, zorder=6)
    ax.annotate("TARGET", (T1, T2), xytext=(-46, 10), textcoords="offset points",
                fontweight="bold", fontsize=8)
    ax.set_xlabel("CV1 = Mg-P ($\\AA$)"); ax.set_ylabel("CV2 = Arg789-Glu63 ($\\AA$)")
    ax.set_title("(a) template_linear landscape\nPolicy slides DOWN in CV2, not right in CV1")

    # ---- (b) the composite landscape, threshold_clipped ----
    ax = fig.add_subplot(gs[0, 1])
    Z = s_clipped(C1, C2)
    cf = ax.contourf(C1, C2, Z, levels=30, cmap="RdYlBu_r")
    plt.colorbar(cf, ax=ax, label="composite $s$", pad=0.01)
    ax.axhline(T2, color="k", ls="--", lw=1.4)
    ax.annotate("CV2 term is CLIPPED to 0 above 7.5 $\\AA$\n"
                "-> gradient is flat in CV2 -> pure CV1 bias",
                (3.2, 9.9), fontsize=7.5, fontweight="bold")
    for t in clip:
        if t["policy"] != "hand":
            continue
        ax.plot(t["cv"], t["feat"], lw=1.4, color="k", alpha=0.9)
        ax.plot(t["cv"][0], t["feat"][0], "o", color="w", mec="k", ms=8, zorder=5)
        ax.annotate("", xy=(t["cv"][-1], t["feat"][-1]), xytext=(t["cv"][0], t["feat"][0]),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
    ax.plot(T1, T2, "*", color="#f1c40f", mec="k", ms=20, zorder=6)
    ax.set_xlabel("CV1 = Mg-P ($\\AA$)"); ax.set_ylabel("CV2 ($\\AA$)")
    ax.set_title("(b) threshold_clipped landscape\nPolicy moves RIGHT in CV1 — Pi actually unbinds")

    # ---- (c) displacement bar ----
    ax = fig.add_subplot(gs[0, 2])
    lab, d1, d2 = [], [], []
    for nm, ts in [("template\nlinear", raw), ("threshold\nclipped", clip)]:
        for t in ts:
            if t["policy"] != "hand":
                continue
            lab.append(nm)
            d1.append(t["cv"][-1] - t["cv"][0])
            d2.append(t["feat"][-1] - t["feat"][0])
    x = np.arange(len(lab)); w = 0.38
    ax.bar(x - w / 2, d1, w, color="#c0392b", label="$\\Delta$CV1 (Mg-P)")
    ax.bar(x + w / 2, d2, w, color="#2471a3", label="$\\Delta$CV2 (salt bridge)")
    ax.axhline(0, color="k", lw=1)
    for i, (a, b) in enumerate(zip(d1, d2)):
        ax.annotate(f"{a:+.2f}", (i - w / 2, a), ha="center",
                    va="bottom" if a > 0 else "top", fontsize=7.5)
        ax.annotate(f"{b:+.2f}", (i + w / 2, b), ha="center",
                    va="bottom" if b > 0 else "top", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylabel("displacement ($\\AA$)")
    ax.set_title("(c) Where did the bias energy go?")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.25, axis="y")

    # ---- (d) CV1 & CV2 vs time, template_linear ----
    for col, (nm, ts) in enumerate([("template_linear", raw), ("threshold_clipped", clip)]):
        ax = fig.add_subplot(gs[1, col])
        for t in ts:
            if t["policy"] != "hand":
                continue
            ti = np.arange(len(t["cv"])) * DT
            ax.plot(ti, t["cv"], color="#c0392b", lw=1.2)
            ax.plot(ti, t["feat"], color="#2471a3", lw=1.2)
        ax.axhline(T1, color="#c0392b", ls="--", lw=1.2)
        ax.axhline(T2, color="#2471a3", ls="--", lw=1.2)
        ax.annotate("CV1 target 12.0", (0.5, T1 + 0.25), color="#c0392b", fontsize=7)
        ax.annotate("CV2 target 7.5", (0.5, T2 - 0.75), color="#2471a3", fontsize=7)
        ax.set_ylim(2, 13.5)
        ax.set_xlabel("time (ps)"); ax.set_ylabel("distance ($\\AA$)")
        ax.set_title(f"(d{col+1}) {nm}\n"
                     + ("CV2 collapses, CV1 frozen" if col == 0
                        else "CV1 rises, CV2 ~unchanged"))
        ax.grid(alpha=0.25)

    # ---- (f) diagnosis ----
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lines = [
        ("DIAGNOSIS: COMPOSITE-CV DEGENERACY", "bold"),
        ("", ""),
        ("s = w1(cv1-T1) + w2(cv2-T2)", ""),
        ("w1 = -1   w2 = +1", ""),
        ("", ""),
        ("The two terms trade off 1:1.", "red"),
        ("Lowering s by 1 A costs either:", ""),
        ("  * +1 A on CV1  -> must break Mg-Pi", "red"),
        ("    coordination (~40-60 kJ/mol)", "red"),
        ("  * -1 A on CV2  -> just squeeze a", "red"),
        ("    salt bridge (~few kJ/mol)", "red"),
        ("", ""),
        ("The policy takes the cheap route.", "red"),
        ("It is not a bug in the policy --", ""),
        ("the policy is CORRECT. The CV is", "red"),
        ("degenerate.", "red"),
        ("", ""),
        ("threshold_clipped only 'works'", "bold"),
        ("because cv2=9.41 > T2=7.5 at t=0,", ""),
        ("so max(0, 7.5-cv2) = 0 and the", ""),
        ("CV2 term is DEAD. It is a 1-D CV1", "red"),
        ("bias wearing a 2-CV costume.", "red"),
    ]
    y = 0.99
    for s, st in lines:
        ax.text(0, y, s, fontsize=7.6, va="top", family="monospace",
                fontweight="bold" if st == "bold" else "normal",
                color="#c0392b" if st == "red" else "#2c3e50")
        y -= 0.0455
    ax.set_title("(f) Why panel (a) fails")

    fig.suptitle("Figure 11 — The two-feature composite CV is degenerate: the policy "
                 "collapses a salt bridge instead of unbinding the phosphate",
                 fontweight="bold", y=0.995)
    out = os.path.join(FIGDIR, "fig11_cv_hacking.png")
    fig.savefig(out); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
