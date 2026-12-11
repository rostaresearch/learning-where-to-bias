"""
Plot side-by-side learning curves for the MLP baseline and the TransformerAgent.

Usage:
  python compare_runs.py --runs results/mlp_run1 results/transformer_run1 [results/...]
"""
import argparse, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_log(path):
    rows = list(csv.DictReader(open(os.path.join(path, "log.csv"))))
    ep = np.array([int(r["episode"]) for r in rows])
    rw = np.array([float(r["reward"])     for r in rows])
    rc = np.array([int(r["reached"])      for r in rows])
    fd = np.array([float(r["final_d"])    for r in rows])
    T  = np.array([int(r["T"])            for r in rows])
    return ep, rw, rc, fd, T


def rolling(x, w):
    if len(x) < w:
        return np.full_like(x, np.nan, dtype=float)
    out = np.convolve(x.astype(float), np.ones(w) / w, mode="valid")
    pad = np.full(w - 1, np.nan)
    return np.concatenate([pad, out])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", default="compare.png")
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for i, run in enumerate(args.runs):
        ep, rw, rc, fd, T = load_log(run)
        label = os.path.basename(run)
        c = colors[i % len(colors)]
        axes[0, 0].plot(ep, rw, alpha=0.3, color=c)
        axes[0, 0].plot(ep, rolling(rw, args.window), color=c, label=label, lw=2)
        axes[0, 1].plot(ep, rolling(rc, args.window), color=c, label=label, lw=2)
        axes[1, 0].plot(ep, rolling(fd, args.window), color=c, label=label, lw=2)
        axes[1, 1].plot(ep, rolling(T,  args.window), color=c, label=label, lw=2)

    axes[0, 0].set_title("Episode reward (raw + rolling)")
    axes[0, 0].set_xlabel("Episode"); axes[0, 0].set_ylabel("Reward")
    axes[0, 0].grid(alpha=0.3); axes[0, 0].legend()

    axes[0, 1].set_title(f"Success rate (rolling, window={args.window})")
    axes[0, 1].set_xlabel("Episode"); axes[0, 1].set_ylabel("Fraction reaching target")
    axes[0, 1].set_ylim(-0.05, 1.05); axes[0, 1].grid(alpha=0.3); axes[0, 1].legend()

    axes[1, 0].set_title(f"Final distance to target (rolling, window={args.window})")
    axes[1, 0].set_xlabel("Episode"); axes[1, 0].set_ylabel("Distance (nm)")
    axes[1, 0].grid(alpha=0.3); axes[1, 0].legend()

    axes[1, 1].set_title(f"Episode length (rolling)")
    axes[1, 1].set_xlabel("Episode"); axes[1, 1].set_ylabel("Actions per episode")
    axes[1, 1].grid(alpha=0.3); axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
