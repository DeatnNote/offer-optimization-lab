"""Figures -> results/policy_value.png, results/margin_curves.png, results/ope_vs_truth.png"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
INK, MUTED, A, B, G = "#1c1c1a", "#62625c", "#2f6fdb", "#c2412d", "#1f8a4c"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    d = json.loads((RES / "study.json").read_text())
    s2 = d["stage2_on_site"]
    base = s2["value_per_1k"]["no_offer"]
    rows = [("Everyone: fee waiver", s2["value_per_1k"]["everyone_fee_waiver"]),
            ("Everyone: rate discount", s2["value_per_1k"]["everyone_rate_discount"]),
            ("Everyone: cash bonus", s2["value_per_1k"]["everyone_cash_bonus"]),
            ("Existing business rule", s2["value_per_1k"]["business_rule"]),
            ("DR-learner policy", s2["policies"]["dr_learner"]["true_value_per_1k"]),
            ("T-learner policy", s2["policies"]["t_learner"]["true_value_per_1k"]),
            ("Response-model policy", s2["policies"]["response_model"]["true_value_per_1k"]),
            ("Oracle (true effects)", s2["value_per_1k"]["oracle"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    vals = [(v - base) / 1000 for _, v in rows]
    ax.barh([r[0] for r in rows], vals, color=[B if v < 0 else (G if "Oracle" in r[0] else A) for (r, v) in zip(rows, vals)])
    ax.axvline(0, color=MUTED, lw=1)
    for i, v in enumerate(vals):
        ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.1f}K", va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax.set_xlim(min(vals) * 1.25, max(vals) * 1.6)
    ax.set_xlabel("True net value vs. no offers ($K per 1,000 site visitors)")
    ax.set_title("On-site offer policies (true expected value, 200,000 new visitors)", loc="left", fontsize=10, color=INK)
    style(ax); fig.tight_layout(); fig.savefig(RES / "policy_value.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for key, lab, col in (("stage1_marketing", "Marketing time (sparse features)", B), ("stage2_on_site", "On site (rich features)", A)):
        g = d[key]["policies"]["response_model"]["margin_grid"]
        ax.plot([r["margin"] for r in g], [r["share_of_oracle_gain"] for r in g], "o-", color=col, label=lab)
        ch = d[key]["policies"]["response_model"]["chosen_margin"]
        y = next(r["share_of_oracle_gain"] for r in g if r["margin"] == ch)
        ax.scatter([ch], [y], s=120, facecolors="none", edgecolors=INK, zorder=5)
    ax.axhline(0, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("Safety margin: minimum predicted gain to make an offer ($)")
    ax.set_ylabel("Share of oracle gain captured")
    ax.set_title("Response-model policy; circles = margin chosen by off-policy evaluation", loc="left", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5); style(ax)
    fig.tight_layout(); fig.savefig(RES / "margin_curves.png", dpi=150); plt.close(fig)

    o = d["ope_stage2"]["policies"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    lo = min(min(r["true"], r["ips"], r["dr"]) for r in o.values()) / 1000 - 3
    hi = max(max(r["true"], r["ips"], r["dr"]) for r in o.values()) / 1000 + 3
    ax.plot([lo, hi], [lo, hi], color=MUTED, ls="--", lw=1)
    for est, col, lab in (("ips", B, "IPS"), ("dr", A, "Doubly robust")):
        ax.scatter([r["true"] / 1000 for r in o.values()], [r[est] / 1000 for r in o.values()], color=col, label=lab, s=30)
    ax.set_xlabel("True value ($K per 1,000)"); ax.set_ylabel("Off-policy estimate from the log ($K per 1,000)")
    ax.set_title("Off-policy estimates of 7 policies (stage 2)", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False); style(ax)
    fig.tight_layout(); fig.savefig(RES / "ope_vs_truth.png", dpi=150); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
