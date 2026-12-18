"""Draw the five figures in results/figures from the tables in results/tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import TABLES, FIGURES

BLK, HSP, WHT, GRY = "#1f5fa8", "#c26a1b", "#7a7a7a", "#9aa3ad"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def letter(ax, s, dx=-0.18):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10)


def fig1(nat):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for spec, lab, c, ls in [("raw", "All applicants, no adjustment", GRY, "-"),
                             ("basic_fe", "Similar applicants: same lender, county, income and loan size", BLK, "-"),
                             ("full_fe", "Also similar debt and down payment (data from 2018)", BLK, "--")]:
        s = nat[(nat.group == "black") & (nat.spec == spec)].sort_values("year")
        ax.plot(s.year, s.gap_pts, color=c, ls=ls, lw=2, marker="o", ms=3.5, label=lab)
        if spec != "raw":
            ax.fill_between(s.year, s.gap_pts - 1.96 * s.se_pts, s.gap_pts + 1.96 * s.se_pts,
                            color=c, alpha=0.15, lw=0)
    ax.set_ylim(0, None)
    ax.set_xticks(range(2007, 2026, 2))
    ax.set_ylabel("Extra denial rate for Black\napplicants (percentage points)")
    ax.set_title("How much more often Black applicants are denied than White applicants")
    ax.legend(loc="upper right")
    save(fig, "fig1_national_gaps")


def fig2(raw):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for col, lab, c in [("denial_rate_black", "Black", BLK), ("denial_rate_hispanic", "Hispanic", HSP),
                        ("denial_rate_white", "Non-Hispanic White", WHT)]:
        ax.plot(raw.year, raw[col], color=c, lw=2, marker="o", ms=3.5)
        ax.text(2025.3, raw[col].iloc[-1], lab, color=c, va="center")
    ax.set_xlim(2006.5, 2028.2)
    ax.set_ylim(0, None)
    ax.set_xticks(range(2007, 2026, 2))
    ax.set_ylabel("Applications denied (%)")
    ax.set_title("Denial rates fell for every group, but Black applicants are\n"
                 f"{raw.ratio_black_white.iloc[-1]:.1f} times as likely as White applicants to be denied (2025)")
    save(fig, "fig2_denial_rates")


def fig3(g):
    mt = g[g.level == "metro"]
    q = mt.groupby("year").basic_gap.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    n = mt.groupby("year").size()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.fill_between(q.index, q[0.1], q[0.9], color=BLK, alpha=0.10, lw=0, label="Middle 80% of metros")
    ax.fill_between(q.index, q[0.25], q[0.75], color=BLK, alpha=0.22, lw=0, label="Middle 50% of metros")
    ax.plot(q.index, q[0.5], color=BLK, lw=2, marker="o", ms=3.5, label="Typical metro (median)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(2007, 2026, 2))
    ax.set_ylabel("Extra denial rate for Black\napplicants (percentage points)")
    ax.set_title(f"Black applicants face a higher denial rate in nearly every large metro\n(similar applicants, same lender; {n.min()} to {n.max()} metros a year)")
    ax.legend(loc="upper right")
    save(fig, "fig3_metro_gaps")


def fig7(N, A):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.75})
    a1.plot(N.year, N.basic_gap, color="black", lw=2.2, marker="o", ms=4, label="Actual gap")
    for k, lab, c, ls in [("naive", "Forecast: last year's gap", GRY, "--"), ("avg3", "Forecast: average of last 3 years", BLK, "-"),
                          ("gboost", "Forecast: machine learning model", HSP, ":")]:
        a1.plot(N.year, N[k], color=c, ls=ls, lw=1.6, label=lab)
    a1.set_ylabel("Extra denial rate for Black\napplicants (percentage points)")
    a1.set_xticks(range(2014, 2026, 2))
    a1.set_ylim(4.5, 10.6)
    a1.legend(loc="upper right", ncol=1)
    a1.set_title("Forecasting next year's gap")
    names = {"naive": "Last year's gap", "avg3": "3 year average", "gboost": "Machine learning",
             "panel": "Regression model"}
    A = A.sort_values("rmse")
    ys = np.arange(len(A))
    a2.barh(ys, A.rmse, color=[BLK if m == "avg3" else GRY for m in A.model], height=0.6)
    for y, v in zip(ys, A.rmse):
        a2.text(v + 0.03, y, f"{v:.2f}", va="center")
    a2.set_yticks(ys)
    a2.set_yticklabels([names[m] for m in A.model])
    a2.invert_yaxis()
    a2.set_xlim(0, 1.95)
    a2.set_xlabel("Average forecast error\n(percentage points)")
    a2.set_title("Lower is better")
    letter(a1, "a")
    letter(a2, "b", -0.75)
    save(fig, "fig7_forecasts")


def fig5(R):
    sel = [("state: basic gap ~ local conditions | area+year", "hpi_growth", "States"),
           ("metro: basic gap ~ local conditions | area+year", "hpi_growth", "Metros"),
           ("metro: full gap 2018+ ~ local conditions | area+year", "hpi_growth", "Metros, also adjusting for\ndebt and down payment"),
           ("state: + white denial rate", "white_rate", "States"),
           ("metro: + white denial rate", "white_rate", "Metros")]
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.75})
    for ax, term, ttl, xl in [(b1, "hpi_growth", "Faster home price growth\nshrinks the gap", "Change in gap (points) when\nhome prices grow 1% faster"),
                              (b2, "white_rate", "Tighter credit for everyone\nwidens the gap", "Change in gap (points) when\nWhite denial rate is 1 point higher")]:
        rows = [(lab, R[(R.model == mod) & (R.term == t)].iloc[0]) for mod, t, lab in sel if t == term]
        for i, (_, r) in enumerate(rows):
            ax.errorbar(r.Estimate, i, xerr=[[r.Estimate - r["2.5%"]], [r["97.5%"] - r.Estimate]],
                        fmt="o", color=BLK, ms=5, capsize=0, lw=1.6)
        ax.axvline(0, color="black", lw=0.6)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for lab, _ in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_title(ttl)
    b1.set_xlim(-0.12, 0.01)
    b1.set_xticks([-0.10, -0.05, 0])
    b2.set_xlim(0, 0.45)
    letter(b1, "a", -0.75)
    letter(b2, "b", -0.5)
    save(fig, "fig5_drivers")


def fig4(L):
    b = L[L.group == "black"].pivot(index="year", columns="step", values="gap_pts")
    lines = [("1 full", "Similar debt and down payment (main full model)", GRY, "-"),
             ("3 borrower", "Also home value, loan terms, age, sex, co-applicant", HSP, "--"),
             ("4 application", "Also broker, preapproval, underwriting system, score model", BLK, ":"),
             ("6 tract", "All of the above, same census tract", BLK, "-")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for col, lab, c, ls in lines:
        ax.plot(b.index, b[col], color=c, ls=ls, lw=2, marker="o", ms=3.5, label=lab)
    ax.set_ylim(0, 7.5)
    ax.set_xticks(b.index)
    ax.set_ylabel("Extra denial rate for Black\napplicants (percentage points)")
    ax.set_title("The gap shrinks only modestly as every reported variable is added")
    ax.legend(loc="upper left")
    save(fig, "fig4_robustness")


def fig6(m, nat):
    m = m.loc[2007:2025]
    gap = nat[(nat.group == "black") & (nat.spec == "basic_fe")].set_index("year").gap_pts
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 8.2), sharex=True, gridspec_kw={"hspace": 0.45})
    ax[0].plot(gap.index, gap, color="black", lw=2.2, marker="o", ms=3.5)
    ax[0].set_ylabel("Points")
    ax[0].set_ylim(0, 13)
    ax[0].set_title("Black applicants' extra denial rate (adjusted)")
    ax[1].plot(m.index, m.cpi_inflation, color=BLK, lw=2, label="CPI inflation")
    ax[1].plot(m.index, m.core_pce_inflation, color=HSP, lw=2, ls="--", label="Core PCE inflation")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_ylabel("Percent")
    ax[1].legend(loc="upper left", ncol=2)
    ax[1].set_title("Inflation: no steady link to the gap")
    ax[2].plot(m.index, m.mortgage_rate, color=BLK, lw=2, label="30 year mortgage rate")
    ax[2].plot(m.index, m.fed_funds, color=GRY, lw=2, ls="--", label="Federal funds rate")
    ax[2].set_ylabel("Percent")
    ax[2].set_ylim(0, 10.5)
    ax[2].legend(loc="upper center", ncol=2)
    ax[2].set_title("Interest rates: the gap rises when rates rise")
    ax[3].plot(m.index, m.sloos_tightening, color=BLK, lw=2)
    ax[3].axhline(0, color="black", lw=0.6)
    ax[3].set_ylabel("Net % of banks")
    ax[3].set_title("Banks tightening mortgage standards: the strongest link")
    ax[3].set_xticks(range(2007, 2026, 2))
    for a, l in zip(ax, "abcd"):
        letter(a, l, -0.1)
    save(fig, "fig6_macro")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig1(pd.read_csv(TABLES / "adjusted_gaps_national.csv"))
    fig2(pd.read_csv(TABLES / "raw_denial_rates_by_year.csv"))
    fig3(pd.read_csv(TABLES / "gaps_by_area_year.csv", dtype={"area": str}))
    fig7(pd.read_csv(TABLES / "forecast_national_aggregate.csv"), pd.read_csv(TABLES / "forecast_accuracy.csv"))
    fig5(pd.read_csv(TABLES / "driver_regressions.csv"))
    if (TABLES / "robustness_ladder.csv").exists():
        fig4(pd.read_csv(TABLES / "robustness_ladder.csv"))
    if (TABLES / "drivers_macro_national_year.csv").exists():
        fig6(pd.read_csv(TABLES / "drivers_macro_national_year.csv").set_index("year"),
             pd.read_csv(TABLES / "adjusted_gaps_national.csv"))


if __name__ == "__main__":
    main()
