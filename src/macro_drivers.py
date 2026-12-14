"""Does the broader economy move with the Black and White denial gap?

Two tests:
  1. National, 2007 to 2025: each macro variable against the national adjusted gap, in levels
     and in year over year changes, with p values; then one variable at a time in a regression
     with a linear trend and Newey West standard errors (19 years cannot support more).
  2. Within states: state real income growth and real GDP growth added to the state and metro
     panel, with area and year fixed effects (national variables are absorbed by year effects).

Outputs (results/tables):
  drivers_macro_national_year.csv   yearly macro series used
  macro_correlations.csv            correlations with the gap, levels and changes
  macro_trend_regressions.csv       gap ~ variable + trend, one variable at a time
  macro_panel_regressions.csv       panel results with state income and GDP growth
"""
import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm
from scipy import stats

from src.config import ROOT, PROCESSED, TABLES, STATES

DRIVERS = ROOT / "data" / "drivers"


def fred(series):
    f = pd.read_csv(DRIVERS / f"fred_{series}.csv")
    f.columns = ["date", "v"]
    f["v"] = pd.to_numeric(f.v, errors="coerce")
    f["year"] = pd.to_datetime(f.date).dt.year
    return f.groupby("year").v.mean()


def national_macro():
    m = pd.DataFrame({
        "cpi_inflation": fred("CPIAUCSL").pct_change() * 100,
        "core_cpi_inflation": fred("CPILFESL").pct_change() * 100,
        "pce_inflation": fred("PCEPI").pct_change() * 100,
        "core_pce_inflation": fred("PCEPILFE").pct_change() * 100,
        "real_gdp_growth": fred("GDPC1").pct_change() * 100,
        "real_disp_income_growth": fred("DSPIC96").pct_change() * 100,
        "real_median_hh_income_growth": fred("MEHOINUSA672N").pct_change() * 100,
        "consumer_sentiment": fred("UMCSENT"),
        "yield_spread_10y_2y": fred("GS10") - fred("GS2"),
        "mortgage_delinquency_rate": fred("DRSFRMACBS"),
    })
    old = pd.read_csv(TABLES / "drivers_national_year.csv").set_index("year")
    m = m.join(old[["mortgage_rate", "us_unemp", "fed_funds", "us_hpi_growth", "sloos_tightening"]])
    m = m.loc[2006:2026]
    m.to_csv(TABLES / "drivers_macro_national_year.csv")
    return m


def national_tests(m):
    nat = pd.read_csv(TABLES / "adjusted_gaps_national.csv")
    gap = nat[(nat.group == "black") & (nat.spec == "basic_fe")].set_index("year").gap_pts
    d = m.join(gap.rename("gap"), how="inner")
    rows, regs = [], []
    for v in m.columns:
        for kind, x, y in [("levels", d[v], d.gap), ("changes", d[v].diff(), d.gap.diff())]:
            ok = x.notna() & y.notna()
            r, p = stats.pearsonr(x[ok], y[ok])
            rows.append(dict(variable=v, kind=kind, corr=r, p_value=p, n=int(ok.sum())))
        ok = d[v].notna()
        X = sm.add_constant(pd.DataFrame({v: d.loc[ok, v], "trend": d.index[ok] - 2007}))
        fit = sm.OLS(d.loc[ok, "gap"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 1})
        regs.append(dict(variable=v, coef=fit.params[v], se=fit.bse[v], p_value=fit.pvalues[v],
                         trend=fit.params["trend"], r2=fit.rsquared, n=int(fit.nobs)))
    C = pd.DataFrame(rows)
    C.to_csv(TABLES / "macro_correlations.csv", index=False)
    R = pd.DataFrame(regs)
    R.to_csv(TABLES / "macro_trend_regressions.csv", index=False)
    return C, R


def state_macro():
    cpi = fred("CPIAUCSL")
    rows = []
    for st in STATES:
        inc = fred(st + "PCPI")
        gdp = fred(st + "RGSP")
        t = pd.DataFrame({"real_income_growth": (inc / cpi).pct_change() * 100,
                          "real_gdp_growth_state": gdp.pct_change() * 100})
        t["state_abbr"] = st
        rows.append(t.reset_index())
    return pd.concat(rows)


def panel_tests():
    p = pd.read_csv(PROCESSED / "panel_gap_drivers.csv", dtype={"area": str})
    s = state_macro()
    p = p.merge(s, on=["state_abbr", "year"], how="left")
    out = []
    for lvl in ["state", "metro"]:
        d = p[p.level == lvl].dropna(subset=["basic_gap", "unemp", "hpi_growth",
                                             "real_income_growth", "real_gdp_growth_state"])
        for name, f in [("income and GDP", "basic_gap ~ real_income_growth + real_gdp_growth_state | area + year"),
                        ("with local conditions", "basic_gap ~ real_income_growth + real_gdp_growth_state"
                                                  " + unemp + hpi_growth + white_rate | area + year")]:
            m = pf.feols(f, data=d, weights="w", vcov={"CRV1": "area"})
            t = m.tidy().reset_index().rename(columns={"Coefficient": "term"})
            t["model"], t["n"] = f"{lvl}: {name}", m._N
            out.append(t)
    R = pd.concat(out)
    R.to_csv(TABLES / "macro_panel_regressions.csv", index=False)
    return R


def main():
    m = national_macro()
    C, R = national_tests(m)
    print(C.pivot(index="variable", columns="kind", values="corr").round(2).to_string())
    print(R.round(3).to_string(index=False))
    print(panel_tests().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
