"""What moves the gap: area panel regressions and national correlations.

Outputs:
  data/processed/panel_gap_drivers.csv   area gaps merged with state and national drivers
  results/tables/driver_regressions.csv  coefficients with area clustered SEs

Metros take the drivers of the state that holds most of their counties. Area and year fixed
effects mean the effects come from changes within an area relative to that year nationally.
Regressions are weighted by the inverse sampling variance of each area's gap.
"""
import numpy as np
import pandas as pd
import pyfixest as pf

from src.config import PROCESSED, TABLES


def build_panel():
    g = pd.read_csv(TABLES / "gaps_by_area_year.csv", dtype={"area": str})
    cw = pd.read_csv(PROCESSED / "county_to_metro_2023.csv", dtype=str)
    cw["st"] = cw.county.str[:2]
    dom = (cw.groupby(["cbsa", "st"]).size().reset_index(name="n")
             .sort_values("n").drop_duplicates("cbsa", keep="last").set_index("cbsa").st)
    g["st"] = np.where(g.level == "state", g.area.str.zfill(2), g.area.map(dom))
    ds = pd.read_csv(TABLES / "drivers_state_year.csv")
    ds["st"] = ds.state.astype(str).str.zfill(2)
    dn = pd.read_csv(TABLES / "drivers_national_year.csv")
    p = g.merge(ds.drop(columns="state"), on=["st", "year"], how="left").merge(dn, on="year", how="left")
    p["w"] = 1 / p.basic_se ** 2
    p["wf"] = 1 / p.full_se ** 2
    p.to_csv(PROCESSED / "panel_gap_drivers.csv", index=False)
    return p, dn


def main():
    p, dn = build_panel()
    out = []

    def run(name, formula, d, w):
        m = pf.feols(formula, data=d, weights=w, vcov={"CRV1": "area"})
        t = m.tidy().reset_index().rename(columns={"Coefficient": "term"})
        t["model"], t["n"] = name, m._N
        out.append(t)

    for lvl in ["state", "metro"]:
        d = p[p.level == lvl].dropna(subset=["basic_gap", "unemp", "hpi_growth"])
        run(f"{lvl}: basic gap ~ local conditions | area+year", "basic_gap ~ unemp + hpi_growth | area + year", d, "w")
        run(f"{lvl}: + white denial rate", "basic_gap ~ unemp + hpi_growth + white_rate | area + year", d, "w")
        d2 = p[(p.level == lvl) & (p.year >= 2018)].dropna(subset=["full_gap", "unemp"])
        run(f"{lvl}: full gap 2018+ ~ local conditions | area+year", "full_gap ~ unemp + hpi_growth | area + year", d2, "wf")
    d = p[p.level == "metro"].dropna(subset=["basic_gap", "unemp"]).copy()
    d["trend"] = d.year - 2007
    run("metro: national conditions + trend | area",
        "basic_gap ~ unemp + hpi_growth + mortgage_rate + white_rate + trend | area", d, "w")
    pd.concat(out).to_csv(TABLES / "driver_regressions.csv", index=False)

    # National: 19 yearly points, descriptive only
    nat = pd.read_csv(TABLES / "adjusted_gaps_national.csv")
    nn = nat[(nat.group == "black") & (nat.spec == "basic_fe")][["year", "gap_pts"]].merge(dn, on="year")
    cols = ["gap_pts", "mortgage_rate", "us_unemp", "us_hpi_growth", "fed_funds", "sloos_tightening"]
    print("Correlation of national adjusted gap with national conditions (levels):")
    print(nn[cols].corr()["gap_pts"].round(2).to_string())


if __name__ == "__main__":
    main()
