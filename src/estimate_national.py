"""National denial rates and adjusted Black and Hispanic gaps, one year at a time.

Outputs (results/tables):
  raw_denial_rates_by_year.csv   denial rate and application count by group, raw gap and ratio
  validation_ffiec.csv           2023 conventional loan denial rates vs the FFIEC published release
  adjusted_gaps_national.csv     gap in points for raw, basic and full models, lender clustered SEs

Loading one year at a time keeps memory under about 8 GB.
"""
import gc

import pandas as pd
import pyfixest as pf

from src.config import EXTRACT, TABLES, YEARS
from src.hmda_load import DTYPES, BASIC, FULL, load_year

SPECS = {"raw": "denied ~ black + hisp", "basic_fe": BASIC, "full_fe": FULL}


def raw_rates():
    """Denial rates on every decided application (no income filter)."""
    rows, conv23 = [], None
    for y in YEARS:
        d = pd.read_csv(EXTRACT / f"{y}.csv.gz", usecols=["group", "denied", "loan_type"],
                        dtype={"group": "string", "denied": "int8", "loan_type": "string"})
        g = d.groupby("group").denied.agg(["mean", "size"])
        r = {"year": y}
        for k in ["black", "white", "hispanic"]:
            r[f"denial_rate_{k}"] = round(g.loc[k, "mean"] * 100, 2)
            r[f"applications_{k}"] = int(g.loc[k, "size"])
        rows.append(r)
        if y == 2023:
            conv23 = d[d.loan_type == "1"].groupby("group").denied.mean() * 100
    out = pd.DataFrame(rows).set_index("year")
    out = out[[f"denial_rate_{k}" for k in ["black", "white", "hispanic"]] +
              [f"applications_{k}" for k in ["black", "white", "hispanic"]]]
    out["gap_black_white_pts"] = (out.denial_rate_black - out.denial_rate_white).round(2)
    out["ratio_black_white"] = (out.denial_rate_black / out.denial_rate_white).round(2)
    out.to_csv(TABLES / "raw_denial_rates_by_year.csv")
    # FFIEC's published 2023 figures for conventional home purchase loans
    pd.DataFrame({"source": ["FFIEC 2023 release"] * 2, "year": [2023, 2023],
                  "group": ["black", "white"], "published_conventional_pct": [16.6, 5.8],
                  "this_project_conventional_pct": [round(conv23["black"], 1), round(conv23["white"], 1)]}
                 ).to_csv(TABLES / "validation_ffiec.csv", index=False)


def adjusted_gaps():
    rows = []
    for y in YEARS:
        d = load_year(y)
        white_rate = d.loc[(d.black == 0) & (d.hisp == 0), "denied"].mean() * 100
        for spec, formula in SPECS.items():
            if spec == "full_fe" and y < 2018:
                continue
            dd = d.dropna(subset=["dti", "cltv_bin"]) if spec == "full_fe" else d
            m = pf.feols(formula, data=dd, vcov={"CRV1": "lender"})
            for g in ["black", "hisp"]:
                rows.append(dict(year=y, spec=spec, group=g, gap_pts=m.coef()[g] * 100,
                                 se_pts=m.se()[g] * 100, n=m._N, white_rate=white_rate))
        del d
        gc.collect()
        print(y, "done", flush=True)
    res = pd.DataFrame(rows)
    res["relative_gap"] = res.gap_pts / res.white_rate
    res.round(4).to_csv(TABLES / "adjusted_gaps_national.csv", index=False)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    raw_rates()
    adjusted_gaps()
