"""Robustness ladder, 2018 to 2025: how much of the Black and White gap remains as more
applicant, loan, application and neighborhood variables are added.

Every step uses the same rows. Missing values in a control become their own category
("not reported"), so no applicant is dropped as controls are added.

Steps (each adds to the one before):
  1 full        lender, county, income, loan to income, loan type, debt to income, loan to value
  2 loan        + property value, loan term, conforming or jumbo, non amortizing features
  3 borrower    + applicant age (first time buyer proxy), sex, co-applicant present
  4 application + broker or direct, preapproval, underwriting system, credit score model
  5 area        + tract income relative to metro, age of housing, tract minority share
  6 tract       step 4 controls, comparing applicants in the same census tract (tract fixed effects)

Steps 5 and 6 compare applicants within similar or identical neighborhoods. If lenders treat
minority neighborhoods differently, those steps absorb part of the disparity, so they are a
lower bound on the gap, not the preferred estimate.

"Initially payable to the institution" is left out: lenders report it as not applicable for
loans not made, so it records the decision (91% of 2018 applications coded that way were denied).
An earlier run that included it cut the gap by about 1.4 points in 2018, entirely through this field.

Output: results/tables/robustness_ladder.csv
"""
import gc

import numpy as np
import pandas as pd
import pyfixest as pf

from src.config import ROOT, TABLES, RECENT_YEARS

RICH = ROOT / "data" / "extract_rich"
CLTV_EDGES = [0, 60, 70, 75, 80, 85, 90, 95, 97, 100, 250]

BASE = "lender + county + inc_bin + lti_bin + loan_type + dti + cltv_bin"
LOAN = " + pv_bin + term_bin + conforming + nonstandard"
BORROWER = " + age + sex + coapp"
APPLICATION = " + channel + preapproval + aus + score_model"
AREA = " + tract_inc_bin + housing_age_bin + minority_bin"
STEPS = {
    "1 full": BASE,
    "2 loan": BASE + LOAN,
    "3 borrower": BASE + LOAN + BORROWER,
    "4 application": BASE + LOAN + BORROWER + APPLICATION,
    "5 area": BASE + LOAN + BORROWER + APPLICATION + AREA,
    "6 tract": BASE.replace("county", "tract") + LOAN + BORROWER + APPLICATION,
}
CATS = ["lender", "county", "tract", "loan_type", "dti", "conforming", "age", "sex", "channel",
        "preapproval", "aus", "score_model"]


def qbin(x, q):
    """Quantile bins within the year; missing values get their own bin (-1)."""
    b = pd.qcut(x, q, labels=False, duplicates="drop")
    return b.fillna(-1).astype("int16")


def load(year):
    num = ["income_k", "loan_amount_k", "cltv", "property_value_k", "loan_term",
           "tract_minority_pct", "tract_income_pct", "tract_housing_age"]
    ints = ["denied", "nonstandard", "coapp"]
    text = ["group"] + CATS
    # explicit types keep a year (about 3 million rows) well under 8 GB of memory
    dtypes = {**{c: "float32" for c in num}, **{c: "int8" for c in ints},
              **{c: "category" for c in text if c != "tract"}, "tract": "string"}
    d = pd.read_csv(RICH / f"{year}.csv.gz", usecols=num + ints + text, dtype=dtypes,
                    na_values=["NA", "Exempt"], keep_default_na=True)
    d = d[(d.income_k > 0) & (d.loan_amount_k > 0)].copy()
    d["black"] = (d.group == "black").astype("int8")
    d["hisp"] = (d.group == "hispanic").astype("int8")
    d["inc_bin"] = qbin(np.log(d.income_k), 20)
    d["lti_bin"] = qbin((d.loan_amount_k / d.income_k).clip(upper=20), 20)
    d["cltv_bin"] = pd.cut(d.cltv, CLTV_EDGES, labels=False).fillna(-1).astype("int16")
    d["pv_bin"] = qbin(np.log(d.property_value_k), 20)
    d["term_bin"] = pd.cut(d.loan_term, [0, 180, 359, 360, 600], labels=False).fillna(-1).astype("int16")
    d["tract_inc_bin"] = pd.cut(d.tract_income_pct, [-1, 50, 80, 120, 1e9], labels=False).fillna(-1).astype("int16")
    d["housing_age_bin"] = qbin(d.tract_housing_age, 5)
    d["minority_bin"] = qbin(d.tract_minority_pct, 10)
    d["tract"] = d.tract.fillna("county_" + d.county.astype("string"))
    for c in CATS:
        d[c] = d[c].astype("string").fillna("not reported").astype("category")
    keep = ["denied", "black", "hisp", "inc_bin", "lti_bin", "cltv_bin", "pv_bin", "term_bin",
            "nonstandard", "coapp", "tract_inc_bin", "housing_age_bin", "minority_bin"] + CATS
    return d[keep]


def main(years=RECENT_YEARS):
    rows = []
    for y in years:
        d = load(y)
        for step, fe in STEPS.items():
            m = pf.feols(f"denied ~ black + hisp | {fe}", data=d, vcov={"CRV1": "lender"})
            for g in ["black", "hisp"]:
                rows.append(dict(year=y, step=step, group=g, gap_pts=m.coef()[g] * 100,
                                 se_pts=m.se()[g] * 100, n=m._N))
            print(y, step, round(m.coef()["black"] * 100, 2), flush=True)
        del d
        gc.collect()
    res = pd.DataFrame(rows)
    first = res[res.step == "1 full"].set_index(["year", "group"]).gap_pts
    res["share_of_full_gap_remaining"] = res.gap_pts / res.set_index(["year", "group"]).index.map(first)
    res.round(4).to_csv(TABLES / "robustness_ladder.csv", index=False)
    print(res[res.group == "black"].pivot(index="year", columns="step", values="gap_pts").round(2).to_string())


if __name__ == "__main__":
    main()
