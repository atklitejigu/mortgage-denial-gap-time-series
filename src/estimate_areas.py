"""Adjusted Black and White gap estimated separately for each state and metro, every year.

Output: results/tables/gaps_by_area_year.csv
An area-year is kept when it has at least 300 Black and 300 non Hispanic White decided
applications. The model is the same as the national one, fitted within the area.
"""
import gc

import numpy as np
import pandas as pd
import pyfixest as pf

from src.config import PROCESSED, TABLES, YEARS, MIN_BLACK_APPS_METRO
from src.hmda_load import BASIC, FULL, load_year


def fit(d, formula):
    m = pf.feols(formula, data=d, vcov={"CRV1": "lender"})
    return m.coef()["black"] * 100, m.se()["black"] * 100, m._N


def main():
    cw = pd.read_csv(PROCESSED / "county_to_metro_2023.csv", dtype=str)
    rows = []
    for y in YEARS:
        d = load_year(y, county_to_metro=cw)
        for level, key in [("state", "state"), ("metro", "cbsa")]:
            for area, dd in d[d[key].notna()].groupby(key):
                white = (dd.black == 0) & (dd.hisp == 0)
                nb, nw = int(dd.black.sum()), int(white.sum())
                if nb < MIN_BLACK_APPS_METRO or nw < MIN_BLACK_APPS_METRO:
                    continue
                r = dict(year=y, level=level, area=area, n_black=nb, n_white=nw,
                         black_rate=dd.loc[dd.black == 1, "denied"].mean() * 100,
                         white_rate=dd.loc[white, "denied"].mean() * 100)
                r["raw_gap"] = r["black_rate"] - r["white_rate"]
                r["basic_gap"], r["basic_se"], r["basic_n"] = fit(dd, BASIC)
                if y >= 2018:
                    r["full_gap"], r["full_se"], r["full_n"] = fit(dd.dropna(subset=["dti", "cltv_bin"]), FULL)
                rows.append(r)
        del d
        gc.collect()
        print(y, "done", flush=True)
    titles = cw.drop_duplicates("cbsa")[["cbsa", "cbsa_title"]].rename(columns={"cbsa": "area"})
    pd.DataFrame(rows).merge(titles, on="area", how="left").to_csv(TABLES / "gaps_by_area_year.csv", index=False)


if __name__ == "__main__":
    main()
