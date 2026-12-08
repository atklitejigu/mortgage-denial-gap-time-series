"""One-year-ahead forecasts of each metro's adjusted gap, rolling origin 2014 to 2025.

For each test year T, every model is trained only on years before T and uses only
information available at the end of T-1 (lagged gaps and lagged conditions).

Models: last year's value, 3-year average, a weighted linear panel model, and gradient boosting.
Accuracy is weighted by Black application counts. Diebold-Mariano style tests compare each model
with last year's value, once on yearly loss differentials and once on metro-average differentials.

Outputs (results/tables): forecasts_metro_2014_2025.csv, forecast_accuracy.csv,
forecast_dm_tests.csv, forecast_national_aggregate.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.config import PROCESSED, TABLES

FEATURES = ["basic_gap_l1", "gap_avg3", "area_mean_l1", "natgap_l1", "white_rate_l1", "unemp_l1",
            "hpi_growth_l1", "d_unemp_l1", "mortgage_rate_l1", "d_mrate_l1"]
MODELS = ["naive", "avg3", "panel", "gboost"]


def build_features():
    p = pd.read_csv(PROCESSED / "panel_gap_drivers.csv", dtype={"area": str})
    m = p[p.level == "metro"].set_index(["area", "year"])
    full = pd.MultiIndex.from_product([m.index.levels[0], range(2007, 2026)], names=["area", "year"])
    m = m.reindex(full).reset_index()
    grp = m.groupby("area")
    for c in ["basic_gap", "white_rate", "unemp", "hpi_growth", "mortgage_rate"]:
        m[f"{c}_l1"] = grp[c].shift(1)
    m["gap_avg3"] = pd.concat([grp.basic_gap.shift(k) for k in (1, 2, 3)], axis=1).mean(axis=1)
    m["d_unemp_l1"] = grp.unemp.shift(1) - grp.unemp.shift(2)
    m["d_mrate_l1"] = grp.mortgage_rate.shift(1) - grp.mortgage_rate.shift(2)
    ok = m.basic_gap.notna()
    nat = m[ok].groupby("year").apply(lambda d: np.average(d.basic_gap, weights=d.n_black))
    m["natgap_l1"] = m.year.map(nat.shift(1))
    m["area_mean_l1"] = grp.basic_gap.transform(lambda s: s.shift(1).expanding().mean())
    d = m.dropna(subset=["basic_gap", "basic_gap_l1", "natgap_l1", "white_rate_l1", "unemp_l1",
                         "hpi_growth_l1", "mortgage_rate_l1"]).copy()
    d["gap_avg3"] = d.gap_avg3.fillna(d.basic_gap_l1)
    d["area_mean_l1"] = d.area_mean_l1.fillna(d.basic_gap_l1)
    d[["d_unemp_l1", "d_mrate_l1"]] = d[["d_unemp_l1", "d_mrate_l1"]].fillna(0)
    return d


def main():
    d = build_features()
    preds = []
    for T in range(2014, 2026):
        tr, te = d[d.year < T], d[d.year == T].copy()
        lr = LinearRegression().fit(tr[FEATURES], tr.basic_gap, sample_weight=tr.n_black)
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                           min_samples_leaf=40, random_state=0)
        gb.fit(tr[FEATURES], tr.basic_gap, sample_weight=tr.n_black)
        te["naive"], te["avg3"] = te.basic_gap_l1, te.gap_avg3
        te["panel"], te["gboost"] = lr.predict(te[FEATURES]), gb.predict(te[FEATURES])
        preds.append(te[["area", "cbsa_title", "year", "n_black", "basic_gap", "basic_se"] + MODELS])
    F = pd.concat(preds)
    F.to_csv(TABLES / "forecasts_metro_2014_2025.csv", index=False)

    acc = [dict(model=k, rmse=np.sqrt(np.average((F[k] - F.basic_gap) ** 2, weights=F.n_black)),
                mae=np.average((F[k] - F.basic_gap).abs(), weights=F.n_black)) for k in MODELS]
    pd.DataFrame(acc).to_csv(TABLES / "forecast_accuracy.csv", index=False)

    sq = {k: (F[k] - F.basic_gap) ** 2 for k in MODELS}
    yearly = pd.DataFrame({k: (sq[k] * F.n_black).groupby(F.year).sum() / F.n_black.groupby(F.year).sum()
                           for k in MODELS})
    dm = []
    for k in ["avg3", "panel", "gboost"]:
        dl = yearly[k] - yearly["naive"]
        t1 = dl.mean() / (dl.std(ddof=1) / np.sqrt(len(dl)))
        am = (sq[k] - sq["naive"]).groupby(F.area).mean()
        t2 = am.mean() / (am.std(ddof=1) / np.sqrt(len(am)))
        dm.append(dict(model=k, mse_diff_vs_naive=dl.mean(), dm_t_years=t1,
                       p_years=2 * stats.t.sf(abs(t1), len(dl) - 1), dm_t_metros=t2,
                       p_metros=2 * stats.t.sf(abs(t2), len(am) - 1)))
    pd.DataFrame(dm).to_csv(TABLES / "forecast_dm_tests.csv", index=False)

    N = F.groupby("year").apply(lambda g: pd.Series({c: np.average(g[c], weights=g.n_black)
                                                     for c in ["basic_gap"] + MODELS}))
    N.to_csv(TABLES / "forecast_national_aggregate.csv")
    print(pd.DataFrame(acc).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
