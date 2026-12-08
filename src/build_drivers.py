"""Build yearly driver tables from the files saved by download_drivers.py.

Outputs:
  data/processed/county_to_metro_2023.csv   county FIPS to metro (CBSA), metro counties only
  results/tables/drivers_state_year.csv      state unemployment and house price growth
  results/tables/drivers_national_year.csv   mortgage rate, unemployment, fed funds, HPI, lender tightening
"""
import pandas as pd

from src.config import ROOT, PROCESSED, TABLES, STATES

DRIVERS = ROOT / "data" / "drivers"
FIPS = {"AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09",
        "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17",
        "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24",
        "MA": "25", "MI": "26", "MN": "27", "MS": "28", "MO": "29", "MT": "30", "NE": "31",
        "NV": "32", "NH": "33", "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
        "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46",
        "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54",
        "WI": "55", "WY": "56"}


def fred(series):
    f = pd.read_csv(DRIVERS / f"fred_{series}.csv")
    f.columns = ["date", "v"]
    f["date"] = pd.to_datetime(f.date)
    f["v"] = pd.to_numeric(f.v, errors="coerce")
    f["year"] = f.date.dt.year
    return f


def county_to_metro():
    x = pd.read_excel(DRIVERS / "list1_2023.xlsx", header=2, dtype=str)
    x = x.dropna(subset=["FIPS State Code", "FIPS County Code"])
    x["county"] = x["FIPS State Code"].str.zfill(2) + x["FIPS County Code"].str.zfill(3)
    cw = x[["county", "CBSA Code", "CBSA Title", "Metropolitan/Micropolitan Statistical Area"]].rename(
        columns={"CBSA Code": "cbsa", "CBSA Title": "cbsa_title",
                 "Metropolitan/Micropolitan Statistical Area": "cbsa_type"})
    return cw[cw.cbsa_type.str.startswith("Metropolitan")]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    cw = county_to_metro()
    cw.to_csv(PROCESSED / "county_to_metro_2023.csv", index=False)
    print("metro counties", len(cw), "metros", cw.cbsa.nunique())

    rows = []
    for st in STATES:
        t = pd.DataFrame({"unemp": fred(st + "UR").groupby("year").v.mean(),
                          "hpi": fred(st + "STHPI").groupby("year").v.mean()})
        t["hpi_growth"] = t.hpi.pct_change() * 100
        t["unemp_change"] = t.unemp.diff()
        t["state_abbr"] = st
        t["state"] = FIPS[st]
        rows.append(t.reset_index())
    ds = pd.concat(rows)
    ds = ds[(ds.year >= 2006) & (ds.year <= 2026)]
    ds.to_csv(TABLES / "drivers_state_year.csv", index=False)

    nat = pd.DataFrame({"mortgage_rate": fred("MORTGAGE30US").groupby("year").v.mean(),
                        "us_unemp": fred("UNRATE").groupby("year").v.mean(),
                        "fed_funds": fred("FEDFUNDS").groupby("year").v.mean(),
                        "us_hpi": fred("USSTHPI").groupby("year").v.mean()})
    nat["us_hpi_growth"] = nat.us_hpi.pct_change() * 100
    nat["mortgage_rate_change"] = nat.mortgage_rate.diff()
    # Net share of banks tightening mortgage standards: prime series to 2014, then GSE eligible
    nat["sloos_tightening"] = pd.concat([fred("DRTSPM"), fred("SUBLPDHMSENQ")]).groupby("year").v.mean()
    nat.loc[2006:2026].to_csv(TABLES / "drivers_national_year.csv")


if __name__ == "__main__":
    main()
