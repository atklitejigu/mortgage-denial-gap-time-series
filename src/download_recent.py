"""Step 1b: HMDA 2018 to 2025 from the FFIEC Data Browser, one state at a time.

Same sample as the historic files: home purchase, first lien, owner occupied,
site built, 1 to 4 units, not business purpose, not reverse or open end,
decided applications (originated, approved but not accepted, denied) from Black,
White and Hispanic applicants. Keeps debt to income and combined loan to value,
which HMDA reports from 2018.

Each state file is extracted to data/extract/parts/ and deleted; when a year's
states are done they are combined into data/extract/<year>.csv.gz. Finished
pieces are skipped, so the script can be stopped and rerun.

Run: python3 -m src.download_recent            (all years)
     python3 -m src.download_recent 2024 2025  (some years)
"""
import sys
import time
import urllib.request

import pandas as pd

from src import config
from src.extract_common import assign_group, blank, finish, to_num

COLS = ["activity_year", "lei", "state_code", "county_code", "action_taken", "loan_type",
        "lien_status", "occupancy_type", "construction_method", "total_units",
        "business_or_commercial_purpose", "open-end_line_of_credit", "reverse_mortgage",
        "loan_amount", "income", "debt_to_income_ratio", "loan_to_value_ratio",
        "applicant_ethnicity-1", "applicant_race-1", "applicant_race-2", "applicant_race-3",
        "applicant_race-4", "applicant_race-5"]
HISPANIC = ["1", "11", "12", "13", "14"]
PARTS = config.EXTRACT / "parts"


def fetch(year, state):
    config.RAW.mkdir(parents=True, exist_ok=True)
    path = config.RAW / f"{year}_{state}.csv"
    if path.exists():
        return path
    tmp = path.with_suffix(".part")
    url = config.RECENT_URL.format(state=state, year=year)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            tmp.rename(path)
            return path
        except Exception as e:  # network hiccup: wait and retry
            print(f"    retry {attempt + 1} after error: {e}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {year} {state}")


def extract(year, path):
    d = pd.read_csv(path, usecols=COLS, dtype=str)
    keep = (d["action_taken"].isin(["1", "2", "3"]) & (d["lien_status"] == "1")
            & (d["occupancy_type"] == "1") & (d["construction_method"] == "1")
            & d["total_units"].isin(["1", "2", "3", "4"])
            & (d["business_or_commercial_purpose"] != "1")
            & (d["open-end_line_of_credit"] != "1") & (d["reverse_mortgage"] != "1"))
    d = d[keep]
    others = (blank(d["applicant_race-2"]) & blank(d["applicant_race-3"])
              & blank(d["applicant_race-4"]) & blank(d["applicant_race-5"]))
    cltv = to_num(d["loan_to_value_ratio"])
    out = pd.DataFrame({
        "year": year,
        "lender": d["lei"],
        "county": d["county_code"].str.zfill(5),
        "state": d["county_code"].str.zfill(5).str[:2],
        "group": assign_group(d["applicant_ethnicity-1"], d["applicant_race-1"], others, HISPANIC),
        "denied": (d["action_taken"] == "3").astype(int),
        "loan_type": d["loan_type"],
        "income_k": to_num(d["income"]),
        "loan_amount_k": to_num(d["loan_amount"]) / 1000,
        "dti": d["debt_to_income_ratio"].where(~d["debt_to_income_ratio"].isin(["Exempt", "NA"])),
        "cltv": cltv.where(cltv.between(0, 250)),
    })
    return finish(out)


def main(years):
    PARTS.mkdir(parents=True, exist_ok=True)
    for year in years:
        final = config.EXTRACT / f"{year}.csv.gz"
        if final.exists():
            print(f"{year}: already extracted, skipping")
            continue
        for i, state in enumerate(config.STATES, 1):
            part = PARTS / f"{year}_{state}.csv.gz"
            if part.exists():
                continue
            raw = fetch(year, state)
            df = extract(year, raw)
            df.to_csv(part, index=False, compression="gzip")
            raw.unlink()
            print(f"{year} {state} ({i}/{len(config.STATES)}): {len(df):,} rows")
        files = [PARTS / f"{year}_{s}.csv.gz" for s in config.STATES]
        df = pd.concat([pd.read_csv(f, dtype={"county": str, "state": str, "loan_type": str,
                                              "dti": str}) for f in files], ignore_index=True)
        df.to_csv(final, index=False, compression="gzip")
        for f in files:
            f.unlink()
        print(f"{year}: saved {final.name}: {len(df):,} rows; "
              + ", ".join(f"{g} {n:,}" for g, n in df["group"].value_counts().items()))


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or config.RECENT_YEARS
    main(years)
