"""Step 1c: HMDA 2018 to 2025 again, keeping every applicant, loan and neighborhood
variable that public HMDA reports, for the robustness ladder (src/robustness.py).

Same sample and the same rows as download_recent.py; the slim extracts in data/extract/
are left untouched. Output: data/extract_rich/<year>.csv.gz

Variables added (all known at application, none decided by the lender's outcome):
  loan:        property value, loan term, conforming loan limit, interest only,
               balloon, negative amortization, other non amortizing features
  borrower:    applicant age, applicant sex, co-applicant present and age
  application: submitted directly or through a broker, initially payable to the
               institution, preapproval requested, automated underwriting system,
               credit score model used (the score itself is not public)
  area:        census tract, tract minority share, tract income relative to the
               metro, median age of housing, owner occupied units, metro median income

Interest rate, fees and denial reasons are left out on purpose: they exist only for
originated or denied loans, so controlling for them would bias the comparison.

Each state file is downloaded, extracted and deleted; finished pieces are skipped,
so the script can be stopped and rerun.

Run: python3 -m src.download_recent_rich            (2018 to 2025)
     python3 -m src.download_recent_rich 2024 2025  (some years)
"""
import sys

import pandas as pd

from src import config
from src.download_recent import COLS as BASE_COLS, HISPANIC, fetch
from src.extract_common import assign_group, blank, to_num

RICH = config.ROOT / "data" / "extract_rich"
PARTS = RICH / "parts"

EXTRA = ["census_tract", "property_value", "loan_term", "conforming_loan_limit",
         "interest_only_payment", "balloon_payment", "negative_amortization",
         "other_nonamortizing_features", "applicant_age", "applicant_sex", "co-applicant_age",
         "submission_of_application", "initially_payable_to_institution", "preapproval",
         "aus-1", "applicant_credit_score_type", "tract_minority_population_percent",
         "tract_to_msa_income_percentage", "tract_median_age_of_housing_units",
         "tract_owner_occupied_units", "ffiec_msa_md_median_family_income"]


def extract(year, path):
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in EXTRA if c not in header]
    if missing:
        print(f"    note: columns not in this file: {missing}")
    d = pd.read_csv(path, usecols=BASE_COLS + [c for c in EXTRA if c in header], dtype=str)
    for c in missing:
        d[c] = pd.NA
    keep = (d["action_taken"].isin(["1", "2", "3"]) & (d["lien_status"] == "1")
            & (d["occupancy_type"] == "1") & (d["construction_method"] == "1")
            & d["total_units"].isin(["1", "2", "3", "4"])
            & (d["business_or_commercial_purpose"] != "1")
            & (d["open-end_line_of_credit"] != "1") & (d["reverse_mortgage"] != "1"))
    d = d[keep]
    others = (blank(d["applicant_race-2"]) & blank(d["applicant_race-3"])
              & blank(d["applicant_race-4"]) & blank(d["applicant_race-5"]))
    cltv = to_num(d["loan_to_value_ratio"])
    pv = to_num(d["property_value"])
    term = to_num(d["loan_term"])
    cage = d["co-applicant_age"]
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
        "tract": d["census_tract"],
        "property_value_k": (pv / 1000).where(pv > 0),
        "loan_term": term.where(term.between(1, 600)),
        "conforming": d["conforming_loan_limit"],
        "nonstandard": ((d["interest_only_payment"] == "1") | (d["balloon_payment"] == "1")
                        | (d["negative_amortization"] == "1")
                        | (d["other_nonamortizing_features"] == "1")).astype(int),
        "age": d["applicant_age"].where(~d["applicant_age"].isin(["8888", "9999"])),
        "sex": d["applicant_sex"],
        "coapp": (~cage.isin(["9999"]) & cage.notna()).astype(int),
        "coapp_age": cage.where(~cage.isin(["8888", "9999"])),
        "channel": d["submission_of_application"],
        "payable": d["initially_payable_to_institution"],
        "preapproval": d["preapproval"],
        "aus": d["aus-1"],
        "score_model": d["applicant_credit_score_type"],
        "tract_minority_pct": to_num(d["tract_minority_population_percent"]),
        "tract_income_pct": to_num(d["tract_to_msa_income_percentage"]),
        "tract_housing_age": to_num(d["tract_median_age_of_housing_units"]),
        "tract_owner_units": to_num(d["tract_owner_occupied_units"]),
        "msa_median_income": to_num(d["ffiec_msa_md_median_family_income"]),
    })
    return out[out["group"].notna()]


def main(years):
    PARTS.mkdir(parents=True, exist_ok=True)
    for year in years:
        final = RICH / f"{year}.csv.gz"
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
        df = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
        df.to_csv(final, index=False, compression="gzip")
        for f in files:
            f.unlink()
        print(f"{year}: saved {final.name}: {len(df):,} rows")


if __name__ == "__main__":
    main([int(y) for y in sys.argv[1:]] or config.RECENT_YEARS)
