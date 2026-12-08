"""Step 1a: HMDA 2007 to 2017 from the CFPB historic files.

For each year: download the nationwide "all records" file (the first lien file on
CFPB's page holds originated loans only), keep first lien, owner occupied, home purchase applications on site built homes that reached a decision
(originated, approved but not accepted, denied) from Black, White and Hispanic
applicants, save a slim extract to data/extract/<year>.csv.gz, then delete the
download. Years already extracted are skipped, so the script can be rerun.

Run: python3 -m src.download_historic
"""
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from src import config
from src.extract_common import assign_group, blank, finish, to_num

COLS = ["as_of_year", "respondent_id", "agency_code", "loan_type", "property_type",
        "loan_purpose", "loan_amount_000s", "action_taken", "state_code", "county_code",
        "applicant_ethnicity", "applicant_race_1", "applicant_race_2", "applicant_race_3",
        "applicant_race_4", "applicant_race_5", "applicant_income_000s",
        "owner_occupancy", "lien_status"]


ALL_RECORDS_URL = ("https://files.consumerfinance.gov/hmda-historic-loan-data/"
                   "hmda_{year}_nationwide_all-records_labels.zip")


def download(year, url=None, tries=3):
    config.RAW.mkdir(parents=True, exist_ok=True)
    path = config.RAW / f"hmda_{year}.zip"
    if path.exists():
        return path
    tmp = path.with_suffix(".part")
    url = url or config.HISTORIC_URL.format(year=year)
    print(f"  downloading {url}")
    req = urllib.request.Request(url)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                while chunk := r.read(1 << 22):
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r  {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="", flush=True)
            print()
            tmp.rename(path)
            return path
        except Exception as e:  # temporary server or network error: wait and retry
            print(f"\n  retry {attempt + 1} after error: {e}")
            time.sleep(20 * (attempt + 1))
    return None


def extract(year, zip_path):
    parts = []
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            reader = pd.read_csv(f, usecols=COLS, dtype=str, chunksize=500_000)
            for chunk in reader:
                c = chunk[(chunk["loan_purpose"] == "1") & (chunk["property_type"] == "1")
                          & (chunk["owner_occupancy"] == "1") & (chunk["lien_status"] == "1")
                          & chunk["action_taken"].isin(["1", "2", "3"])]
                others = (blank(c["applicant_race_2"]) & blank(c["applicant_race_3"])
                          & blank(c["applicant_race_4"]) & blank(c["applicant_race_5"]))
                out = pd.DataFrame({
                    "year": year,
                    "lender": c["agency_code"] + "-" + c["respondent_id"].str.strip(),
                    "county": c["state_code"].str.zfill(2) + c["county_code"].str.zfill(3),
                    "state": c["state_code"].str.zfill(2),
                    "group": assign_group(c["applicant_ethnicity"], c["applicant_race_1"],
                                          others, ["1"]),
                    "denied": (c["action_taken"] == "3").astype(int),
                    "loan_type": c["loan_type"],
                    "income_k": to_num(c["applicant_income_000s"]),
                    "loan_amount_k": to_num(c["loan_amount_000s"]),
                    "dti": np.nan,
                    "cltv": np.nan,
                })
                parts.append(finish(out))
                print(f"\r  {year}: {sum(len(p) for p in parts):,} rows kept", end="", flush=True)
    print()
    return pd.concat(parts, ignore_index=True)


def main(years):
    config.EXTRACT.mkdir(parents=True, exist_ok=True)
    failed = []
    for year in years:
        out = config.EXTRACT / f"{year}.csv.gz"
        if out.exists():
            print(f"{year}: already extracted, skipping")
            continue
        print(f"{year}:")
        zip_path = download(year)
        if zip_path is None:
            print(f"  {year}: could not download; skipping for now")
            failed.append(year)
            continue
        df = extract(year, zip_path)
        df.to_csv(out, index=False, compression="gzip")
        zip_path.unlink()
        print(f"  saved {out.name}: {len(df):,} rows; "
              + ", ".join(f"{g} {n:,}" for g, n in df["group"].value_counts().items()))
    if failed:
        print(f"Years not downloaded: {failed}. Rerun later, or tell Claude.")


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or config.HISTORIC_YEARS
    main(years)
