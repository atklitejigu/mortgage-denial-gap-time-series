"""Step 2: download the metro definitions and the credit condition drivers.

Saves raw files to data/drivers/:
  list1_2023.xlsx            Census county to metro (CBSA) delineation, July 2023
  fred_<SERIES>.csv          FRED series: national mortgage rate, unemployment and house
                             prices; Fed loan officer survey on mortgage standards; and
                             unemployment rate and house price index for every state;
                             inflation (CPI, PCE), GDP, income, sentiment, Treasury yields,
                             mortgage delinquency; state per capita income and real GDP
No API key is needed. Files already downloaded are skipped; failures are listed at the end.

Run: python3 -m src.download_drivers
"""
import time
import urllib.request

from src import config

OUT = config.ROOT / "data" / "drivers"
CENSUS = ("https://www2.census.gov/programs-surveys/metro-micro/geographies/"
          "reference-files/2023/delineation-files/list1_2023.xlsx")
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"

NATIONAL = {
    "MORTGAGE30US": "30 year fixed mortgage rate, weekly (Freddie Mac survey)",
    "UNRATE": "US unemployment rate, monthly",
    "USSTHPI": "FHFA all transactions house price index, US, quarterly",
    "FEDFUNDS": "Federal funds rate, monthly",
    "DRTSPM": "Loan officer survey: net % tightening, prime mortgages (to 2014)",
    "SUBLPDHMSENQ": "Loan officer survey: net % tightening, GSE eligible mortgages (2015 on)",
    "SUBLPDHMSKNQ": "Loan officer survey: net % tightening, government mortgages (2015 on)",
    # broader economy, added for the macro analysis
    "CPIAUCSL": "Consumer price index, all items, monthly",
    "CPILFESL": "Consumer price index, less food and energy (core), monthly",
    "PCEPI": "PCE price index, monthly",
    "PCEPILFE": "PCE price index, less food and energy (core), monthly",
    "GDPC1": "Real GDP, quarterly",
    "DSPIC96": "Real disposable personal income, monthly",
    "MEHOINUSA672N": "Real median household income, annual",
    "UMCSENT": "University of Michigan consumer sentiment, monthly",
    "GS10": "10 year Treasury yield, monthly",
    "GS2": "2 year Treasury yield, monthly",
    "DRSFRMACBS": "Delinquency rate, single family residential mortgages, all banks, quarterly",
}
# State series: unemployment rate, house price index, per capita personal income, real GDP
STATE_SUFFIXES = ("UR", "STHPI", "PCPI", "RGSP")


def get(url, path):
    if path.exists() and path.stat().st_size > 0:
        return True
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            path.write_bytes(data)
            return True
        except Exception as e:
            print(f"  retry {attempt + 1} for {path.name}: {e}")
            time.sleep(5 * (attempt + 1))
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    jobs = [(CENSUS, OUT / "list1_2023.xlsx")]
    jobs += [(FRED.format(sid=s), OUT / f"fred_{s}.csv") for s in NATIONAL]
    for st in config.STATES:
        for suffix in STATE_SUFFIXES:
            sid = f"{st}{suffix}"
            jobs.append((FRED.format(sid=sid), OUT / f"fred_{sid}.csv"))
    for i, (url, path) in enumerate(jobs, 1):
        ok = get(url, path)
        print(f"{i}/{len(jobs)} {path.name}: {'ok' if ok else 'FAILED'}")
        if not ok:
            failed.append(path.name)
        time.sleep(0.3)  # be gentle with FRED
    print(f"\nDone: {len(jobs) - len(failed)} of {len(jobs)} files.")
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
