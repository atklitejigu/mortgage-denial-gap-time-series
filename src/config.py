"""Shared settings for the mortgage denial gap project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"            # downloads, deleted after extraction
EXTRACT = ROOT / "data" / "extract"    # slim loan level files, one per year
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

HISTORIC_YEARS = list(range(2007, 2018))   # CFPB historic files
RECENT_YEARS = list(range(2018, 2026))     # FFIEC Data Browser
YEARS = HISTORIC_YEARS + RECENT_YEARS

STATES = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
          "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
          "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
          "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY"]

# "All records" files: the first lien file on the same page holds originated loans only,
# so it has no denials. Filters for first lien, owner occupied, 1 to 4 family are applied here.
HISTORIC_URL = ("https://files.consumerfinance.gov/hmda-historic-loan-data/"
                "hmda_{year}_nationwide_all-records_labels.zip")
RECENT_URL = ("https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?"
              "states={state}&years={year}&actions_taken=1,2,3&loan_purposes=1")

# Columns kept in every yearly extract (same names and units in all years)
EXTRACT_COLUMNS = ["year", "lender", "county", "state", "group", "denied",
                   "loan_type", "income_k", "loan_amount_k", "dti", "cltv"]

# Applicant groups, mutually exclusive:
#   black     non Hispanic, single race Black
#   white     non Hispanic, single race White
#   hispanic  Hispanic of any race
GROUPS = ["black", "white", "hispanic"]
MIN_BLACK_APPS_METRO = 300   # metros below this many Black applications in a year are left out
