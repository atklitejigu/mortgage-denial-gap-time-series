"""Load one year of the slim HMDA extract and build the model variables.

Used by estimate_national.py and estimate_areas.py so both use identical controls.
"""
import numpy as np
import pandas as pd

from src.config import EXTRACT

DTYPES = {"year": "int16", "lender": "string", "county": "string", "state": "string",
          "group": "string", "denied": "int8", "loan_type": "string", "income_k": "float32",
          "loan_amount_k": "float32", "dti": "string", "cltv": "float32"}

# Loan to value bins used in the full model (2018 onward, when HMDA reports it)
CLTV_EDGES = [0, 60, 70, 75, 80, 85, 90, 95, 97, 100, 250]

# Basic model: within lender and county, comparing applicants with similar income and loan size
BASIC = "denied ~ black + hisp | lender + county + inc_bin + lti_bin + loan_type"
# Full model: adds debt to income and loan to value (2018 onward)
FULL = "denied ~ black + hisp | lender + county + inc_bin + lti_bin + loan_type + dti + cltv_bin"


def load_year(year, county_to_metro=None):
    """Return decided applications for one year with model variables.

    Rows with missing or zero income or loan amount are dropped (they cannot be binned).
    Income and loan to income bins are 20 quantiles computed within the year, so they
    adjust for income growth over time. If county_to_metro is given, a cbsa column is added.
    """
    d = pd.read_csv(EXTRACT / f"{year}.csv.gz", dtype=DTYPES)
    d = d[(d.income_k > 0) & (d.loan_amount_k > 0)].copy()
    d["black"] = (d.group == "black").astype("int8")
    d["hisp"] = (d.group == "hispanic").astype("int8")
    d["inc_bin"] = pd.qcut(np.log(d.income_k.astype("float64")), 20,
                           labels=False, duplicates="drop").astype("int8")
    lti = (d.loan_amount_k / d.income_k).clip(upper=20)
    d["lti_bin"] = pd.qcut(lti, 20, labels=False, duplicates="drop").astype("int8")
    d["cltv_bin"] = pd.cut(d.cltv, CLTV_EDGES, labels=False)
    if county_to_metro is not None:
        d = d.merge(county_to_metro[["county", "cbsa"]], on="county", how="left")
    # pyfixest needs an explicit dtype for fixed effect columns (a merge can leave object dtype)
    for c in ["county", "lender", "loan_type", "state", "dti"] + (["cbsa"] if "cbsa" in d else []):
        d[c] = d[c].astype("string")
    return d
