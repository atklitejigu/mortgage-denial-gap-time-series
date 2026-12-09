"""Checks the applicant group rules and both extract functions on small made up files.

Run: python3 -m pytest -q
"""
import io
import zipfile

import pandas as pd

from src import download_historic, download_recent
from src.extract_common import assign_group, blank


def test_groups():
    eth = pd.Series(["2", "2", "1", "2", "2", "3"])
    race = pd.Series(["3", "5", "5", "3", "2", "5"])
    single = pd.Series([True, True, True, False, True, True])
    got = assign_group(eth, race, single, ["1"]).fillna("none").tolist()
    assert got == ["black", "white", "hispanic", "none", "none", "none"]


def test_historic_extract(tmp_path):
    rows = [  # purchase, site built, denied, Black / originated, White / refinance (dropped)
        dict(as_of_year="2010", respondent_id="123", agency_code="5", loan_type="2",
             property_type="1", loan_purpose="1", loan_amount_000s="200", action_taken="3",
             state_code="51", county_code="13", applicant_ethnicity="2", applicant_race_1="3",
             applicant_race_2="", applicant_race_3="", applicant_race_4="", applicant_race_5="",
             applicant_income_000s="80", owner_occupancy="1", lien_status="1"),
        dict(as_of_year="2010", respondent_id="123", agency_code="5", loan_type="1",
             property_type="1", loan_purpose="1", loan_amount_000s="300", action_taken="1",
             state_code="51", county_code="13", applicant_ethnicity="2", applicant_race_1="5",
             applicant_race_2="", applicant_race_3="", applicant_race_4="", applicant_race_5="",
             applicant_income_000s="120", owner_occupancy="1", lien_status="1"),
        dict(as_of_year="2010", respondent_id="123", agency_code="5", loan_type="1",
             property_type="1", loan_purpose="3", loan_amount_000s="300", action_taken="1",
             state_code="51", county_code="13", applicant_ethnicity="2", applicant_race_1="5",
             applicant_race_2="", applicant_race_3="", applicant_race_4="", applicant_race_5="",
             applicant_income_000s="120", owner_occupancy="1", lien_status="1"),
    ]
    z = tmp_path / "t.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("t.csv", pd.DataFrame(rows).to_csv(index=False))
    df = download_historic.extract(2010, z)
    assert len(df) == 2
    assert df["group"].tolist() == ["black", "white"]
    assert df["denied"].tolist() == [1, 0]
    assert df["county"].iloc[0] == "51013"


def test_recent_extract(tmp_path):
    base = {"activity_year": "2022", "lei": "ABC", "state_code": "VA", "county_code": "51013",
            "action_taken": "3", "loan_type": "1", "lien_status": "1", "occupancy_type": "1",
            "construction_method": "1", "total_units": "1", "business_or_commercial_purpose": "2",
            "open-end_line_of_credit": "2", "reverse_mortgage": "2", "loan_amount": "405000",
            "income": "95", "debt_to_income_ratio": "36", "loan_to_value_ratio": "95.5",
            "applicant_ethnicity-1": "2", "applicant_race-1": "3", "applicant_race-2": "",
            "applicant_race-3": "", "applicant_race-4": "", "applicant_race-5": ""}
    manufactured = dict(base, construction_method="2")
    hispanic = dict(base, **{"applicant_ethnicity-1": "11", "action_taken": "1"})
    p = tmp_path / "s.csv"
    pd.DataFrame([base, manufactured, hispanic]).to_csv(p, index=False)
    df = download_recent.extract(2022, p)
    assert df["group"].tolist() == ["black", "hispanic"]
    assert df["loan_amount_k"].iloc[0] == 405
    assert df["state"].iloc[0] == "51"


def test_recent_rich_extract(tmp_path):
    from src import download_recent_rich
    base = {"activity_year": "2022", "lei": "ABC", "state_code": "VA", "county_code": "51013",
            "action_taken": "3", "loan_type": "1", "lien_status": "1", "occupancy_type": "1",
            "construction_method": "1", "total_units": "1", "business_or_commercial_purpose": "2",
            "open-end_line_of_credit": "2", "reverse_mortgage": "2", "loan_amount": "405000",
            "income": "95", "debt_to_income_ratio": "36", "loan_to_value_ratio": "95.5",
            "applicant_ethnicity-1": "2", "applicant_race-1": "3", "applicant_race-2": "",
            "applicant_race-3": "", "applicant_race-4": "", "applicant_race-5": "",
            "census_tract": "51013100100", "property_value": "425000", "loan_term": "360",
            "conforming_loan_limit": "C", "interest_only_payment": "2", "balloon_payment": "2",
            "negative_amortization": "2", "other_nonamortizing_features": "2",
            "applicant_age": "25-34", "applicant_sex": "1", "co-applicant_age": "9999",
            "submission_of_application": "1", "initially_payable_to_institution": "1",
            "preapproval": "2", "aus-1": "1", "applicant_credit_score_type": "1",
            "tract_minority_population_percent": "40.5", "tract_to_msa_income_percentage": "110",
            "tract_median_age_of_housing_units": "35", "tract_owner_occupied_units": "900",
            "ffiec_msa_md_median_family_income": "150000"}
    manufactured = dict(base, construction_method="2")
    joint = dict(base, **{"co-applicant_age": "35-44", "balloon_payment": "1"})
    p = tmp_path / "s.csv"
    pd.DataFrame([base, manufactured, joint]).to_csv(p, index=False)
    df = download_recent_rich.extract(2022, p)
    assert len(df) == 2
    assert df["property_value_k"].iloc[0] == 425
    assert df["coapp"].tolist() == [0, 1]
    assert df["nonstandard"].tolist() == [0, 1]
    assert df["age"].iloc[0] == "25-34"
