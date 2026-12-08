"""Helpers shared by both download scripts: applicant groups and the slim extract."""
import numpy as np
import pandas as pd

from src import config


def assign_group(eth, race1, other_races_blank, hispanic_codes):
    """Return 'black', 'white', 'hispanic' or None for each applicant.

    eth, race1: applicant ethnicity and first race code (strings).
    other_races_blank: True where race fields 2 to 5 are all empty (single race).
    """
    hispanic = eth.isin(hispanic_codes)
    non_hispanic = eth == "2"
    group = np.select(
        [hispanic,
         non_hispanic & (race1 == "3") & other_races_blank,
         non_hispanic & (race1 == "5") & other_races_blank],
        ["hispanic", "black", "white"],
        default=None,
    )
    return pd.Series(group, index=eth.index)


def blank(s):
    return s.isna() | (s.astype(str).str.strip() == "")


def to_num(s):
    return pd.to_numeric(s, errors="coerce")


def finish(df):
    """Keep the three groups and the shared columns, in a fixed order."""
    df = df[df["group"].notna()]
    return df[config.EXTRACT_COLUMNS]
