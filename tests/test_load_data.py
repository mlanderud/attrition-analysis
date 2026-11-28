"""Tests for loading and cleaning the employee data in src/load_data.py."""

import pandas as pd
import pytest

from load_data import REQUIRED_COLUMNS, clean_employee_data
from metrics import attrition_by_overtime


def make_raw(**overrides):
    """Build a small raw dataset (3 employees). Pass a column to override it."""
    data = {
        "employee_id": [1, 2, 3],
        "department": ["Sales", "HR", "IT"],
        "age": [30, 40, 50],
        "monthly_income": [4000, 5000, 6000],
        "job_satisfaction": [1, 3, 4],
        "overtime": ["Yes", "No", "No"],
        "travel_frequency": ["Frequent", "Rarely", "Occasional"],
        "years_at_company": [1, 5, 10],
        "attrition": ["Yes", "No", "No"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_clean_data_keeps_all_rows_and_column_names():
    raw = make_raw()
    cleaned = clean_employee_data(raw)
    assert len(cleaned) == len(raw)
    assert list(cleaned.columns) == list(raw.columns)


def test_clean_data_does_not_change_the_original_table():
    raw = make_raw(overtime=["yes", "No", "No"])
    clean_employee_data(raw)
    assert raw.loc[0, "overtime"] == "yes"


def test_missing_required_column_is_reported():
    raw = make_raw().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(raw)


def test_required_columns_match_the_real_csv():
    header = pd.read_csv("data/employees.csv", nrows=0).columns.tolist()
    assert header == REQUIRED_COLUMNS


def test_missing_values_get_documented_defaults():
    raw = make_raw(
        department=[None, "HR", "IT"],
        overtime=[None, "No", "No"],
        travel_frequency=[None, "Rarely", "Occasional"],
        job_satisfaction=[None, 3, 4],
        monthly_income=[None, 5000, 7000],
    )
    cleaned = clean_employee_data(raw)
    first = cleaned.loc[0]
    assert first["department"] == "Unknown"
    assert first["overtime"] == "No"
    assert first["travel_frequency"] == "Rarely"
    assert first["job_satisfaction"] == 3
    # Median of the known incomes (5000 and 7000)
    assert first["monthly_income"] == 6000


def test_text_is_standardised_so_groups_are_not_split():
    raw = make_raw(
        department=[" Sales", "Sales ", "Sales"],
        overtime=["Yes", "yes", " YES "],
        travel_frequency=["rarely", "RARELY", " Rarely"],
        attrition=["Yes", "no", " NO "],
    )
    cleaned = clean_employee_data(raw)
    assert set(cleaned["department"]) == {"Sales"}
    assert set(cleaned["travel_frequency"]) == {"Rarely"}
    assert cleaned["attrition"].tolist() == ["Yes", "No", "No"]
    assert attrition_by_overtime(cleaned)["overtime"].tolist() == ["Yes"]


@pytest.mark.parametrize("bad_value", [None, "", "Unknown", "Maybe"])
def test_unknown_attrition_status_is_rejected(bad_value):
    raw = make_raw(attrition=["Yes", bad_value, "No"])
    with pytest.raises(ValueError, match="employee_id: \\[2\\]"):
        clean_employee_data(raw)
