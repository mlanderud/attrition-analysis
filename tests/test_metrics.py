import pandas as pd
from src.metrics import attrition_rate, attrition_by_department


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


import pytest
from src.metrics import attrition_by_overtime, satisfaction_summary
from src.load_data import clean_employee_data


def test_satisfaction_attrition_rate_uses_group_size():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "job_satisfaction": [1, 1, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    # Both score-1 employees left: 2 / 2 = 100%
    assert result.loc[1, "attrition_rate"] == 100.0
    # 1 of 3 score-4 employees left
    assert result.loc[4, "attrition_rate"] == 33.33
    # Share of all leavers: 2 of 3 leavers had score 1
    assert result.loc[1, "share_of_leavers"] == 66.67


def test_headcount_includes_rows_with_missing_employee_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None],
            "department": ["Sales", "Sales"],
            "attrition": ["Yes", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 2
    assert result.loc[0, "attrition_rate"] == 100.0


def test_attrition_rate_raises_on_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    with pytest.raises(ValueError):
        attrition_rate(df)


def make_raw(overtime, attrition):
    n = len(overtime)
    return pd.DataFrame(
        {
            "employee_id": list(range(1, n + 1)),
            "department": ["Sales"] * n,
            "age": [30] * n,
            "monthly_income": [5000] * n,
            "job_satisfaction": [3] * n,
            "overtime": overtime,
            "travel_frequency": ["rarely"] * n,
            "years_at_company": [2] * n,
            "attrition": attrition,
        }
    )


def test_cleaning_standardises_text_so_groups_are_not_split():
    cleaned = clean_employee_data(make_raw(["Yes", "yes", " YES "], ["Yes", "no", "No"]))
    result = attrition_by_overtime(cleaned)
    assert result["overtime"].tolist() == ["Yes"]
    assert set(cleaned["travel_frequency"]) == {"Rarely"}


def test_cleaning_rejects_unknown_attrition_status():
    with pytest.raises(ValueError):
        clean_employee_data(make_raw(["Yes", "No"], ["Yes", None]))
    with pytest.raises(ValueError):
        clean_employee_data(make_raw(["Yes", "No"], ["Yes", "Unknown"]))
