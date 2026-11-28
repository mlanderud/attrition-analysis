"""Tests for the attrition metrics in src/metrics.py.

Most tests use one small, made-up team of 10 employees. Every expected
number below was worked out by hand from that table, so a test failure
means a metric is calculating something different from what we expect.
"""

import pandas as pd
import pytest

from metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def employees():
    """10 employees, 4 of whom left (an overall attrition rate of 40%).

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             3500    Yes
    3   Sales       No        3             5000    No
    4   Sales       No        4             6000    No
    5   HR          Yes       1             4000    Yes
    6   HR          No        3             5500    No
    7   HR          No        4             7000    No
    8   IT          No        2             4500    Yes
    9   IT          No        3             8000    No
    10  IT          No        4             9000    No
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "department": ["Sales"] * 4 + ["HR"] * 3 + ["IT"] * 3,
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "No", "No", "No"],
            "job_satisfaction": [1, 2, 3, 4, 1, 3, 4, 2, 3, 4],
            "monthly_income": [3000, 3500, 5000, 6000, 4000, 5500, 7000, 4500, 8000, 9000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No", "No", "Yes", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# Overall attrition rate
# ---------------------------------------------------------------------------

def test_attrition_rate_matches_hand_calculation(employees):
    # 4 leavers out of 10 employees
    assert attrition_rate(employees) == 40.0


@pytest.mark.parametrize(
    "statuses, expected",
    [
        (["Yes", "Yes"], 100.0),  # everyone left
        (["No", "No"], 0.0),  # nobody left
        (["Yes", "No", "No"], 33.33),  # 1 / 3 is rounded to 2 decimal places
    ],
)
def test_attrition_rate_edge_values(statuses, expected):
    df = pd.DataFrame({"attrition": statuses})
    assert attrition_rate(df) == expected


def test_attrition_rate_raises_on_empty_data():
    with pytest.raises(ValueError, match="No employees"):
        attrition_rate(pd.DataFrame({"attrition": []}))


# ---------------------------------------------------------------------------
# Attrition by department
# ---------------------------------------------------------------------------

def test_attrition_by_department_values(employees):
    result = attrition_by_department(employees).set_index("department")

    assert result.loc["Sales", "employees"] == 4
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 50.0

    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33

    assert result.loc["IT", "employees"] == 3
    assert result.loc["IT", "leavers"] == 1
    assert result.loc["IT", "attrition_rate"] == 33.33


def test_attrition_by_department_columns_and_order(employees):
    result = attrition_by_department(employees)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]
    # Highest-risk department is listed first
    assert result["department"].iloc[0] == "Sales"
    assert result["attrition_rate"].is_monotonic_decreasing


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


# ---------------------------------------------------------------------------
# Attrition by overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_values(employees):
    result = attrition_by_overtime(employees).set_index("overtime")

    # 3 overtime workers, all 3 left
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0

    # 7 without overtime, 1 left
    assert result.loc["No", "employees"] == 7
    assert result.loc["No", "leavers"] == 1
    assert result.loc["No", "attrition_rate"] == 14.29


def test_attrition_by_overtime_columns(employees):
    result = attrition_by_overtime(employees)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


# ---------------------------------------------------------------------------
# Average monthly income
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_values(employees):
    result = average_income_by_attrition(employees).set_index("attrition")
    # Leavers: (3000 + 3500 + 4000 + 4500) / 4
    assert result.loc["Yes", "avg_monthly_income"] == 3750.0
    # Stayers: (5000 + 6000 + 5500 + 7000 + 8000 + 9000) / 6 = 6750
    assert result.loc["No", "avg_monthly_income"] == 6750.0


def test_average_income_is_rounded_to_cents():
    df = pd.DataFrame({"attrition": ["Yes"] * 3, "monthly_income": [1000, 1000, 1001]})
    result = average_income_by_attrition(df)
    assert result.loc[0, "avg_monthly_income"] == 1000.33


# ---------------------------------------------------------------------------
# Job satisfaction
# ---------------------------------------------------------------------------

def test_satisfaction_attrition_rate_uses_group_size(employees):
    result = satisfaction_summary(employees).set_index("job_satisfaction")

    # Score 1: 2 employees, both left
    assert result.loc[1, "total_employees"] == 2
    assert result.loc[1, "attrition_rate"] == 100.0
    # Score 2: 2 employees, both left
    assert result.loc[2, "attrition_rate"] == 100.0
    # Scores 3 and 4: nobody left
    assert result.loc[3, "attrition_rate"] == 0.0
    assert result.loc[4, "attrition_rate"] == 0.0


def test_satisfaction_share_of_leavers(employees):
    result = satisfaction_summary(employees).set_index("job_satisfaction")
    # 4 leavers in total: 2 had score 1 and 2 had score 2
    assert result.loc[1, "share_of_leavers"] == 50.0
    assert result.loc[2, "share_of_leavers"] == 50.0
    assert result["share_of_leavers"].sum() == 100.0


def test_satisfaction_share_is_zero_when_nobody_left():
    df = pd.DataFrame({"job_satisfaction": [1, 4], "attrition": ["No", "No"]})
    result = satisfaction_summary(df)
    assert result["share_of_leavers"].tolist() == [0.0, 0.0]


def test_satisfaction_summary_columns_and_order(employees):
    result = satisfaction_summary(employees)
    assert list(result.columns) == [
        "job_satisfaction",
        "total_employees",
        "leavers",
        "attrition_rate",
        "share_of_leavers",
    ]
    assert result["job_satisfaction"].tolist() == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Checks that apply to every breakdown table
# ---------------------------------------------------------------------------

BREAKDOWNS = [
    (attrition_by_department, "employees"),
    (attrition_by_overtime, "employees"),
    (satisfaction_summary, "total_employees"),
]


@pytest.mark.parametrize("metric, headcount_column", BREAKDOWNS)
def test_breakdown_totals_match_whole_company(employees, metric, headcount_column):
    """Splitting staff into groups must not lose or double-count anyone."""
    result = metric(employees)
    assert result[headcount_column].sum() == len(employees)
    assert result["leavers"].sum() == (employees["attrition"] == "Yes").sum()


@pytest.mark.parametrize("metric, headcount_column", BREAKDOWNS)
def test_breakdown_rates_are_valid_percentages(employees, metric, headcount_column):
    result = metric(employees)
    assert (result["leavers"] <= result[headcount_column]).all()
    assert result["attrition_rate"].between(0, 100).all()
