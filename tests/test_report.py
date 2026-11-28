"""End-to-end checks on the real dataset (data/employees.csv).

These pin the headline numbers HR sees in the report. If the data or a
calculation changes, these tests fail so the change is noticed and checked
on purpose. Update the expected numbers only when the change is intended.
"""

import subprocess
import sys

import pytest

from load_data import clean_employee_data, load_employee_data
from metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture(scope="module")
def real_data():
    return clean_employee_data(load_employee_data("data/employees.csv"))


def test_real_data_shape(real_data):
    assert len(real_data) == 30
    assert real_data["employee_id"].is_unique


def test_real_overall_attrition(real_data):
    # 13 of 30 employees left
    assert attrition_rate(real_data) == 43.33


def test_real_attrition_by_department(real_data):
    rates = attrition_by_department(real_data).set_index("department")["attrition_rate"]
    assert rates.to_dict() == {
        "Sales": 60.0,
        "Support": 60.0,
        "Operations": 40.0,
        "HR": 40.0,
        "IT": 40.0,
        "Finance": 20.0,
    }


def test_real_attrition_by_overtime(real_data):
    rates = attrition_by_overtime(real_data).set_index("overtime")["attrition_rate"]
    assert rates.to_dict() == {"No": 0.0, "Yes": 100.0}


def test_real_average_income(real_data):
    income = average_income_by_attrition(real_data).set_index("attrition")["avg_monthly_income"]
    assert income.to_dict() == {"No": 6311.76, "Yes": 4415.38}


def test_real_satisfaction_summary(real_data):
    result = satisfaction_summary(real_data).set_index("job_satisfaction")
    assert result["attrition_rate"].to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
    assert result["share_of_leavers"].to_dict() == {1: 15.38, 2: 84.62, 3: 0.0, 4: 0.0}


def test_report_script_runs():
    """The main script runs from the project folder and prints every section."""
    completed = subprocess.run(
        [sys.executable, "src/analyze_attrition.py"],
        capture_output=True,
        text=True,
        check=True,
    )
    for section in [
        "Overall Attrition Rate",
        "Attrition by Department",
        "Attrition by Overtime",
        "Average Monthly Income by Attrition",
        "Job Satisfaction Summary",
    ]:
        assert section in completed.stdout
    assert "43.33%" in completed.stdout
