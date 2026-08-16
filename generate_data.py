"""
Building a synthetic HR dataset in the style of the well-known IBM HR
Analytics attrition dataset - employees with age, income, satisfaction,
overtime, etc, and whether they left the company (attrition). Employees
with low satisfaction, low income, long commutes, and overtime are made
more likely to leave, so the model actually has real signal to learn.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(21)
n = 1000

departments = ["Sales", "Research", "HR"]
job_roles = {
    "Sales": ["Sales Executive", "Sales Representative"],
    "Research": ["Research Scientist", "Lab Technician"],
    "HR": ["HR Specialist"],
}

rows = []
for i in range(n):
    dept = rng.choice(departments, p=[0.45, 0.45, 0.10])
    role = rng.choice(job_roles[dept])
    age = int(rng.integers(20, 60))
    years_at_company = int(min(rng.integers(0, 25), age - 18))
    monthly_income = int(max(2500, rng.normal(6500, 3200) + years_at_company * 150))
    job_satisfaction = int(rng.integers(1, 5))  # 1-4
    work_life_balance = int(rng.integers(1, 5))
    distance_from_home = int(rng.integers(1, 30))
    overtime = rng.choice(["Yes", "No"], p=[0.3, 0.7])
    years_since_promotion = int(rng.integers(0, min(years_at_company, 10) + 1))
    num_companies_worked = int(rng.integers(0, 7))

    # build up a "risk score" so attrition isn't just random noise
    risk = 0
    risk += (5 - job_satisfaction) * 0.35
    risk += (5 - work_life_balance) * 0.25
    risk += 1.0 if overtime == "Yes" else 0
    risk += distance_from_home * 0.03
    risk += max(0, (5000 - monthly_income) / 2500)
    risk += years_since_promotion * 0.08
    risk -= years_at_company * 0.05  # more tenure = a bit more sticky

    prob_leave = 1 / (1 + np.exp(-(risk - 2.5)))
    attrition = "Yes" if rng.random() < prob_leave else "No"

    rows.append({
        "EmployeeID": i + 1,
        "Age": age,
        "Department": dept,
        "JobRole": role,
        "MonthlyIncome": monthly_income,
        "YearsAtCompany": years_at_company,
        "JobSatisfaction": job_satisfaction,
        "WorkLifeBalance": work_life_balance,
        "DistanceFromHome": distance_from_home,
        "OverTime": overtime,
        "YearsSincePromotion": years_since_promotion,
        "NumCompaniesWorked": num_companies_worked,
        "Attrition": attrition,
    })

df = pd.DataFrame(rows)
df.to_csv("data/employee_attrition.csv", index=False)
print(df.shape)
print(df["Attrition"].value_counts(normalize=True))
