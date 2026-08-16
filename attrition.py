"""
Employee Attrition Prediction

HR analytics project - predicting which employees are at risk of leaving
based on satisfaction, income, overtime, commute distance, and tenure.
The kind of thing an HR team could actually use to flag at-risk employees
before they hand in their notice.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ------------------------------------------------------------------
# 1. Load the data
# ------------------------------------------------------------------
df = pd.read_csv("data/employee_attrition.csv")
print(df.shape)
print(df["Attrition"].value_counts(normalize=True))
print(df.head())

# ------------------------------------------------------------------
# 2. Quick look at what separates leavers from stayers
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.boxplot(data=df, x="Attrition", y="JobSatisfaction", ax=axes[0])
axes[0].set_title("Job satisfaction by attrition")
sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", ax=axes[1])
axes[1].set_title("Monthly income by attrition")
plt.tight_layout()
plt.savefig("images/attrition_overview.png", dpi=120)
plt.close()

# ------------------------------------------------------------------
# 3. Encode categorical columns
# ------------------------------------------------------------------
df["OverTime_enc"] = df["OverTime"].map({"Yes": 1, "No": 0})
df["Attrition_enc"] = df["Attrition"].map({"Yes": 1, "No": 0})
df = pd.get_dummies(df, columns=["Department", "JobRole"], drop_first=True)

# ------------------------------------------------------------------
# 4. Split into train/test
# ------------------------------------------------------------------
drop_cols = ["EmployeeID", "OverTime", "Attrition", "Attrition_enc"]
X = df.drop(columns=drop_cols)
y = df["Attrition_enc"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=1, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ------------------------------------------------------------------
# 5. Train a couple of models
# ------------------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000, class_weight="balanced")
log_reg.fit(X_train_s, y_train)
log_preds = log_reg.predict(X_test_s)

rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

print("\n--- Logistic Regression ---")
print(classification_report(y_test, log_preds, digits=3))

print("--- Random Forest ---")
print(classification_report(y_test, rf_preds, digits=3))
print("ROC-AUC:", roc_auc_score(y_test, rf_proba))

# ------------------------------------------------------------------
# 6. What's actually driving attrition, according to the model?
# ------------------------------------------------------------------
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
plt.figure(figsize=(7, 5))
importances.plot(kind="barh")
plt.title("Top features driving attrition predictions")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=120)
plt.close()

cm = confusion_matrix(y_test, rf_preds)
plt.figure(figsize=(4, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges", xticklabels=["Stay", "Leave"], yticklabels=["Stay", "Leave"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Random Forest confusion matrix")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=120)
plt.close()

print("\ndone")
