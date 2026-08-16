# Employee Attrition Prediction

HR analytics project - predicting which employees are likely to leave the
company based on things like job satisfaction, income, overtime, commute
distance, and how long since their last promotion. This is the kind of
model an HR team could actually use to flag at-risk employees early,
rather than finding out when someone hands in their notice.

## Dataset

`data/employee_attrition.csv` - 1000 employees. I generated this
(`generate_data.py`) in the style of the well-known IBM HR Analytics
Attrition dataset, since that one requires a Kaggle account to download.
Built it with a "risk score" under the hood (low satisfaction + overtime +
long commute + low pay all push risk up) so the relationships in the data
are realistic instead of pure noise, but I didn't make it too clean either
- real attrition is genuinely hard to predict, and the accuracy numbers
below reflect that.

## What I did

1. Loaded the data and checked overall attrition rate (~42.5% - higher
   than you'd see in a real company, but keeps the classes reasonably
   balanced for training).
2. Compared job satisfaction and income between people who stayed vs left
   with boxplots.
3. Encoded `OverTime` and `Attrition` as 0/1, one-hot encoded `Department`
   and `JobRole`.
4. Trained Logistic Regression and Random Forest, both with
   `class_weight='balanced'`.
5. Pulled feature importance from the Random Forest to see what the model
   actually leaned on.

## Results

- Logistic Regression: ~68% accuracy
- Random Forest: ~67% accuracy, ROC-AUC ~0.71

Not amazing, and that's honestly the point - attrition is a genuinely hard
thing to predict from a handful of features, real HR datasets usually land
somewhere in this range too. Job satisfaction, overtime, and income came
out as the strongest predictors, which lines up with intuition.

## Files

- `generate_data.py` - builds the synthetic HR dataset
- `attrition.py` - EDA, encoding, model training, feature importance
- `images/attrition_overview.png`, `images/feature_importance.png`,
  `images/confusion_matrix.png`

## Running it

```
pip install pandas numpy scikit-learn matplotlib seaborn
python generate_data.py
python attrition.py
```

## Next steps

- Try gradient boosting (XGBoost/LightGBM), usually squeezes out a bit
  more performance on tabular HR data
- Add tenure-in-role and manager-relationship features if you have them
- Look at SHAP values instead of just feature importance, gives a much
  clearer picture of why any individual employee was flagged as high-risk
