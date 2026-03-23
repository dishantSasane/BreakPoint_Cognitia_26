# Credit Risk Model — 14 Bugs Explained

---

### Bug #1 — Wrong Import Module for SimpleImputer

The code tried to import `SimpleImputer` from `sklearn.preprocessing`. That module doesn't have it. It lives in `sklearn.impute`. The notebook crashes the moment you run the first cell.

```python
# BROKEN
from sklearn.preprocessing import SimpleImputer

# FIXED
from sklearn.impute import SimpleImputer
```

---

### Bug #2 — Wrong File Path for the Dataset

The CSV was being loaded from a path that doesn't exist. The folder is wrong and the filename has an extra underscore at the start (`_credit_risk_dataset` instead of `credit_risk_dataset`).

```python
# BROKEN
df = pd.read_csv('../../datasets/_credit_risk_dataset.csv')

# FIXED
df = pd.read_csv('credit_risk_dataset.csv')
```

---

### Bug #3 — `loan_status_final` Is a Leaked Feature (correlation = 0.999)

This column records whether a loan was ultimately repaid or defaulted — information that only exists after the loan closes. A new loan applicant hasn't repaid or defaulted yet, so this data would never be available at prediction time. Including it means the model is reading the answer instead of learning to predict it.

```python
# FIXED
df = df.drop(columns=['loan_status_final'])
```

---

### Bug #4 — `repayment_flag` Is a Leaked Feature (correlation = 0.966)

Same problem as Bug #3. This flag encodes whether repayment occurred — a post-event outcome. At the time someone applies for a loan, this value doesn't exist yet. The model was using future information to make predictions.

```python
# FIXED
df = df.drop(columns=['repayment_flag'])
```

---

### Bug #5 — `last_payment_status` Is Literally the Target (correlation = 1.000)

This column has a perfect correlation of 1.0 with `target_flag`. It encodes the exact same outcome in a different format. The model wasn't learning anything about credit risk — it was just reading this one column and outputting the answer directly.

```python
# FIXED
df = df.drop(columns=['last_payment_status'])
```

---

### Bug #6 — Random Noise Columns Included as Features

`random_score_1` and `random_score_2` are random numbers. Their correlation with the target is 0.003 and 0.019 — essentially zero. They add no predictive signal, inflate the feature space, and can cause the model to overfit to meaningless patterns.

```python
# FIXED
df = df.drop(columns=['random_score_1', 'random_score_2'])
```

---

### Bug #7 — `duplicate_feature` Is 99.96% Identical to `person_age`

Out of 13,266 rows, only 5 values differ between `duplicate_feature` and `person_age`. Including both inflates the apparent importance of age and introduces multicollinearity that destabilises linear models.

```python
# FIXED
df = df.drop(columns=['duplicate_feature'])
```

---

### Bug #8 — `employment_type` Has Inconsistent Category Names

The same categories were entered with different casing and formatting, so Python treated them as separate groups:

```
'employed'  and  'Employed'      → same thing, treated as different
'self_emp'  and  'Self-employed' → same thing, treated as different
```

This caused the one-hot encoder to create 4 columns instead of 2, with duplicate columns representing the same people.

```python
# FIXED
df['employment_type'] = df['employment_type'].str.lower().str.strip()
df['employment_type'] = df['employment_type'].replace({'self-employed': 'self_emp'})
```

---

### Bug #9 — Preprocessor Was Fit on Training and Test Data Together

The scaler was fitted on the combined train and test set. This means the scaling parameters (mean, standard deviation) were calculated using test data — information the model should never have seen during training. Every metric reported after this is slightly inflated as a result.

```python
# BROKEN
X_combined = pd.concat([X_train, X_test])
X_processed = preprocessor.fit_transform(X_combined)

# FIXED
X_train_proc = preprocessor.fit_transform(X_train)  # fit only on train
X_test_proc  = preprocessor.transform(X_test)        # apply only, no fitting
```

---

### Bug #10 — Hyperparameters Were Selected by Evaluating on the Test Set

The code looped through different tree depths and picked the best one based on which scored highest on `y_test`. The test set is supposed to be untouched until final evaluation. Using it to make training decisions means the chosen model is overfitted to that specific test data and will perform worse on truly unseen data.

```python
# BROKEN
for depth in [5, 10, 15, 20, 25, 30]:
    model.fit(X_train, y_train)
    score = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])  # wrong

# FIXED
cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
```

---

### Bug #11 — Decision Threshold Was Tuned on the Test Set

After training, the code scanned 16 different threshold values and chose the one with the best F1 score — measured on `y_test`. Scanning many thresholds against the test set is guaranteed to find one that looks good by chance. The reported F1 is not a reliable estimate of real-world performance.

```python
# BROKEN
for threshold in np.arange(0.1, 0.9, 0.05):
    f1 = f1_score(y_test, (y_proba >= threshold).astype(int))  # wrong

# FIXED — tune on a validation split from training data only
precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_proba)
best_threshold = thresholds[np.argmax(f1_scores)]
```

---

### Bug #12 — Mean Imputation Used on Skewed Financial Data

Missing values in `annual_inc`, `loan_amt`, and similar columns were filled with the column mean. Financial data is right-skewed — a small number of high earners pull the mean well above the typical value, causing missing entries to be replaced with an unrealistically high number. Median is the correct strategy because it is not affected by outliers.

```python
# BROKEN
SimpleImputer(strategy='mean')

# FIXED
SimpleImputer(strategy='median')
```

---

### Bug #13 — `person_age` Contains Outliers Up to 999

Seven records had ages above 100, with the maximum being 999. These are data entry errors. When the scaler sees ages ranging from 20 to 999, it compresses every legitimate age into a tiny range, making the feature almost meaningless to the model.

```python
# FIXED
df['person_age'] = df['person_age'].clip(upper=100)
```

---

### Bug #14 — Accuracy Used as the Primary Metric on Imbalanced Data

The dataset is 96% non-default and 4% default. A model that predicts "no default" for every single applicant — without learning anything — scores 96% accuracy. Reporting accuracy here creates a false impression of model quality. The correct primary metric is ROC-AUC, which measures how well the model ranks defaulters above non-defaulters and is not influenced by class imbalance.

```
A dummy model that always predicts 0:
  Accuracy        → 96%  (looks great, means nothing)
  Defaults caught →   0  (completely useless)
```

```python
# FIXED — use ROC-AUC as primary metric
roc_auc = roc_auc_score(y_test, y_test_proba)  # primary
recall  = recall_score(y_test, y_test_pred)     # secondary
f1      = f1_score(y_test, y_test_pred)         # secondary
```
