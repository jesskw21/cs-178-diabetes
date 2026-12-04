# CS 178 Project: Predicting Hospital Readmission (Diabetes 130-US Hospitals)

3-class classification: will a diabetic patient be readmitted within 30 days (`<30`), after 30 days (`>30`), or not at all (`NO`)?

## Setup (do this once)

1. Download the dataset from the UCI ML Repository (Diabetes 130-US Hospitals for Years 1999-2008) and put both CSVs in `data/`:
   ```
   data/diabetic_data.csv
   data/IDS_mapping.csv
   ```
   The CSVs are in `.gitignore`, so everyone needs their own copy.
2. Install packages: `pip install -r requirements.txt`
3. Open the notebooks from inside the `notebooks/` folder so the `..` paths work.

## Repo layout

```
src/prep.py              shared cleaning + split. everyone imports load_splits() from here
notebooks/01_eda.ipynb   data exploration, makes figures/fig1_eda.png
notebooks/02_baselines.ipynb   one untuned model of each type, validation scores
notebooks/03_*.ipynb     hyperparameter tuning, one notebook per person (to do)
figures/                 saved plots for the report
```

## Rules so our results are comparable

* **Always get data from `load_splits()`.** Don't re-clean or re-split on your own.
* **Don't change `src/prep.py` without telling the group.** It changes everyone's numbers.
* **Pick hyperparameters using the validation set only** (`X_val`, `y_val`).
* **Do not touch `X_test` / `y_test`** until the final evaluation. We run it once, together, with the best setting of each model.
* **Main metric is validation macro F1.** Also report accuracy and recall for each class.
* **Each person works in their own `03_` notebook** to avoid merge conflicts (notebooks merge badly in git).
* **Clear outputs before committing** if a notebook gets huge.

## Data decisions (already done in `src/prep.py`)

| Decision | Why |
|---|---|
| Removed patients who died or went to hospice (discharge ids 11, 13, 14, 19, 20, 21) | They can't be readmitted |
| Dropped `weight`, `payer_code`, `encounter_id`, `examide`, `citoglipton` | 97% missing / not clinical / an ID / constant |
| Age bracket to midpoint number | Keeps the order (75 > 45) |
| ~700 ICD-9 diagnosis codes to 9 groups | Same grouping as Strack et al. 2014 |
| Missing categories kept as their own value | Missing can itself be informative |
| 60/20/20 train/val/test **split by patient** | ~30% of rows are repeat patients; splitting by row would leak them into test |
| One-hot + standardize, fit on train only | Prevents val/test information leaking into training |

Result: 99,340 encounters, 186 features. Class balance: NO 53%, >30 36%, <30 11%.

## Baseline results (validation set, untuned)

| Model | Val acc | Val macro F1 | Recall <30 |
|---|---|---|---|
| Majority class | 0.529 | 0.231 | 0.000 |
| Nearest centroid | 0.466 | 0.396 | 0.421 |
| kNN (k=25) | 0.557 | 0.360 | 0.011 |
| Logistic regression | 0.577 | 0.385 | 0.029 |
| Logistic regression (balanced) | 0.495 | 0.433 | 0.401 |
| Decision tree (depth 8) | 0.567 | 0.379 | 0.014 |
| Random forest (200 trees) | 0.581 | 0.374 | 0.000 |
| MLP (64 hidden) | 0.580 | 0.396 | 0.030 |

If your `02_baselines` numbers match these, your setup is correct.

## To do

- [ ] Tune each model on validation (one `03_` notebook per person)
- [ ] Try `class_weight="balanced"` for every model that supports it
- [ ] Learning curves (accuracy vs amount of training data) for the appendix
- [ ] Final test-set evaluation of the best version of each model (once)
- [ ] Error analysis: do models miss the same patients?
- [ ] Find and read a published paper on this dataset (start with Strack et al. 2014)
- [ ] Write report sections: Summary, Data Description, Classifiers, Experimental Setup, Results, Insights, Contributions
