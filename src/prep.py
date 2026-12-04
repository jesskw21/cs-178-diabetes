"""
shared data pipeline for the diabetes 130-us hospitals project.

every notebook should get its data from load_splits() in this file.
that way all four of us train and evaluate on the exact same cleaned
data and the exact same train / validation / test split, so our
results can be compared fairly in the report.

how to use it from a notebook inside notebooks/:
    import sys; sys.path.append("..")
    from src.prep import load_splits
    d = load_splits()
    xtr, ytr = d["X_train"], d["y_train"]   # fit models on this
    xva, yva = d["X_val"], d["y_val"]       # pick hyperparameters with this
    xte, yte = d["X_test"], d["y_test"]     # only use once, at the very end

do not change anything in here without telling the group, because it
changes everyone's numbers.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# fixed random seed so the split is identical on every laptop.
# if you change it, everyone's results change.
SEED = 178

# the csv is expected at data/diabetic_data.csv at the top of the repo
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "diabetic_data.csv"

# the target column "readmitted" has 3 values. we turn them into numbers:
# 0 = never readmitted, 1 = readmitted after more than 30 days,
# 2 = readmitted within 30 days (the clinically important class, only ~11% of rows)
LABEL_MAP = {"NO": 0, ">30": 1, "<30": 2}
CLASS_NAMES = ["NO", ">30", "<30"]

# discharge codes that mean the patient died or went to hospice
# (see data/IDS_mapping.csv). these patients can never be readmitted,
# so keeping them would just add noise. strack et al. 2014 removed them too.
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]

# columns that are real quantities. these get standardized (mean 0, std 1),
# which matters for knn, logistic regression and neural nets.
# every other column is treated as a category and one-hot encoded.
NUMERIC_COLS = [
    "age_num", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]


def icd9_group(code):
    """
    turn one raw icd-9 diagnosis code (like "428" or "250.83") into one of
    9 broad disease groups. there are ~700 distinct raw codes, which is way
    too many to one-hot encode, so we use the same grouping as the paper
    by strack et al. 2014 (cite this in the data description section).
    """
    # missing diagnosis gets its own group instead of being dropped
    if pd.isna(code) or code == "?":
        return "Missing"
    # codes starting with v or e are supplementary/external causes
    if code[0] in "VE":
        return "Other"
    x = float(code)
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    # every 250.xx code is some form of diabetes
    if int(x) == 250:
        return "Diabetes"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def load_clean(path=DATA_PATH):
    """
    read the raw csv and return a cleaned dataframe, one row per hospital
    visit. the label is in column "y". use this for exploration and figures.
    for training models use load_splits() instead.
    """
    # the dataset uses "?" for missing values, so tell pandas that
    df = pd.read_csv(path, na_values="?", low_memory=False)

    # step 1: remove rows that can't be used
    # patients who died or went to hospice (can't be readmitted)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    # only 3 rows have an invalid gender, not worth a category
    df = df[df["gender"] != "Unknown/Invalid"]

    # step 2: drop columns that don't help
    # encounter_id is just a row id. weight is 97% missing.
    # payer_code is insurance info (not clinical) and 40% missing.
    # examide and citoglipton have the same value in every row.
    # note: patient_nbr is kept here only because the split needs it,
    # it is never used as a feature.
    df = df.drop(columns=["encounter_id", "weight", "payer_code",
                          "examide", "citoglipton"])

    # step 3: age comes as text like "[70-80)". convert to the midpoint (75)
    # so models know 75 is older than 45, which one-hot encoding would lose
    df["age_num"] = df["age"].str.extract(r"\[(\d+)-").astype(float)[0] + 5
    df = df.drop(columns="age")

    # step 4: fill missing categories with an explicit label.
    # "missing" can itself be informative, so we keep those rows.
    df["race"] = df["race"].fillna("Unknown")
    df["medical_specialty"] = df["medical_specialty"].fillna("Missing")
    # medical_specialty has 70+ values, many very rare. keep the 15 most
    # common and lump the rest into "other" to avoid tons of tiny columns
    top = df["medical_specialty"].value_counts().index[:15]
    df.loc[~df["medical_specialty"].isin(top), "medical_specialty"] = "Other"
    # for these two lab tests, missing means the test was not done
    df["max_glu_serum"] = df["max_glu_serum"].fillna("None")
    df["A1Cresult"] = df["A1Cresult"].fillna("None")

    # step 5: collapse the ~700 raw diagnosis codes into 9 groups each
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].apply(icd9_group)

    # step 6: these id columns are codes (1 = emergency, 3 = elective, ...),
    # not amounts, so convert to strings so they get one-hot encoded
    # instead of treated as numbers
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        df[c] = df[c].astype(str)

    # step 7: turn the text label into 0 / 1 / 2
    df["y"] = df["readmitted"].map(LABEL_MAP)
    df = df.drop(columns="readmitted")
    return df.reset_index(drop=True)


def categorical_cols(df):
    """every column that is not numeric, not the label, and not the patient id."""
    return [c for c in df.columns if c not in NUMERIC_COLS + ["y", "patient_nbr"]]


def split_by_patient(df, test_frac=0.20, val_frac_of_rest=0.25, seed=SEED):
    """
    60% train / 20% validation / 20% test, split by patient (not by row).

    why: ~30% of rows are repeat visits by the same patient. if one patient
    were in both train and test, the model could memorize that person and
    the test score would look better than it really is. grouping by
    patient_nbr puts all of a patient's visits into exactly one split.
    describe this in the experimental setup section of the report.
    """
    # first cut: 20% of patients go to test, the other 80% stay
    outer = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, groups=df["patient_nbr"]))
    rest = df.iloc[rest_idx]
    # second cut: 25% of the remaining 80% = 20% of all data for validation
    inner = GroupShuffleSplit(n_splits=1, test_size=val_frac_of_rest, random_state=seed)
    tr_idx, va_idx = next(inner.split(rest, groups=rest["patient_nbr"]))
    return rest.iloc[tr_idx], rest.iloc[va_idx], df.iloc[test_idx]


def make_encoder(df):
    """
    builds the feature transformer: standardize numeric columns and one-hot
    encode categorical columns. it must be fit on the training set only,
    otherwise statistics from val/test (like their means) leak into training.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        # handle_unknown="ignore" means a category seen only in val/test
        # becomes all zeros instead of crashing
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols(df)),
    ])


def load_splits(path=DATA_PATH, seed=SEED):
    """
    the one function modeling notebooks should call. returns a dict with
    ready-to-use numpy arrays (186 features after encoding) plus the raw
    dataframes in case you want to look at specific rows (error analysis).
    """
    df = load_clean(path)
    train, val, test = split_by_patient(df, seed=seed)
    enc = make_encoder(df)
    feats = NUMERIC_COLS + categorical_cols(df)
    # fit_transform on train only, then just transform val and test
    X_train = enc.fit_transform(train[feats])
    return {
        "X_train": X_train.astype(np.float32), "y_train": train["y"].to_numpy(),
        "X_val": enc.transform(val[feats]).astype(np.float32), "y_val": val["y"].to_numpy(),
        "X_test": enc.transform(test[feats]).astype(np.float32), "y_test": test["y"].to_numpy(),
        # names of the 186 encoded columns, useful for feature importance plots
        "feature_names": enc.get_feature_names_out(),
        "encoder": enc, "df": df,
        # original rows for each split, same order as the arrays above
        "train_df": train, "val_df": val, "test_df": test,
    }
