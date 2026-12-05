import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42
DATA_PATH = "data/Data_Cortex_Nuclear.xls"
NON_FEATURE_COLS = ["class", "Genotype", "Treatment", "Behavior", "MouseID"]


def load_data(path=DATA_PATH):
    """Load the raw dataset (1080 rows)."""
    return pd.read_excel(path)


def get_features(df):
    """The 77 protein columns (drops class, Genotype, Treatment, Behavior, MouseID)."""
    return df.drop(columns=NON_FEATURE_COLS)


def get_regression_features(df, target="DYRK1A_N"):
    """Return protein features for regression, excluding the value being predicted."""
    return get_features(df).drop(columns=[target])


def get_groups(df):
    """Mouse number for GroupKFold: '309_1' -> '309'."""
    return df["MouseID"].str.split("_").str[0]


def make_preprocessor():
    """Median imputation + scaling. Put it inside a Pipeline so it is fitted on train folds only."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
