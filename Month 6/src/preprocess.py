from pathlib import Path
import logging
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

TARGET_COLUMN = "Price"
DROP_COLUMNS = ["Property_ID", TARGET_COLUMN]
NUMERIC_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Age", "Total_Rooms"]
CATEGORICAL_FEATURES = ["Location", "Property_Type", "Age_Bucket"]


def load_dataset(data_path: str | Path = "data/house_prices.csv") -> pd.DataFrame:
    """Load the real estate dataset from CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    df = pd.read_csv(path)
    logger.info("Loaded dataset from %s with shape %s", path, df.shape)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free domain features from raw property attributes."""
    engineered = df.copy()
    engineered["Total_Rooms"] = engineered["Bedrooms"] + engineered["Bathrooms"]
    engineered["Age_Bucket"] = pd.cut(
        engineered["Age"],
        bins=[-1, 5, 15, 30, 100],
        labels=["New", "Modern", "Mature", "Legacy"],
    ).astype(str)
    return engineered


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix X and target vector y."""
    missing_cols = [col for col in DROP_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET_COLUMN].astype(float)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )