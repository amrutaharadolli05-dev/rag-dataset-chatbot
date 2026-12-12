"""Step 2: load and clean the FAQ dataset."""
import pandas as pd


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV or JSON file and clean it (empty values, duplicates, whitespace)."""
    if path.lower().endswith(".json"):
        df = pd.read_json(path)
    else:
        df = pd.read_csv(path)

    # Normalise column names so "Question"/"question " both work
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"question", "answer"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns {required}, found {list(df.columns)}")

    df = df[["question", "answer"]]
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    # Treat blank strings / 'nan' as missing, then drop them
    df = df.replace({"": None, "nan": None}).dropna()
    df = df.drop_duplicates().reset_index(drop=True)
    return df
