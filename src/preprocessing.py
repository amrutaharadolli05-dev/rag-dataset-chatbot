"""Step 3: turn each dataset row into a searchable document."""
from typing import Dict, List

import pandas as pd


def build_documents(df: pd.DataFrame) -> List[Dict]:
    """One FAQ row = one document (short records need no further chunking).

    Each document keeps `source_id` (row number) so we can show sources later.
    """
    docs = []
    for i, row in df.iterrows():
        docs.append(
            {
                "source_id": int(i),
                "question": row["question"],
                "answer": row["answer"],
                "text": f"Question: {row['question']} Answer: {row['answer']}",
            }
        )
    return docs
