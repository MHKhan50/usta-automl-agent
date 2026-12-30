"""Two example CSVs from scikit-learn's bundled datasets (no download), each with planted problems USTA should find:
breast_cancer.csv gets a record ID, a constant column and a leaked 'review_outcome' copy of the label;
diabetes.csv gets a patient ID repeated over two visits, to show the group split."""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes

here = Path(__file__).parent
bc = load_breast_cancer(as_frame=True).frame
bc.insert(0, "record_id", np.arange(100000, 100000 + len(bc)))
bc["site"] = "Glasgow"
bc["review_outcome"] = bc["target"].map({0: "malignant", 1: "benign"})
bc.loc[bc.sample(frac=0.05, random_state=1).index, "mean radius"] = np.nan
bc.rename(columns={"target": "benign"}).to_csv(here / "breast_cancer.csv", index=False)
db = load_diabetes(as_frame=True, scaled=False).frame
db.insert(0, "patient_id", np.arange(len(db)) // 2)
db.to_csv(here / "diabetes.csv", index=False)
print("wrote breast_cancer.csv and diabetes.csv")
