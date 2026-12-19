from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "NeoJaundice"
IMG_DIR = DATA_DIR / "images"
OUT_DIR = BASE_DIR / "splits_output"

# Find the table file whether Windows hides .csv or .xlsx
csv_path = DATA_DIR / "chd_jaundice_published_2.csv"
xlsx_path = DATA_DIR / "chd_jaundice_published_2.xlsx"

if csv_path.exists():
    df = pd.read_csv(csv_path)
elif xlsx_path.exists():
    df = pd.read_excel(xlsx_path)
else:
    matches = list(DATA_DIR.glob("chd_jaundice_published_2*"))
    if not matches:
        raise FileNotFoundError(f"Could not find dataset file in {DATA_DIR}")
    df = pd.read_csv(matches[0]) if matches[0].suffix.lower() == ".csv" else pd.read_excel(matches[0])

print("Rows:", len(df))
print("Columns:", list(df.columns))
print("First 5 rows:\n", df.head())
print("Unique babies:", df["patient_id"].nunique())
print("Missing values:\n", df.isna().sum())

df["image_path"] = df["image_idx"].apply(lambda x: str(IMG_DIR / str(x)))
missing_imgs = [p for p in df["image_path"] if not Path(p).exists()]
print("Missing images:", len(missing_imgs))

df["calc_high_risk"] = (df["blood(mg/dL)"] > 12.9).astype(int)
mismatches = df[df["calc_high_risk"] != df["Treatment"]]
print("Mismatches vs Treatment:", len(mismatches))
print("Treatment counts:\n", df["Treatment"].value_counts(dropna=False))

gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
train_val_idx, test_idx = next(gss_test.split(df, groups=df["patient_id"]))
train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)

gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["patient_id"]))
train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

assert set(train_df["patient_id"]).isdisjoint(val_df["patient_id"])
assert set(train_df["patient_id"]).isdisjoint(test_df["patient_id"])
assert set(val_df["patient_id"]).isdisjoint(test_df["patient_id"])

OUT_DIR.mkdir(exist_ok=True)
cols = ["patient_id", "image_idx", "Treatment"]
train_df[cols].to_csv(OUT_DIR / "train.csv", index=False)
val_df[cols].to_csv(OUT_DIR / "val.csv", index=False)
test_df[cols].to_csv(OUT_DIR / "test.csv", index=False)
print("Saved train.csv, val.csv, test.csv to", OUT_DIR)
for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
    print(name, "- babies:", part["patient_id"].nunique(),
          "| images:", len(part),
          "| high:", int(part["Treatment"].sum()),
          "| low:", int((part["Treatment"] == 0).sum()))