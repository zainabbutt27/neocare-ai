from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Change these paths only if your NeoJaundice folder is somewhere else
DATA_DIR = Path("NeoJaundice")
CSV_PATH = DATA_DIR / "chd_jaundice_published_2.csv"
IMG_DIR = DATA_DIR / "images"
OUT_DIR = Path("splits_output")

df = pd.read_csv(CSV_PATH)

# 1. Basic counts & missing data
print("Total rows:", len(df))
print("Columns:", list(df.columns))
print("Unique babies (patient_id):", df["patient_id"].nunique())
print("\nMissing values per column:")
print(df.isna().sum())

# 2. Check if every image file exists
df["image_path"] = df["image_idx"].apply(lambda x: str(IMG_DIR / str(x)))
missing_imgs = [p for p in df["image_path"] if not Path(p).exists()]
print("\nMissing image files:", len(missing_imgs))

# 3. Verify (blood >= 12.9) matches Treatment
df["calc_high_risk"] = (df["blood(mg/dL)"] >= 12.9).astype(int)
mismatches = df[df["calc_high_risk"] != df["Treatment"]]
print("\nMismatches between (blood >= 12.9) and Treatment:", len(mismatches))

# 4. Class balance
print("\nTreatment counts (0 = low, 1 = high):")
print(df["Treatment"].value_counts(dropna=False))

# 5. Split BY patient_id so all 3 photos of 1 baby stay together (70 / 15 / 15)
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

# 6. Save small split CSVs (no blood/Treatment leaked as features)
OUT_DIR.mkdir(exist_ok=True)
keep_cols = ["patient_id", "image_idx", "image_path", "Treatment"]
train_df[keep_cols].to_csv(OUT_DIR / "train.csv", index=False)
val_df[keep_cols].to_csv(OUT_DIR / "val.csv", index=False)
test_df[keep_cols].to_csv(OUT_DIR / "test.csv", index=False)

print("\nSaved:", len(train_df), "train,", len(val_df), "val,", len(test_df), "test rows")