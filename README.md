# neocare-ai
AI-assisted screening for newborn jaundice with guidance in Urdu and English.
## Data & Splits
- **Source:** NeoJaundice dataset (Xuzhou Central Hospital; 745 babies, 2,235 images; CC0 licence; Figshare DOI: `10.6084/m9.figshare.22302559`).
- **Label:** `Treatment` (1 = high risk, 0 = low risk), which matches the rule blood > 12.9 mg/dL. 1,302 images are low risk and 933 are high risk.
- **Leakage prevention:** split by `patient_id` into `train.csv`, `val.csv` and `test.csv` (70/15/15), so all 3 photos of a newborn stay in one split. 0 patient overlap. `blood(mg/dL)` and `Treatment` are never used as model inputs.
- **Storage:** raw images are not on GitHub. The small split CSVs (image names and labels only) are in `splits_output/`.
- **Limitations:** screening aid only, not a medical diagnosis. One hospital, and photos include a colour card. Performance on ordinary phone photos is unverified.