import pandas as pd

sets = {}
for n in ["train", "val", "test"]:
    d = pd.read_csv(f"splits_output/{n}.csv")
    d = d[["patient_id", "image_idx", "Treatment"]]
    d.to_csv(f"splits_output/{n}.csv", index=False)
    sets[n] = set(d["patient_id"])
    print(n, "- babies:", d["patient_id"].nunique(), "| images:", len(d),
          "| high:", int(d["Treatment"].sum()), "| low:", int((d["Treatment"] == 0).sum()))

print("overlap train/val:", len(sets["train"] & sets["val"]))
print("overlap train/test:", len(sets["train"] & sets["test"]))
print("overlap val/test:", len(sets["val"] & sets["test"]))