import os, csv
from datasets import load_dataset
out = "data/imagenet_val_1000"; os.makedirs(out, exist_ok=True)
ds = load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True)

rows = []
for i, ex in enumerate(ds):
    if i >= 1000: break
    fn = f"val_{i:08d}.JPEG"
    ex["image"].convert("RGB").save(f"{out}/{fn}", "JPEG")
    rows.append((fn, int(ex["label"])))
with open(f"{out}/labels.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["filename", "label"])
    w.writerows(rows)
print("wrote", len(rows), "images + labels.csv")
