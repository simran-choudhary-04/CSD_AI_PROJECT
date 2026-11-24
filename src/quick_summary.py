import pandas as pd
from pathlib import Path
RUN = str(Path(__file__).resolve().parents[1] / "runs" / "f1_unet_r34_256_s42")

m = pd.read_csv(f"{RUN}/metrics.csv")
print("== metrics.csv: epochs 1-3 and 36-48 ==")
sel = m.epoch.isin([1, 2, 3] + list(range(36, 49)))
print(m.loc[sel, ["epoch", "train_dice", "val_dice", "epoch_time_sec", "lr"]].to_string(index=False))
late = m[m.epoch >= 41].val_dice
print("val_dice mean/std, epochs 41-60: %.4f / %.4f" % (late.mean(), late.std()))

p = pd.read_csv(f"{RUN}/val_preds_best.csv")
print("\n== val_preds_best.csv ==")
print("columns:", list(p.columns))
d = p["dice"]
print(d.describe().round(4).to_string())
print("Dice==0: %d | <0.1: %d | <0.5: %d | <0.7: %d | >=0.9: %d (of %d)"
      % ((d == 0).sum(), (d < 0.1).sum(), (d < 0.5).sum(), (d < 0.7).sum(), (d >= 0.9).sum(), len(d)))
print("mean Dice excluding Dice<0.1: %.4f" % d[d >= 0.1].mean())
print("\n12 worst:")
print(p.sort_values("dice").head(12).to_string(index=False))
for col in ["size_tercile", "touches_border"]:
    if col in p.columns:
        print(f"\nby {col}:")
        print(p.groupby(col)["dice"].agg(["count", "mean", "median"]).round(4).to_string())