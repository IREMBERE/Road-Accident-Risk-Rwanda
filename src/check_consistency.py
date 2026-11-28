"""Recompute the headline numbers used in the report, slides and dashboard from the saved outputs.
Run from anywhere:  python src/check_consistency.py"""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; T = ROOT / "results" / "tables"
df = pd.read_csv(ROOT / "data" / "processed" / "rwanda_crashes_cleaned.csv"); g = "grievous_or_fatal"
def rate(m): s = df.loc[m, g]; return f"{s.mean()*100:.1f}% (n={len(s)})"
mo = df.vehicle_primary == "Motorcycle"
print("clean rows:", len(df), "| serious/fatal:", df[g].sum(), f"({df[g].mean()*100:.1f}%)")
for k, m in {"pedestrian hit": df.other_party == "Pedestrian", "car hit": df.other_party == "Car", "no helmet (riders)": mo & (df.helmet_worn == "No"),
             "helmet (riders)": mo & (df.helmet_worn == "Yes"), "dark night": df.lighting == "Dark night", "daylight": df.lighting == "Daylight",
             "rain": df.weather == "Rain", "clear": df.weather == "Clear", "alcohol": df.alcohol_suspected == "Yes", "Kigali": df.province == "Kigali City",
             "other provinces": df.province != "Kigali City", "20:00-23:59": df.hour >= 20, "10:00-15:59": df.hour.between(10, 15)}.items(): print(f"{k:22s}", rate(m))
print("\nTest-set results:"); print(pd.read_csv(T / "model_results_test.csv")[["model", "feature_set", "recall", "precision", "f1", "roc_auc"]].round(3).to_string(index=False))
print("\nBootstrap 95% CI:"); print(pd.read_csv(T / "bootstrap_ci.csv").to_string(index=False))
pv = pd.read_csv(T / "planted_vs_estimated.csv"); print("\nplanted vs estimated Spearman:", round(pv.planted.corr(pv.estimated, method="spearman"), 2))
