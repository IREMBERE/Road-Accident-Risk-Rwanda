"""
SYNTHETIC road-crash dataset for Rwanda (educational use only).

Every record produced here is SIMULATED. None of it describes a real crash, person, road location or police record.
The patterns are built in on purpose from general road-safety knowledge (pedestrians and motorcyclists are most at
risk, night driving, speed, alcohol, no helmet, rain...). A model trained on this data can only rediscover the
assumptions written below; it shows that the analysis pipeline works, NOT how Rwanda's roads really behave.

Run:  python src/generate_synthetic_data.py      (writes data/raw/rwanda_road_crashes_SYNTHETIC.csv; same output every time, seed = 2026)
"""
import numpy as np
import pandas as pd

SEED = 2026
N = 3000                      # crashes before duplicates are added
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------- places (approximate centres)
# (province, district) -> weight ; sectors/towns with approximate centre coordinates (lat, lon)
KIGALI = {
    "Gasabo":     (0.40, {"Kimironko": (-1.9490, 30.1260), "Remera": (-1.9540, 30.1130), "Kacyiru": (-1.9380, 30.0650),
                          "Kimihurura": (-1.9520, 30.0900), "Gisozi": (-1.9100, 30.0600), "Jabana": (-1.8800, 30.1000)}),
    "Kicukiro":   (0.28, {"Gikondo": (-1.9760, 30.0750), "Kanombe": (-1.9680, 30.1350), "Niboye": (-1.9900, 30.0950),
                          "Kagarama": (-1.9940, 30.1100), "Gatenga": (-2.0100, 30.0800), "Nyarugunga": (-1.9800, 30.1500)}),
    "Nyarugenge": (0.32, {"Nyamirambo": (-1.9800, 30.0420), "Nyabugogo": (-1.9350, 30.0480), "Muhima": (-1.9420, 30.0560),
                          "Gitega": (-1.9560, 30.0600), "Nyakabanda": (-1.9680, 30.0560), "Kimisagara": (-1.9550, 30.0450)}),
}
KIGALI_ROADS = ["KN 3 Rd", "KN 5 Rd", "KN 1 Rd", "KN 2 St", "KG 7 Ave", "KG 11 Ave", "KK 15 Rd", "KK 509 St",
                "Kigali-Kayonza road (RN3)", "Kigali-Muhanga road (RN1)", "Kigali-Gatuna road (RN4)"]
KIGALI_ROAD_W = np.array([14, 12, 8, 6, 9, 8, 10, 5, 10, 9, 9], float)

OTHER = {   # province: (weight, {district: (weight, sector/town, lat, lon)}, corridor roads)
    "Southern": (0.12, {"Muhanga": (0.30, "Nyamabuye", -2.085, 29.755), "Huye": (0.30, "Ngoma", -2.597, 29.739),
                        "Nyanza": (0.20, "Busasamana", -2.352, 29.745), "Kamonyi": (0.20, "Runda", -2.020, 29.900)},
                 ["Kigali-Muhanga road (RN1)", "Muhanga-Huye road (RN1)", "Huye-Rusizi road"]),
    "Eastern":  (0.10, {"Rwamagana": (0.30, "Kigabiro", -1.949, 30.434), "Kayonza": (0.30, "Mukarange", -1.880, 30.640),
                        "Ngoma": (0.20, "Kibungo", -2.158, 30.540), "Nyagatare": (0.20, "Nyagatare", -1.300, 30.330)},
                 ["Kigali-Kayonza road (RN3)", "Kayonza-Rusumo road (RN3)", "Kayonza-Nyagatare road"]),
    "Northern": (0.08, {"Musanze": (0.45, "Muhoza", -1.499, 29.634), "Gicumbi": (0.55, "Byumba", -1.580, 30.070)},
                 ["Kigali-Gatuna road (RN4)", "Kigali-Musanze road", "Musanze-Rubavu road"]),
    "Western":  (0.08, {"Rubavu": (0.45, "Gisenyi", -1.680, 29.260), "Rusizi": (0.30, "Kamembe", -2.480, 28.910),
                        "Karongi": (0.25, "Bwishyura", -2.070, 29.350)},
                 ["Musanze-Rubavu road", "Rubavu-Karongi road", "Huye-Rusizi road"]),
}
P_KIGALI = 0.62

# ----------------------------------------------------------------------------- 1. where and when
rows = []
province, district, sector, street, lat, lon = [], [], [], [], [], []
other_names = list(OTHER)
other_w = np.array([OTHER[p][0] for p in other_names]); other_w /= other_w.sum()
for _ in range(N):
    if rng.random() < P_KIGALI:
        d = rng.choice(list(KIGALI), p=np.array([KIGALI[k][0] for k in KIGALI]) / sum(v[0] for v in KIGALI.values()))
        sec = rng.choice(list(KIGALI[d][1]))
        la, lo = KIGALI[d][1][sec]
        province.append("Kigali City"); district.append(d); sector.append(sec)
        street.append(rng.choice(KIGALI_ROADS, p=KIGALI_ROAD_W / KIGALI_ROAD_W.sum()))
        lat.append(la + rng.normal(0, 0.006)); lon.append(lo + rng.normal(0, 0.006))
    else:
        p = rng.choice(other_names, p=other_w)
        ds = list(OTHER[p][1]); w = np.array([OTHER[p][1][k][0] for k in ds]); w /= w.sum()
        d = rng.choice(ds, p=w); _, sec, la, lo = OTHER[p][1][d]
        province.append(p); district.append(d); sector.append(sec); street.append(rng.choice(OTHER[p][2]))
        lat.append(la + rng.normal(0, 0.02)); lon.append(lo + rng.normal(0, 0.02))
province, district, sector, street = map(np.array, (province, district, sector, street))
lat, lon = np.array(lat), np.array(lon)
kigali = province == "Kigali City"

years = rng.choice([2022, 2023, 2024, 2025], size=N, p=[0.22, 0.25, 0.28, 0.25])
month = rng.integers(1, 13, size=N)
day = rng.integers(1, 29, size=N)
hour_p = np.array([1.0, 0.7, 0.6, 0.5, 0.8, 1.6, 3.0, 5.0, 5.2, 3.6, 3.0, 3.2, 3.8, 3.4, 3.4, 4.2, 5.4, 6.4, 6.0, 4.6, 3.4, 2.4, 1.8, 1.3])
hour = rng.choice(24, size=N, p=hour_p / hour_p.sum())
minute = rng.integers(0, 60, size=N)
dates = pd.to_datetime(dict(year=years, month=month, day=day)) + pd.to_timedelta(hour * 60 + minute, unit="m")
weekday = dates.dt.dayofweek.values                    # 0 = Monday
weekend = (weekday >= 5).astype(int)

# ----------------------------------------------------------------------------- 2. conditions
rainy_season = np.isin(month, [3, 4, 5, 9, 10, 11])
u = rng.random(N)
weather = np.where(u < np.where(rainy_season, 0.28, 0.08), "Rain", np.where(u > 0.97, "Fog", "Clear"))
daylight = (hour >= 6) & (hour < 18)
dawn = (hour == 5) | (hour == 18)
street_lit_p = np.where(kigali, 0.65, 0.25)
lighting = np.where(daylight, "Daylight",
            np.where(dawn, "Dawn/Dusk", np.where(rng.random(N) < street_lit_p, "Street-lit night", "Dark night")))
road_class = np.where(kigali, rng.choice(["Urban street", "Main road", "National road"], N, p=[0.55, 0.30, 0.15]),
                      rng.choice(["Urban street", "Main road", "National road", "Rural road"], N, p=[0.12, 0.28, 0.45, 0.15]))
speed_limit = np.select([road_class == "Urban street", road_class == "Main road", road_class == "National road"], [40, 50, 60], 50)
speed_limit = np.where((road_class == "National road") & (rng.random(N) < 0.35), 80, speed_limit)
surface_type = np.where(rng.random(N) < np.where(kigali, 0.04, 0.16), "Gravel/earth", "Asphalt")
surface_cond = np.where((weather == "Rain") | (rng.random(N) < 0.04), "Wet", "Dry")
junction = np.where(rng.random(N) < np.where(road_class == "Urban street", 0.38, 0.18), "Junction", "Straight road")

# ----------------------------------------------------------------------------- 3. people and vehicles
veh = np.array(["Motorcycle", "Car", "Minibus/taxi", "Bus", "Truck", "Bicycle", "Other"])
vehicle_primary = rng.choice(veh, N, p=[0.32, 0.34, 0.12, 0.07, 0.10, 0.03, 0.02])
opp = np.array(["Car", "Truck", "Bus/minibus", "Motorcycle", "Bicycle", "Pedestrian", "None (single vehicle)"])
base = np.array([0.24, 0.08, 0.08, 0.14, 0.04, 0.22, 0.20])
urban = (road_class == "Urban street") | (road_class == "Main road")
p_opp = np.where(urban[:, None], base, base * np.array([1, 1.3, 1, 0.8, 1, 0.5, 1.4]))
p_opp = p_opp / p_opp.sum(1, keepdims=True)
cum = p_opp.cumsum(1); r = rng.random(N)[:, None]
other_party = opp[(r > cum).sum(1)]
driver_age = np.clip(rng.normal(35, 11, N), 18, 75).round(0)
driver_gender = np.where(rng.random(N) < 0.91, "Male", "Female")
night = np.isin(lighting, ["Street-lit night", "Dark night"])
alcohol = np.where(rng.random(N) < np.where(night, 0.15, 0.04), "Yes", "No")
speeding = np.where(rng.random(N) < 0.18, "Yes", "No")
is_moto = vehicle_primary == "Motorcycle"
helmet = np.where(is_moto, np.where(rng.random(N) < np.where(kigali, 0.78, 0.55), "Yes", "No"), "Not applicable")
vehicles_involved = np.where(other_party == "None (single vehicle)", 1, rng.choice([2, 2, 2, 3], N))

# ----------------------------------------------------------------------------- 4. hidden severity model (the "truth" we planted)
def effect():
    z = np.zeros(N)
    z += np.select([other_party == "Pedestrian", other_party == "Bicycle", other_party == "Motorcycle",
                    other_party == "None (single vehicle)", other_party == "Truck"], [2.6, 1.2, 0.9, 0.5, 0.3], 0)
    z += np.select([vehicle_primary == "Motorcycle", vehicle_primary == "Bicycle", vehicle_primary == "Truck",
                    vehicle_primary == "Minibus/taxi"], [0.8, 0.7, 0.3, 0.1], 0)
    z += np.where(helmet == "No", 0.9, 0)
    z += np.select([lighting == "Dark night", lighting == "Street-lit night", lighting == "Dawn/Dusk"], [0.7, 0.3, 0.2], 0)
    z += np.where(weather == "Rain", 0.3, 0) + np.where(surface_cond == "Wet", 0.25, 0)
    z += np.select([speed_limit == 80, speed_limit == 60], [0.9, 0.5], 0)
    z += np.where(np.isin(road_class, ["National road", "Rural road"]), 0.5, 0)
    z += np.where(alcohol == "Yes", 0.8, 0) + np.where(speeding == "Yes", 0.7, 0)
    z += np.where(driver_age < 25, 0.2, 0) + np.where(driver_age > 55, 0.3, 0)
    z += 0.1 * weekend + np.where(~kigali, 0.25, 0)
    hot = {"KN 3 Rd": 0.3, "Kigali-Gatuna road (RN4)": 0.3, "Kigali-Kayonza road (RN3)": 0.3}
    z += np.array([hot.get(s, 0.0) for s in street])
    return z + rng.normal(0, 0.6, N)             # unexplained randomness
z = effect()
lo_, hi_ = -8.0, 2.0
for _ in range(60):                              # calibrate intercept so ~20% of crashes are serious/fatal
    mid = (lo_ + hi_) / 2
    if (1 / (1 + np.exp(-(z + mid)))).mean() > 0.20: hi_ = mid
    else: lo_ = mid
p_severe = 1 / (1 + np.exp(-(z + mid)))
severe = rng.random(N) < p_severe
sev = np.where(severe, np.where(rng.random(N) < 0.35, "Fatal", "Serious/grievous"),
               np.where(rng.random(N) < 0.45, "Minor injury", "Damage only"))
killed = np.where(sev == "Fatal", rng.choice([1, 1, 1, 2, 3], N), 0)
injured = np.select([sev == "Fatal", sev == "Serious/grievous", sev == "Minor injury"],
                    [rng.integers(0, 3, N), rng.integers(1, 4, N), rng.integers(1, 3, N)], 0)

df = pd.DataFrame({
    "crash_id": [f"SYN-{i+1:05d}" for i in range(N)],
    "crash_datetime": dates.dt.strftime("%Y-%m-%d %H:%M"),
    "province": province, "district": district, "sector": sector, "street_or_road": street,
    "latitude": lat.round(5), "longitude": lon.round(5),
    "road_class": road_class, "speed_limit_kmh": speed_limit, "road_surface": surface_type, "road_condition": surface_cond,
    "junction": junction, "weather": weather, "lighting": lighting,
    "vehicle_primary": vehicle_primary, "other_party": other_party, "vehicles_involved": vehicles_involved,
    "driver_age": driver_age, "driver_gender": driver_gender,
    "alcohol_suspected": alcohol, "speeding_suspected": speeding, "helmet_worn": helmet,
    "severity": sev, "persons_killed": killed, "persons_injured": injured,
})

# ----------------------------------------------------------------------------- 5. deliberately messy (so cleaning is a real exercise)
def blank(col, frac, mask=None):
    idx = df.index if mask is None else df.index[mask]
    pick = rng.choice(idx, size=int(len(idx) * frac), replace=False)
    df.loc[pick, col] = np.nan
blank("weather", 0.05); blank("road_condition", 0.08); blank("lighting", 0.04); blank("driver_age", 0.09)
blank("alcohol_suspected", 0.07); blank("junction", 0.03); blank("driver_gender", 0.02)
blank("helmet_worn", 0.12, mask=(df["vehicle_primary"] == "Motorcycle").values)
blank("severity", 0.007)
pick = rng.choice(df.index, 90, replace=False)                           # inconsistent labels
df.loc[pick[:45], "vehicle_primary"] = df.loc[pick[:45], "vehicle_primary"].str.upper()
df.loc[pick[45:], "vehicle_primary"] = df.loc[pick[45:], "vehicle_primary"].str.lower()
df.loc[rng.choice(df.index, 6, replace=False), "driver_age"] = [5, 12, 150, 210, 0, 99]   # impossible ages
bad = rng.choice(df.index, 5, replace=False)                              # swapped coordinates
df.loc[bad, ["latitude", "longitude"]] = df.loc[bad, ["longitude", "latitude"]].values
df = pd.concat([df, df.sample(30, random_state=SEED)], ignore_index=True)  # exact duplicate rows
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "data_source", "SYNTHETIC - simulated, not real police data")

if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "data" / "raw" / "rwanda_road_crashes_SYNTHETIC.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df)} rows, {df.shape[1]} columns")
    sv = df["severity"].isin(["Fatal", "Serious/grievous"])
    print(f"Serious/fatal share: {sv[df['severity'].notna()].mean()*100:.1f}%")
