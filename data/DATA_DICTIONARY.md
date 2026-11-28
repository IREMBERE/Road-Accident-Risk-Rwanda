# SYNTHETIC Rwanda road-crash dataset (educational use only)

**Every row in `rwanda_road_crashes_SYNTHETIC.csv` is simulated.** It is not Rwanda National Police data and it does not
describe any real crash, person or road location. It was generated with `generate_synthetic_data.py` (seed 2026, so the
same file is produced every time) for the Group D Big Data Analytics project at AUCA, with the lecturer's approval.

## What to say in the report and the defense
- "The dataset is synthetic. We generated 3,000 crash records (plus 30 duplicates) for 2022-2025 with a documented script, because official
  record-level data was not available in time. Our lecturer approved this alternative."
- "The patterns come from assumptions we built in (listed below). The model therefore shows that our pipeline works
  (cleaning, EDA, modelling, dashboard); it does not tell us what really happens on Rwanda's roads."
- Do NOT present findings, hotspot streets or recommendations as real discoveries about Rwanda. Phrase them as
  "in the simulated data, ...". Names of districts, sectors and roads are real places, but which crash happened where is invented.
- Next step stated in the limitations: repeat the analysis on real Rwanda National Police data once it is obtained.

## Size and target
- 3,030 rows, 27 columns (3,000 crashes + 30 exact duplicates). Years 2022 to 2025.
- Prediction target: `severity` (Damage only, Minor injury, Serious/grievous, Fatal). For binary classification use
  `grievous_or_fatal = 1` if severity is Serious/grievous or Fatal. About 20% of crashes are in that class.

## Columns
| Column | Meaning |
|---|---|
| data_source | Always "SYNTHETIC - simulated, not real police data" |
| crash_id | Simulated ID (SYN-00001 ...) |
| crash_datetime | Date and time of the crash (YYYY-MM-DD HH:MM) |
| province, district, sector, street_or_road | Simulated location. Province is one of Kigali City, Southern, Eastern, Northern, Western; Kigali has 3 districts (Gasabo, Kicukiro, Nyarugenge) with 6 sectors each |
| latitude, longitude | Sector or town centre (approximate) plus random offset. Not a real crash point |
| road_class | Urban street, Main road, National road, Rural road |
| speed_limit_kmh | 40, 50, 60 or 80 |
| road_surface | Asphalt or Gravel/earth |
| road_condition | Dry or Wet |
| junction | Junction or Straight road |
| weather | Clear, Rain, Fog |
| lighting | Daylight, Dawn/Dusk, Street-lit night, Dark night |
| vehicle_primary | Motorcycle, Car, Minibus/taxi, Bus, Truck, Bicycle, Other |
| other_party | Car, Truck, Bus/minibus, Motorcycle, Bicycle, Pedestrian, None (single vehicle) |
| vehicles_involved | 1 to 3 |
| driver_age, driver_gender | Driver of the primary vehicle |
| alcohol_suspected, speeding_suspected | Yes / No |
| helmet_worn | Yes / No for motorcycles, Not applicable otherwise |
| severity | Target (see above) |
| persons_killed, persons_injured | Simulated counts |

## Assumptions planted in the data (what a model can rediscover)
Higher chance of a serious or fatal crash when: a pedestrian is the other party (strongest), a bicycle or motorcycle is involved,
the rider has no helmet, it is a dark night, it is raining or the road is wet, the speed limit is 60 or 80, the road is a national
or rural road, alcohol or speeding is suspected, the driver is under 25 or over 55, and the crash is outside Kigali (slower
emergency response). Three roads (KN 3 Rd, RN3, RN4) get a small extra risk so a "hotspot" analysis has something to find.
Random noise is added, so prediction is good but not perfect (a quick check gave ROC-AUC about 0.76).
Time of day follows morning and evening peaks; rain is more likely in March-May and September-November.

## Data-quality problems added on purpose (so the cleaning log is meaningful)
- Missing values: about 5% weather, 8% road_condition, 4% lighting, 9% driver_age, 7% alcohol_suspected, 12% helmet_worn
  (motorcycles), 3% junction, 2% driver_gender, 0.7% severity.
- Inconsistent capitalisation in about 90 `vehicle_primary` values (for example "CAR", "car", "Car").
- 6 impossible driver ages (0, 5, 12, 99, 150, 210).
- 5 rows with latitude and longitude swapped.
- 30 exact duplicate rows.
Document each fix in your cleaning log: issue, rows affected, action, reason.

## Limitations
Synthetic data cannot show real hotspots, trends or causes; relationships are only as realistic as the assumptions above.
Because the severity rules are known, a high model score is partly circular. Treat results as a test of the method.
