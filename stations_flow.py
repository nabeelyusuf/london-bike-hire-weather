"""Second pass: per-station morning flow on working days (bikes arriving minus leaving, 06:00-09:59).
Uses three files (1 Oct - 15 Nov 2025), a normal stretch with no Tube strike.
Usage: python stations_flow.py <raw_dir> <agg_dir>"""
import sys, os, json, urllib.request
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
FILES = ["429JourneyDataExtract01Oct2025-15Oct2025.csv", "430JourneyDataExtract16Oct2025-31Oct2025.csv",
         "431JourneyDataExtract01Nov2025-15Nov2025.csv"]
BASE = "https://cycling.data.tfl.gov.uk/usage-stats/"
parts, seen = [], set()
for fn in FILES:
    p = os.path.join(RAW, fn)
    if not os.path.exists(p):
        req = urllib.request.Request(BASE + fn, headers={"User-Agent": "data-analysis-portfolio/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(p, "wb") as f:
            f.write(r.read())
    df = pd.read_csv(p, dtype=str, usecols=["Number", "Start date", "Start station number", "Start station",
                                            "End date", "End station number", "End station", "Total duration (ms)"])
    df = df[~df.Number.isin(seen) & ~df.Number.duplicated()]; seen.update(df.Number)
    df["dur"] = pd.to_numeric(df["Total duration (ms)"], errors="coerce")
    df = df[(df.dur > 0) & (df.dur <= 86400000) & df["Start station"].notna() & df["End station"].notna()]
    parts.append(df)
    os.remove(p)
df = pd.concat(parts)
df["s"] = pd.to_datetime(df["Start date"], format="%Y-%m-%d %H:%M", errors="coerce")
df["e"] = pd.to_datetime(df["End date"], format="%Y-%m-%d %H:%M", errors="coerce")
df = df[(df.s >= "2025-10-01") & (df.s < "2025-11-16")]
bh = set()
work = lambda t: (t.dt.dayofweek < 5) & ~t.dt.strftime("%Y-%m-%d").isin(bh)
clean = lambda s: s.str.replace(r"_OLD$", "", regex=True).str.replace(r"\s+,", ",", regex=True).str.strip()
df["sn"], df["en"] = clean(df["Start station"]), clean(df["End station"])
am_dep = df[work(df.s) & df.s.dt.hour.between(6, 9)]
am_arr = df[work(df.e) & df.e.dt.hour.between(6, 9)]
pm_dep = df[work(df.s) & df.s.dt.hour.between(16, 19)]
pm_arr = df[work(df.e) & df.e.dt.hour.between(16, 19)]
ndays = df[work(df.s)].s.dt.normalize().nunique()
f = pd.DataFrame({"am_out": am_dep.sn.value_counts(), "am_in": am_arr.en.value_counts(),
                  "pm_out": pm_dep.sn.value_counts(), "pm_in": pm_arr.en.value_counts()}).fillna(0) / ndays
f["am_net"] = f.am_in - f.am_out          # + = fills up in the morning, - = drains
f["pm_net"] = f.pm_in - f.pm_out
f = f.round(2).rename_axis("station").reset_index()
# coordinates from TfL BikePoint (match on cleaned common name)
bp = json.load(open(os.path.join(RAW, "bikepoint.json")))
coords = {}
for b in bp:
    name = " ".join(b["commonName"].split()).replace(" ,", ",").strip()
    props = {p["key"]: p["value"] for p in b.get("additionalProperties", [])}
    coords[name] = (b["lat"], b["lon"], props.get("NbDocks"))
f["lat"] = f.station.map(lambda s: coords.get(s, (None,))[0])
f["lon"] = f.station.map(lambda s: coords.get(s, (None, None))[1])
f["docks"] = f.station.map(lambda s: coords.get(s, (None, None, None))[2])
f["working_days"] = ndays
f.to_csv(os.path.join(OUT, "station_flow.csv"), index=False)
print("working days", ndays, "stations", len(f), "with coords", f.lat.notna().sum())
print(f.sort_values("am_net").head(8)[["station", "am_out", "am_in", "am_net", "docks"]])
print(f.sort_values("am_net").tail(8)[["station", "am_out", "am_in", "am_net", "docks"]])
