"""Download TfL cycle-hire journey files one at a time, clean, aggregate, delete the raw file.
Usage: python ingest.py <raw_dir> <out_dir>"""
import sys, os, json, urllib.request, collections
import pandas as pd

RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FILES = [
    "421JourneyDataExtract01Jun2025-15Jun2025.csv", "422JourneyDataExtract15Jun2025-30Jun2025.csv",
    "423JourneyDataExtract01Jul2025-15Jul2025.csv", "424JourneyDataExtract16Jul2025-31Jul2025.csv",
    "425JourneyDataExtract01Aug2025-15Aug2025.csv", "426JourneyDataExtract16Aug2025-31Aug2025.csv",
    "427JourneyDataExtract01Sep2025-15Sep2025.csv", "428JourneyDataExtract16Sep2025-30Sep2025.csv",
    "429JourneyDataExtract01Oct2025-15Oct2025.csv", "430JourneyDataExtract16Oct2025-31Oct2025.csv",
    "431JourneyDataExtract01Nov2025-15Nov2025.csv", "432JourneyDataExtract16Nov2025-30Nov2025.csv",
    "433JourneyDataExtract01Dec2025-15Dec2025.csv", "434JourneyDataExtract16Dec2025-31Dec2025.csv",
    "435JourneyDataExtract01Jan2026-15Jan2026.csv", "436JourneyDataExtract16Jan2026-31Jan2026.csv",
    "437JourneyDataExtract01Feb2026-14Feb2026.csv", "438JourneyDataExtract15Feb2026-28Feb2026.csv",
    "439JourneyDataExtract01Mar2026-15Mar2026.csv", "440JourneyDataExtract15Mar2026-31Mar2026.csv",
    "441JourneyDataExtract01Apr2026-15Apr2026.csv", "442JourneyDataExtract16Apr2026-30Apr2026.csv",
    "443JourneyDataExtract01May2026-16May2026.csv", "444JourneyDataExtract17May2026-31May2026.csv"]
BASE = "https://cycling.data.tfl.gov.uk/usage-stats/"
START, END = pd.Timestamp("2025-06-01"), pd.Timestamp("2026-06-01")

seen = set()
log = collections.Counter()
headers = {}
hourly, stations, routes, model_daily, dur_hist = [], collections.Counter(), collections.Counter(), [], collections.Counter()
station_names = {}

for fn in FILES:
    path = os.path.join(RAW, fn)
    if not os.path.exists(path):
        req = urllib.request.Request(BASE + fn, headers={"User-Agent": "data-analysis-portfolio/1.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
    df = pd.read_csv(path, dtype=str)
    headers[fn] = list(df.columns)
    n0 = len(df); log["raw_rows"] += n0
    df["dur_ms"] = pd.to_numeric(df["Total duration (ms)"], errors="coerce")
    df["start"] = pd.to_datetime(df["Start date"], format="%Y-%m-%d %H:%M", errors="coerce")
    bad_date = df.start.isna(); log["bad_start_date"] += int(bad_date.sum()); df = df[~bad_date]
    out = (df.start < START) | (df.start >= END); log["outside_period"] += int(out.sum()); df = df[~out]
    dup = df["Number"].isin(seen) | df["Number"].duplicated(); log["duplicate_journey_id"] += int(dup.sum()); df = df[~dup]
    seen.update(df["Number"].tolist())
    miss = df["Start station"].isna() | df["End station"].isna() | (df["Start station"].str.strip() == "") | (df["End station"].str.strip() == "")
    log["missing_station"] += int(miss.sum()); df = df[~miss]
    badd = df.dur_ms.isna() | (df.dur_ms <= 0); log["duration_le_0"] += int(badd.sum()); df = df[~badd]
    long_ = df.dur_ms > 24 * 3600 * 1000; log["duration_over_24h"] += int(long_.sum()); df = df[~long_]
    log["clean_rows"] += len(df)
    clean_name = lambda s: s.str.replace(r"_OLD$", "", regex=True).str.replace(r"\s+,", ",", regex=True).str.strip()
    df["s_name"] = clean_name(df["Start station"]); df["e_name"] = clean_name(df["End station"])
    df["date"] = df.start.dt.normalize(); df["hour"] = df.start.dt.hour
    df["ebike"] = df["Bike model"].fillna("").str.contains("EBIKE", case=False)
    df["mins"] = df.dur_ms / 60000
    hourly.append(df.groupby(["date", "hour"]).agg(hires=("Number", "size"), ebike=("ebike", "sum"),
                                                   mins_sum=("mins", "sum")).reset_index())
    stations.update(df["s_name"].value_counts().to_dict())
    routes.update(df.groupby(["s_name", "e_name"]).size().to_dict())
    b = pd.cut(df.mins, [0, 5, 10, 15, 20, 30, 45, 60, 120, 24 * 60], right=False).astype(str)
    dur_hist.update(b.value_counts().to_dict())
    model_daily.append(df.groupby(["date", "Bike model"]).size().rename("hires").reset_index())
    os.remove(path)
    print(fn, n0, len(df), flush=True)

h = pd.concat(hourly).groupby(["date", "hour"], as_index=False).sum()
h.to_csv(os.path.join(OUT, "hourly.csv"), index=False)
pd.concat(model_daily).groupby(["date", "Bike model"], as_index=False).sum().to_csv(os.path.join(OUT, "model_daily.csv"), index=False)
pd.Series(stations, name="starts").rename_axis("station").reset_index().sort_values("starts", ascending=False).to_csv(os.path.join(OUT, "stations.csv"), index=False)
r = pd.Series(routes, name="hires").rename_axis(["from", "to"]).reset_index().sort_values("hires", ascending=False)
r.head(5000).to_csv(os.path.join(OUT, "routes_top.csv"), index=False)
log["distinct_routes"] = len(r); log["round_trips"] = int(r[r["from"] == r["to"]].hires.sum())
pd.Series(dur_hist, name="hires").rename_axis("bucket").reset_index().to_csv(os.path.join(OUT, "duration_hist.csv"), index=False)
schemas = {json.dumps(v) for v in headers.values()}
log["distinct_schemas"] = len(schemas)
json.dump(dict(log=dict(log), schemas=list(schemas)), open(os.path.join(OUT, "cleaning_log.json"), "w"), indent=1)
print(dict(log))
