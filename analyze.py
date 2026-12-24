"""Analysis of aggregated TfL cycle hire + Open-Meteo weather.
Usage: python analyze.py <agg_dir> <raw_dir> <site_data_dir> <tableau_data_dir>"""
import sys, os, json
import numpy as np, pandas as pd

AGG, RAW, SITE, TAB = sys.argv[1:5]
for d in (SITE, TAB):
    os.makedirs(d, exist_ok=True)
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

h = pd.read_csv(os.path.join(AGG, 'hourly.csv'), parse_dates=['date'])
w = json.load(open(os.path.join(RAW, 'weather.json')))['daily']
w = pd.DataFrame(w).rename(columns={'time': 'date', 'temperature_2m_max': 'temp_max', 'temperature_2m_mean': 'temp_mean',
                                    'precipitation_sum': 'rain_mm', 'precipitation_hours': 'rain_hours', 'wind_speed_10m_max': 'wind_max'})
w['date'] = pd.to_datetime(w.date)
bh = {e['date'] for e in json.load(open(os.path.join(RAW, 'bankhol.json')))['england-and-wales']['events']}

d = h.groupby('date').agg(hires=('hires', 'sum'), ebike=('ebike', 'sum'), mins_sum=('mins_sum', 'sum')).reset_index()
d['avg_mins'] = d.mins_sum / d.hires
d = d.merge(w, on='date', how='left')
d['weekday'] = d.date.dt.day_name()
d['dow'] = d.date.dt.day_of_week
d['bank_holiday'] = d.date.dt.strftime('%Y-%m-%d').isin(bh)
d['christmas'] = (d.date >= '2025-12-22') & (d.date <= '2026-01-02')
d['day_type'] = np.where(d.bank_holiday | (d.dow >= 5), 'Weekend / holiday', 'Working day')
d['month'] = d.date.dt.to_period('M').astype(str)
d['wet'] = np.where(d.rain_mm >= 5, 'Wet (5 mm+)', np.where(d.rain_mm >= 1, 'Some rain (1-5 mm)', 'Dry (<1 mm)'))
assert len(d) == 365, len(d)
d['outage'] = d.date == '2025-08-05'   # scheme offline all day: planned software upgrade overran (TfL / Evening Standard)
d['strike'] = d.date.between('2025-09-08', '2025-09-11')   # little or no Tube service (TfL)
D_ALL = d
d_fit = d[~d.outage]

# ---------- regression: hires ~ weekday + holiday + christmas + temp + rain ----------
def design(x):
    X = pd.DataFrame({'const': 1.0}, index=x.index)
    for k in range(1, 7):
        X[f'dow_{DAYS[k][:3]}'] = (x.dow == k).astype(float)
    X['bank_holiday'] = x.bank_holiday.astype(float)
    X['christmas'] = x.christmas.astype(float)
    X['tube_strike'] = x.strike.astype(float)
    X['temp_max_c'] = x.temp_max
    X['rain_mm'] = x.rain_mm
    return X

def fit(x):
    X, y = design(x), x.hires.values.astype(float)
    b, *_ = np.linalg.lstsq(X.values, y, rcond=None)
    pred = X.values @ b
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return pd.Series(b, index=X.columns), r2

coef_all, r2_all = fit(d_fit)
# simpler model without weather, to show how much weather explains
X0 = design(d_fit).drop(columns=['temp_max_c', 'rain_mm'])
b0, *_ = np.linalg.lstsq(X0.values, d_fit.hires.values.astype(float), rcond=None)
p0 = X0.values @ b0
r2_noweather = 1 - ((d_fit.hires - p0) ** 2).sum() / ((d_fit.hires - d_fit.hires.mean()) ** 2).sum()

# ---------- forecast: train Jun 2025 - Mar 2026, test Apr - May 2026 ----------
train, test = d_fit[d_fit.date < '2026-04-01'].copy(), d_fit[d_fit.date >= '2026-04-01'].copy()
coef_tr, r2_tr = fit(train)
d['model'] = design(d).values @ coef_tr.values
d['set'] = np.where(d.date < '2026-04-01', 'Train', 'Test')
# baseline: same weekday one week earlier
d['naive'] = d.hires.shift(7)
t = d[d.set == 'Test']
mape = lambda a, p: float(np.mean(np.abs(a - p) / a) * 100)
mape_model, mape_naive = mape(t.hires, t.model), mape(t.hires, t.naive)
bias = float((t.model - t.hires).mean())

# ---------- tables ----------
hh = h.copy(); hh['weekday'] = hh.date.dt.day_name()
ndays = d.groupby('weekday').size()
heat = hh.groupby(['weekday', 'hour']).hires.sum().reset_index()
heat['avg_hires'] = (heat.hires / heat.weekday.map(ndays)).round(1)
hh['day_type'] = hh.date.map(dict(zip(d.date, d.day_type)))
nd_type = d.groupby('day_type').size()
prof = hh.groupby(['day_type', 'hour']).hires.sum().reset_index()
prof['avg_hires'] = (prof.hires / prof.day_type.map(nd_type)).round(1)

monthly = d.groupby('month').agg(hires=('hires', 'sum'), days=('hires', 'size'), avg_daily=('hires', 'mean'),
                                 temp=('temp_max', 'mean'), rain=('rain_mm', 'sum'), ebike=('ebike', 'sum')).reset_index()
monthly['ebike_share'] = monthly.ebike / monthly.hires

st = pd.read_csv(os.path.join(AGG, 'stations.csv')).head(15)
rt = pd.read_csv(os.path.join(AGG, 'routes_top.csv'))
rt_oneway = rt[rt['from'] != rt['to']].head(10)
rt_round = rt[rt['from'] == rt['to']].head(5)
dur = pd.read_csv(os.path.join(AGG, 'duration_hist.csv'))
order = ['[0, 5)', '[5, 10)', '[10, 15)', '[15, 20)', '[20, 30)', '[30, 45)', '[45, 60)', '[60, 120)', '[120, 1440)']
labels = ['0-5', '5-10', '10-15', '15-20', '20-30', '30-45', '45-60', '60-120', '120+']
dur['minutes'] = dur.bucket.map(dict(zip(order, labels)))
dur = dur.set_index('minutes').loc[labels].reset_index()[['minutes', 'hires']]
log = json.load(open(os.path.join(AGG, 'cleaning_log.json')))

# rain effect, like-for-like: working days only
wd = d[(d.day_type == 'Working day') & ~d.outage]
wet_tbl = wd.groupby('wet').agg(days=('hires', 'size'), avg_hires=('hires', 'mean')).reindex(['Dry (<1 mm)', 'Some rain (1-5 mm)', 'Wet (5 mm+)']).reset_index()
d['temp_band'] = pd.cut(d.temp_max, [-10, 5, 10, 15, 20, 25, 40], labels=['<5°C', '5-10°C', '10-15°C', '15-20°C', '20-25°C', '25°C+']).astype(str)
temp_tbl = d[(d.day_type == 'Working day') & ~d.outage].groupby('temp_band').agg(days=('hires', 'size'), avg_hires=('hires', 'mean')).reset_index()

# ---------- the sharp question: what does one wet commuter morning cost? ----------
wh = json.load(open(os.path.join(RAW, 'weather_hourly.json')))['hourly']
wh = pd.DataFrame({'ts': pd.to_datetime(wh['time']), 'rain': wh['precipitation'], 'temp': wh['temperature_2m']})
wh['date'] = wh.ts.dt.normalize(); wh['hour'] = wh.ts.dt.hour
mw = wh[wh.hour.between(7, 9)].groupby('date').agg(am_rain=('rain', 'sum'), am_temp=('temp', 'mean')).reset_index()
mh = h[h.hour.between(7, 9)].groupby('date').hires.sum().rename('am_hires').reset_index()
am = d_fit[~d_fit.strike][['date', 'day_type', 'month', 'dow', 'christmas', 'hires', 'rain_mm']].merge(mh, on='date').merge(mw, on='date')
am = am[(am.day_type == 'Working day') & ~am.christmas].copy()
am['am_wet'] = np.where(am.am_rain >= 1.0, 'Wet morning (1 mm+ 7-10am)', np.where(am.am_rain > 0, 'Drizzle (<1 mm)', 'Dry morning'))
# like-for-like: compare wet vs dry mornings within the same month, then average the monthly gaps (weighted by wet mornings)
gaps = []
for m, g in am.groupby('month'):
    dry, wet = g[g.am_wet == 'Dry morning'], g[g.am_wet == 'Wet morning (1 mm+ 7-10am)']
    if len(dry) >= 3 and len(wet) >= 1:
        gaps.append(dict(month=m, dry_avg=dry.am_hires.mean(), wet_avg=wet.am_hires.mean(), n_wet=len(wet), n_dry=len(dry)))
gaps = pd.DataFrame(gaps)
gaps['gap'] = gaps.wet_avg - gaps.dry_avg; gaps['gap_pct'] = gaps.gap / gaps.dry_avg
am_cost = float(np.average(gaps.gap, weights=gaps.n_wet)); am_cost_pct = float(np.average(gaps.gap_pct, weights=gaps.n_wet))
# regression check at morning level: am_hires ~ month + weekday + am_rain + am_temp
Xa = pd.get_dummies(am[['month']].astype(str), drop_first=True).astype(float)
for k in range(1, 5):
    Xa[f'dow{k}'] = (am.dow == k).astype(float)
Xa['wet'] = (am.am_rain >= 1.0).astype(float); Xa['am_temp'] = am.am_temp; Xa.insert(0, 'const', 1.0)
ba, *_ = np.linalg.lstsq(Xa.values, am.am_hires.values.astype(float), rcond=None)
pa = Xa.values @ ba; r2_am = 1 - ((am.am_hires - pa) ** 2).sum() / ((am.am_hires - am.am_hires.mean()) ** 2).sum()
am_reg_wet = float(ba[list(Xa.columns).index('wet')])
am_tbl = am.groupby('am_wet').agg(mornings=('am_hires', 'size'), avg_am_hires=('am_hires', 'mean')).reset_index()
n_wet_mornings = int((am.am_rain >= 1.0).sum())
# does the rest of the day recover? hires after 10am on wet-morning days vs dry-morning days (same-month gaps)
rest = h[h.hour >= 10].groupby('date').hires.sum().rename('rest_hires').reset_index()
am = am.merge(rest, on='date')
rg = []
for m, g in am.groupby('month'):
    dry, wet = g[g.am_wet == 'Dry morning'], g[g.am_wet == 'Wet morning (1 mm+ 7-10am)']
    if len(dry) >= 3 and len(wet) >= 1:
        rg.append(dict(gap=wet.rest_hires.mean() - dry.rest_hires.mean(), n=len(wet), dry=dry.rest_hires.mean()))
rg = pd.DataFrame(rg); rest_gap = float(np.average(rg.gap, weights=rg.n)); rest_gap_pct = float(np.average(rg.gap / rg.dry, weights=rg.n))

# ---------- events to annotate ----------
strike = d[(d.date >= '2025-09-08') & (d.date <= '2025-09-11')]
norm_sep = d_fit[(d_fit.date.dt.month == 9) & (d.day_type == 'Working day') & ~d.date.between('2025-09-08', '2025-09-11')]
hot = d.loc[d.temp_max.idxmax()]
xmas = d[d.date == '2025-12-25'].iloc[0]
wettest = d.loc[d.rain_mm.idxmax()]
events = dict(strike_avg=float(strike.hires.mean()), sep_norm=float(norm_sep.hires.mean()),
              strike_days=strike[['date', 'hires']].assign(date=lambda x: x.date.dt.strftime('%Y-%m-%d')).to_dict('records'),
              hottest_day=str(hot.date.date()), hottest_temp=float(hot.temp_max), hottest_hires=int(hot.hires),
              xmas_hires=int(xmas.hires), wettest_day=str(wettest.date.date()), wettest_mm=float(wettest.rain_mm),
              wettest_hires=int(wettest.hires), wettest_weekday=str(wettest.weekday), outage_day='2025-08-05', outage_hires=int(d[d.outage].hires.iloc[0]))
hp = h.merge(am[['date', 'am_wet']], on='date')
wet_prof = hp.groupby(['am_wet', 'hour']).hires.mean().round(1).rename('avg_hires').reset_index()
am_out = am[['date', 'month', 'am_hires', 'am_rain', 'am_temp', 'am_wet', 'rest_hires']].copy(); am_out['date'] = am_out.date.dt.strftime('%Y-%m-%d')

# ---------- KPIs ----------
peak = d.loc[d.hires.idxmax()]; low = d_fit.loc[d_fit.hires.idxmin()]
wd_avg = d[d.day_type == 'Working day'].hires.mean(); we_avg = d[d.day_type == 'Weekend / holiday'].hires.mean()
summer = d[d.date.dt.month.isin([6, 7, 8])].hires.mean(); winter = d[d.date.dt.month.isin([12, 1, 2])].hires.mean()
p_wd = prof[prof.day_type == 'Working day'].set_index('hour').avg_hires
p_we = prof[prof.day_type == 'Weekend / holiday'].set_index('hour').avg_hires
kpi = dict(
    total_hires=int(d.hires.sum()), avg_daily=float(d.hires.mean()), working_day_avg=float(wd_avg), weekend_avg=float(we_avg),
    peak_day=str(peak.date.date()), peak_hires=int(peak.hires), peak_temp=float(peak.temp_max), peak_rain=float(peak.rain_mm),
    low_day=str(low.date.date()), low_hires=int(low.hires),
    ebike_share=float(d.ebike.sum() / d.hires.sum()), avg_mins=float(d.mins_sum.sum() / d.hires.sum()),
    summer_avg=float(summer), winter_avg=float(winter),
    wd_8am=float(p_wd[8]), wd_17=float(p_wd[17]), wd_18=float(p_wd[18]), wd_peak_hour=int(p_wd.idxmax()), we_peak_hour=int(p_we.idxmax()),
    coef=coef_all.round(1).to_dict(), r2=float(r2_all), r2_noweather=float(r2_noweather),
    r2_train=float(r2_tr), mape_model=mape_model, mape_naive=mape_naive, test_bias=bias,
    test_days=int(len(t)), train_days=int(len(train)),
    wet_vs_dry_pct=float(wet_tbl.avg_hires.iloc[2] / wet_tbl.avg_hires.iloc[0] - 1),
    stations=int(len(pd.read_csv(os.path.join(AGG, 'stations.csv')))),
    period='1 Jun 2025 - 31 May 2026', cleaning=log['log'],
    am_cost=am_cost, am_cost_pct=am_cost_pct, am_reg_wet=am_reg_wet, r2_am=float(r2_am), n_wet_mornings=n_wet_mornings,
    n_working_mornings=int(len(am)), rest_gap=rest_gap, rest_gap_pct=rest_gap_pct, events=events)

# ---------- write ----------
dd = d[['date', 'weekday', 'day_type', 'bank_holiday', 'outage', 'hires', 'ebike', 'avg_mins', 'temp_max', 'temp_mean', 'rain_mm', 'wind_max', 'wet', 'temp_band', 'set', 'model', 'naive', 'month']].copy()
dd['date'] = dd.date.dt.strftime('%Y-%m-%d'); dd['avg_mins'] = dd.avg_mins.round(2); dd['model'] = dd.model.round(0); dd['ebike'] = dd.ebike.astype(int)
for out in (SITE, TAB):
    dd.to_csv(os.path.join(out, 'daily.csv'), index=False)
    heat[['weekday', 'hour', 'avg_hires']].to_csv(os.path.join(out, 'heatmap.csv'), index=False)
    prof[['day_type', 'hour', 'avg_hires']].to_csv(os.path.join(out, 'hour_profile.csv'), index=False)
    monthly.round(3).to_csv(os.path.join(out, 'monthly.csv'), index=False)
    st.to_csv(os.path.join(out, 'top_stations.csv'), index=False)
    pd.concat([rt_oneway.assign(kind='One-way'), rt_round.assign(kind='Round trip')]).to_csv(os.path.join(out, 'top_routes.csv'), index=False)
    dur.to_csv(os.path.join(out, 'durations.csv'), index=False)
    am_out.round(2).to_csv(os.path.join(out, 'mornings.csv'), index=False)
    wet_prof.to_csv(os.path.join(out, 'wet_profile.csv'), index=False)
    gaps.round(3).to_csv(os.path.join(out, 'morning_gaps.csv'), index=False)
    if os.path.exists(os.path.join(AGG, 'station_flow.csv')):
        pd.read_csv(os.path.join(AGG, 'station_flow.csv')).to_csv(os.path.join(out, 'station_flow.csv'), index=False)
json.dump(kpi, open(os.path.join(SITE, 'summary.json'), 'w'), indent=1)
# hourly for Tableau (8,760 rows)
hx = h.copy(); hx['date'] = hx.date.dt.strftime('%Y-%m-%d'); hx['weekday'] = pd.to_datetime(hx.date).dt.day_name()
hx['day_type'] = h.date.map(dict(zip(d.date, d.day_type))).values
hx[['date', 'weekday', 'day_type', 'hour', 'hires', 'ebike']].to_csv(os.path.join(TAB, 'hourly.csv'), index=False)
print(json.dumps({k: v for k, v in kpi.items() if k != 'cleaning'}, indent=1, default=str))
print(log['log'])
print(wet_tbl.round(0)); print(temp_tbl.round(0)); print(monthly[['month', 'avg_daily', 'temp', 'rain', 'ebike_share']].round(2))
print(rt_oneway.head(5)); print(st.head(5))
print(gaps.round(2)); print(am_tbl.round(0)); print('reg wet coef', round(am_reg_wet), 'r2', round(r2_am, 3), 'rest gap', round(rest_gap), round(rest_gap_pct, 3))
print(json.dumps(events, indent=1, default=str))
