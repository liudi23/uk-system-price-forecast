"""Counterfactual for the live level model: training-style features vs the live defects.
Run:  python3 -I counterfactual.py <repo> <live_sameday.csv>"""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
R, LIVE = sys.argv[1], sys.argv[2]
sys.path.insert(0, f'{R}/src/features')
from level_features import build_level_dataset
d = pd.read_csv(f'{R}/data/processed/dataset_5yr.csv', parse_dates=['settlement_datetime'])
f = pd.read_csv(f'{R}/data/processed/features_recent.csv', parse_dates=['settlement_datetime'])
keep = ['settlement_datetime','ssp','ssp_raw','net_imbalance_volume','is_spike','wind_pct','gas_pct',
        'cpi_index','cpi_yoy','cpi_deflator','_raw_temp_c','_raw_wind_ms','_raw_solar_wm2','_raw_precip_mm','wind_pen_fc']
sp = pd.concat([d[d.settlement_datetime < f.settlement_datetime.min()][[c for c in keep if c in d]],
                f[[c for c in keep if c in f]]], ignore_index=True).sort_values('settlement_datetime')
daily = build_level_dataset(sp)
cols = json.load(open(f'{R}/model_assets/level_feature_cols.json'))
m50 = joblib.load(f'{R}/model_assets/level_q50.pkl')
clf = joblib.load(f'{R}/model_assets/neg_day_classifier.pkl'); clf_f = json.load(open(f'{R}/model_assets/neg_day_classifier_feats.json'))
daily['wind_fc_today'] = daily['wind_pct_daily_mean']          # proxy for WINDFOR: today's realised wind share (a perfect forecast)
ev = daily[(daily.date >= '2026-10-31')].copy()
ev = ev.dropna(subset=['ssp_raw_daily_mean','wind_pct_daily_mean_lag7d','temp_c_daily_mean_lag7d','cpi_index'])
def predict(df, cpi0=False, precip0=False, windsub=False):
    X = df.copy()
    if windsub: X['wind_pct_daily_mean_lag1d'] = X['wind_fc_today']
    X['neg_price_risk_prob'] = clf.predict(X[clf_f].fillna(0).values)
    if cpi0: X[['cpi_index','cpi_yoy']] = 0.0
    if precip0: X[['precip_mm_daily_max','precip_mm_daily_mean_lag1d','precip_mm_daily_mean_lag7d','precip_mm_daily_max_lag1d']] = 0.0
    return m50.predict(X[cols].values)
live = pd.read_csv(LIVE); live['date'] = pd.to_datetime(live.d)
lp = live.groupby('date').pred_daily_level.first()
ev = ev.set_index('date'); ev['live'] = lp; ev = ev.dropna(subset=['live'])
y, y1 = ev.ssp_raw_daily_mean, ev.ssp_daily_mean_lag1d
variants = {'V0 training-style (fixed)': {}, 'V1 + CPI = 0': dict(cpi0=True), 'V2 + precip = 0': dict(precip0=True),
            'V3 + wind substitution': dict(windsub=True), 'V4 all three (≈ live code)': dict(cpi0=True, precip0=True, windsub=True)}
print(f'days {len(ev)}: {ev.index.min().date()} -> {ev.index.max().date()}  | current level_q50.pkl')
print(f"{'variant':30s} level MAE  vs-live corr  vs-live MAE  sd")
for k,v in variants.items():
    p = predict(ev, **v); ev[k] = p
    print(f"{k:30s} £{np.abs(p-y).mean():6.2f}   {np.corrcoef(p,ev.live)[0,1]:6.2f}     £{np.abs(p-ev.live).mean():6.2f}   £{p.std():.0f}")
print(f"{'actual live forecasts':30s} £{np.abs(ev.live-y).mean():6.2f}                          £{ev.live.std():.0f}")
print(f"{'yesterday mean':30s} £{np.abs(y1-y).mean():6.2f}  | actual sd £{y.std():.0f}")
print('cpi_index values seen:', ev.cpi_index.unique()[:3], ' deflator:', ev.cpi_deflator.unique()[:3] if 'cpi_deflator' in ev else '-')
ev.to_csv('/home/claude/counterfactual_daily.csv')
