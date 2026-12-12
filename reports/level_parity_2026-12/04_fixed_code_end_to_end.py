"""Score the FIXED inference path (forecast_phase3 helpers) on recent days."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, joblib
from datetime import timedelta
R, CF = sys.argv[1], sys.argv[2]
sys.path.insert(0, f'{R}/tests')
import test_level_feature_parity as t            # loads helpers from the fixed source
fp3 = t.fp3
d = pd.read_csv(f'{R}/data/processed/dataset_5yr.csv', parse_dates=['settlement_datetime'])
f = pd.read_csv(f'{R}/data/processed/features_recent.csv', parse_dates=['settlement_datetime'])
sp = pd.concat([d[d.settlement_datetime < f.settlement_datetime.min()], f], ignore_index=True).sort_values('settlement_datetime')
sp['_date'] = sp.settlement_datetime.dt.date
cols = json.load(open(f'{R}/model_assets/level_feature_cols.json'))
m50 = joblib.load(f'{R}/model_assets/level_q50.pkl')
clf = joblib.load(f'{R}/model_assets/neg_day_classifier.pkl'); cf = json.load(open(f'{R}/model_assets/neg_day_classifier_feats.json'))
cfd = pd.read_csv(CF, parse_dates=['date']).set_index('date')
out = []
for D in cfd.index:
    day = D.date(); w = sp[sp._date == day]
    if len(w) != 48: continue
    tw = {'temp_c': w._raw_temp_c.values, 'wind_ms': w._raw_wind_ms.values,
          'solar_wm2': w._raw_solar_wm2.values, 'precip_mm': w._raw_precip_mm.values}
    lf = fp3.build_level_features(fp3.build_daily_hist(sp, day), day, tw)
    lf['neg_price_risk_prob'] = float(clf.predict(np.array([[lf.get(c, 0.0) for c in cf]]))[0])
    p = float(m50.predict(fp3.assemble_level_vector(lf, cols, 'e2e'))[0])
    out.append((D, p))
r = cfd.join(pd.Series(dict(out), name='fixed_code')).dropna(subset=['fixed_code'])
y = r.ssp_raw_daily_mean
print(f"days {len(r)}  fixed inference code £{(r.fixed_code-y).abs().mean():.2f} | training-style rebuild £{(r['V0 training-style (fixed)']-y).abs().mean():.2f} | "
      f"live (old code) £{(r.live-y).abs().mean():.2f} | yesterday £{(r.ssp_daily_mean_lag1d-y).abs().mean():.2f}")
print(f"fixed-code vs rebuild: max abs diff £{(r.fixed_code-r['V0 training-style (fixed)']).abs().max():.2f}")
