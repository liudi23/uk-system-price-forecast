import subprocess, io, sys, math
import pandas as pd
from datetime import date, timedelta
R = sys.argv[1]
def git(*a): return subprocess.run(['git','-C',R,*a],capture_output=True,text=True).stdout
act = pd.read_csv(f'{R}/data/raw/system_prices.csv')
act['d']=pd.to_datetime(act.settlement_date).dt.date; act=act.set_index(['d','settlement_period'])['ssp']
def wilson(k,n,z=1.6449):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return c-m,c+m
rows={'A_dayahead':{}, 'B_sameday_first':{}}
for path,key in [('model_assets/day2_forecast_phase3.csv','A_dayahead'),('model_assets/next_day_forecast_phase3.csv','B_sameday_first')]:
    log=[l.split(' ',1) for l in git('log','--reverse','--format=%H %cI','--',path).splitlines()]
    for h,ts in log:
        t=pd.Timestamp(ts).tz_convert('UTC')
        try: f=pd.read_csv(io.StringIO(git('show',f'{h}:{path}')))
        except Exception: continue
        f['d']=pd.to_datetime(f.settlement_date).dt.date
        if 'is_actual' in f: f=f[f.is_actual==False]
        for d,g in f.groupby('d'):
            if key=='A_dayahead' and t.date()>=d: continue   # issued strictly before day D (UTC)
            if key=='B_sameday_first' and t.date()!=d: continue
            if key=='A_dayahead': rows[key][d]=(t,g)          # keep latest version before D
            elif d not in rows[key]: rows[key][d]=(t,g)       # keep first version on D
for key,dd in rows.items():
    out=[]
    for d,(t,g) in dd.items():
        g=g.copy(); g['actual']=[act.get((d,int(s))) for s in g.settlement_period]
        g=g.dropna(subset=['actual','ssp_q10','ssp_q90']); g['d']=d; out.append(g)
    df=pd.concat(out); last=df.d.max()
    print(f'== {key}: days {df.d.min()} -> {last} ({df.d.nunique()} days)')
    for lbl,sub in [('last 30 days',df[df.d>last-timedelta(days=30)]),('last 14 days',df[df.d>last-timedelta(days=14)]),('all',df)]:
        k=((sub.actual>=sub.ssp_q10)&(sub.actual<=sub.ssp_q90)).sum(); n=len(sub); lo,hi=wilson(k,n)
        mae=(sub.actual-sub.ssp_q50).abs().mean()
        print(f'  {lbl:13s} days={sub.d.nunique():3d} N={n:5d} cov={100*k/n:.1f}% CI90=[{100*lo:.1f},{100*hi:.1f}] MAE(q50)=£{mae:.2f}')
# --- benchmark check on the same days (B: same-day first forecast) ---
dd=rows['B_sameday_first']; out=[]
for d,(t,g) in dd.items():
    g=g.copy(); g['d']=d; out.append(g)
df=pd.concat(out); df['sp']=df.settlement_period.astype(int)
def lag(d,s,days): return act.get((d-timedelta(days=days),s))
df['actual']=[act.get((d,s)) for d,s in zip(df.d,df.sp)]
df['naive1d']=[lag(d,s,1) for d,s in zip(df.d,df.sp)]
df['naive7d']=[lag(d,s,7) for d,s in zip(df.d,df.sp)]
df=df.dropna(subset=['actual','naive1d','naive7d','ssp_q50'])
last=df.d.max()
for lbl,sub in [('last 30 days',df[df.d>last-timedelta(days=30)]),('all Oct-Dec',df)]:
    print(f'{lbl}: model £{(sub.actual-sub.ssp_q50).abs().mean():.2f} | naive lag-48 £{(sub.actual-sub.naive1d).abs().mean():.2f} | seasonal naive lag-336 £{(sub.actual-sub.naive7d).abs().mean():.2f} | mean SSP £{sub.actual.mean():.0f} | N={len(sub)}')
