import subprocess, io, sys
import numpy as np, pandas as pd
from datetime import timedelta
R=sys.argv[1]
def git(*a): return subprocess.run(['git','-C',R,*a],capture_output=True,text=True).stdout
act=pd.read_csv(f'{R}/data/raw/system_prices.csv'); act['d']=pd.to_datetime(act.settlement_date).dt.date
A=act.set_index(['d','settlement_period'])['ssp']
path='model_assets/next_day_forecast_phase3.csv'; seen={}
for line in git('log','--reverse','--format=%H %cI','--',path).splitlines():
    h,ts=line.split(' ',1); t=pd.Timestamp(ts).tz_convert('UTC')
    f=pd.read_csv(io.StringIO(git('show',f'{h}:{path}'))); f['d']=pd.to_datetime(f.settlement_date).dt.date
    f=f[f.is_actual==False] if 'is_actual' in f else f
    for d,g in f.groupby('d'):
        if t.date()==d and d not in seen and len(g)>=40: seen[d]=g
df=pd.concat([g.assign(d=d) for d,g in seen.items()]); df['sp']=df.settlement_period.astype(int)
df['y']=[A.get((d,s)) for d,s in zip(df.d,df.sp)]
df['n1']=[A.get((d-timedelta(days=1),s)) for d,s in zip(df.d,df.sp)]
df=df.dropna(subset=['y','n1','ssp_q50']).sort_values(['d','sp'])
df.to_csv('/home/claude/live_sameday.csv',index=False)
mae=lambda a,b: (a-b).abs().mean()
print('days',df.d.nunique(),'N',len(df))
print(f'bias model (pred-actual) £{(df.ssp_q50-df.y).mean():.2f} | bias lag-48 £{(df.n1-df.y).mean():.2f}')
# level vs shape decomposition
day=df.groupby('d').agg(y=('y','mean'),p=('ssp_q50','mean'),n1=('n1','mean'))
print(f'daily-level MAE: model £{mae(day.p,day.y):.2f} vs yesterday-mean £{mae(day.n1,day.y):.2f}')
df['ys']=df.y-df.groupby('d').y.transform('mean'); df['ps']=df.ssp_q50-df.groupby('d').ssp_q50.transform('mean'); df['n1s']=df.n1-df.groupby('d').n1.transform('mean')
print(f'shape MAE (demeaned): model £{mae(df.ps,df.ys):.2f} vs yesterday-shape £{mae(df.n1s,df.ys):.2f}')
print('shape corr: model %.2f vs yesterday %.2f'%(df.groupby('d').apply(lambda g:g.ps.corr(g.ys)).mean(), df.groupby('d').apply(lambda g:g.n1s.corr(g.ys)).mean()))
# honest blend: fit weight on first half of days, test on second half
days=sorted(df.d.unique()); cut=days[len(days)//2]
tr,te=df[df.d<cut],df[df.d>=cut]
ws=np.linspace(0,1,21); w=ws[np.argmin([mae(x*tr.ssp_q50+(1-x)*tr.n1,tr.y) for x in ws])]
print(f'blend weight on model (fit on {tr.d.nunique()} days)={w:.2f}; test {te.d.nunique()} days: model £{mae(te.ssp_q50,te.y):.2f} | lag-48 £{mae(te.n1,te.y):.2f} | blend £{mae(w*te.ssp_q50+(1-w)*te.n1,te.y):.2f}')
# level-swap: model shape + yesterday's level
te=te.copy(); lvl=te.groupby('d').n1.transform('mean')
print(f'model shape + yesterday level: £{mae(te.ps+lvl,te.y):.2f}')
