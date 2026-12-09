# Per split, capacity and policy: betting/HB upper bounds on calibration classes and test values. Enables ablations offline.
import numpy as np, pandas as pd, sys
from bounds import hoef_mp, wsr_upper
D=pd.read_pickle(sys.argv[1]); out=sys.argv[2]; mode=sys.argv[3]
res,C,caps=D['res'],D['C'],D['caps']; G=3; delta=0.10
fam=lambda cap:[k for k in res if k[0]==cap and (isinstance(k[1],tuple) or k[1]=='reactive')]
NP=len(fam(caps[0]))*len(caps)*(G+1); dp=delta/NP
rows=[]
for s in range(20):
    rng=np.random.default_rng(900+s)
    if mode=='class': perm=rng.permutation(C); cal,te=perm[:C//2],perm[C//2:]
    else:
        units=D['teach']; u=np.unique(units); pu=rng.permutation(u); cu=set(pu[:len(u)//2])
        cal=np.where(np.isin(units,list(cu)))[0]; te=np.where(~np.isin(units,list(cu)))[0]
    for cap in caps:
        for k in [kk for kk in res if kk[0]==cap]:
            Zg,Z,S,P=res[k]
            r=dict(split=s,cap=str(cap),policy=str(k[1]))
            for j in range(G):
                r[f'U{j}']=wsr_upper(Zg[cal,j].astype(float),dp,seed=s); r[f'T{j}']=np.nanmean(Zg[te,j])
            r['Uall']=wsr_upper(Z[cal].astype(float),dp,seed=s); r['Tall']=np.nanmean(Z[te]); r['prec']=P[te].sum()/max(S[te].sum(),1)
            rows.append(r)
    print('split',s,flush=True)
pd.DataFrame(rows).to_csv(out,index=False)
