import numpy as np, pandas as pd, sys
from bounds import hoef_mp, wsr_upper
D=pd.read_pickle(sys.argv[1]); out=sys.argv[2]; mode=sys.argv[3] if len(sys.argv)>3 else 'class'
res,C,caps=D['res'],D['C'],D['caps']; G=3; delta=0.10
fam_keys=lambda cap:[k for k in res if k[0]==cap and (isinstance(k[1],tuple) or k[1]=='reactive')]
nfam=len(fam_keys(caps[0])); NP=nfam*len(caps)*(G+1); dp=delta/NP; dps=delta/(len(caps)*(G+1))
rows=[]
for s in range(20):
    rng=np.random.default_rng(900+s)
    if mode=='class': perm=rng.permutation(C); cal,te=perm[:C//2],perm[C//2:]
    else:
        units=D['teach']; u=np.unique(units); pu=rng.permutation(u); cu=set(pu[:len(u)//2])
        cal=np.where(np.isin(units,list(cu)))[0]; te=np.where(~np.isin(units,list(cu)))[0]
    A,Bh=cal[:len(cal)//2],cal[len(cal)//2:]
    for cap in caps:
        cand={}
        for k in fam_keys(cap)+[(cap,'risk-offline')]:
            Zg,Z,S,P=res[k]
            hm=[hoef_mp(Zg[cal,j].astype(float),dp) for j in range(G)]+[hoef_mp(Z[cal].astype(float),dp)]
            cand[k]=dict(hm=hm)
        sel_hm=min(fam_keys(cap),key=lambda k:max(cand[k]['hm'][:G]))
        # betting bounds only for the shortlist (WSR is monotone-ish; compute for all family members)
        for k in fam_keys(cap):
            Zg,Z,S,P=res[k]
            cand[k]['wsr']=[wsr_upper(Zg[cal,j].astype(float),dp,seed=s) for j in range(G)]+[wsr_upper(Z[cal].astype(float),dp,seed=s)]
        sel_w=min(fam_keys(cap),key=lambda k:max(cand[k]['wsr'][:G]))
        # sample splitting: select on A (betting, union over family), certify on B without union over family
        def ub_on(idx,k,d_): Zg,Z,_,_=res[k]; return [wsr_upper(Zg[idx,j].astype(float),d_,seed=s) for j in range(G)]
        sel_A=min(fam_keys(cap),key=lambda k:max(ub_on(A,k,dp)))
        cert_split=max(ub_on(Bh,sel_A,dps))
        def test(k):
            Zg,Z,S,P=res[k]; T=[np.nanmean(Zg[te,j]) for j in range(G)]
            return dict(test_all=np.nanmean(Z[te])*100,test_worst=max(T)*100,test_low=T[0]*100,test_mid=T[1]*100,test_high=T[2]*100,
                        precision=P[te].sum()/max(S[te].sum(),1)*100,support=S[te].sum())
        for name,k,cert in [('Reactive (online)',(cap,'reactive'),max(cand[(cap,'reactive')]['wsr'][:G])),
                            ('Risk priority (offline sort)',(cap,'risk-offline'),max(cand[(cap,'risk-offline')]['hm'][:G])),
                            ('Certified min-max, betting',sel_w,max(cand[sel_w]['wsr'][:G])),
                            ('Certified min-max, Hoeffding/Bernstein',sel_hm,max(cand[sel_hm]['hm'][:G])),
                            ('Sample splitting',sel_A,cert_split)]:
            t=test(k); covered=t['test_worst']<=cert*100+1e-9
            rows.append(dict(split=s,mode=mode,cap=str(cap),rule=name,policy=str(k[1]),cert_worst=cert*100,covered=covered,**t))
    print('split',s,flush=True)
R=pd.DataFrame(rows); R.to_csv(out,index=False)
pd.set_option('display.width',250)
print(R.groupby(['cap','rule'],sort=False)[['test_all','test_worst','cert_worst','covered','precision']].mean().round(1).to_string())
