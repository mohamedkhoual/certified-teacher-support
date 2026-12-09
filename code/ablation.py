import pandas as pd, numpy as np, ast
out=[]
for name,fn in [('2012-13','results/dump_a12_class.csv'),('2009-10','results/dump_a09_class.csv')]:
    D=pd.read_csv(fn); D['Uw']=D[['U0','U1','U2']].max(axis=1); D['Tw']=D[['T0','T1','T2']].max(axis=1)
    def parse(p):
        try: return ast.literal_eval(p)
        except Exception: return p
    D['th']=D.policy.map(parse)
    is_t=D.th.map(lambda t:isinstance(t,tuple))
    subsets={
     'A: risk threshold only':lambda t:isinstance(t,tuple) and t[0]==0 and t[1]==0 and t[2]==0,
     'B: + group boosts':lambda t:isinstance(t,tuple) and t[2]==0,
     'C: + hint priority (no boosts)':lambda t:isinstance(t,tuple) and t[0]==0 and t[1]==0,
     'D: full family':lambda t:isinstance(t,tuple) or t=='reactive',
    }
    for sname,fun in subsets.items():
        S=D[D.th.map(fun)]
        sel=S.loc[S.groupby(['split','cap']).Uw.idxmin()]
        g=sel.groupby('cap')[['Tw','Uw','Tall']].mean()
        for cap,r in g.iterrows(): out.append(dict(data=name,rule=sname,cap=cap,worst=r.Tw*100,cert=r.Uw*100,overall=r.Tall*100))
    for base in ['reactive','gurung']:
        S=D[D.policy==base].groupby('cap')[['Tw','Uw','Tall']].mean()
        for cap,r in S.iterrows(): out.append(dict(data=name,rule=base,cap=cap,worst=r.Tw*100,cert=r.Uw*100,overall=r.Tall*100))
    # gurung vs certified paired
    full=D[D.th.map(subsets['D: full family'])]; sel=full.loc[full.groupby(['split','cap']).Uw.idxmin()].set_index(['split','cap'])
    gg=D[D.policy=='gurung'].set_index(['split','cap'])
    d=(gg.Tw-sel.Tw)*100; print(name,'gain vs Gurung-style: by cap mean'); print(d.groupby('cap').agg(['mean','min',lambda x:(x>0).sum()]).round(1).to_string())
R=pd.DataFrame(out); R.to_csv('results/res_ablation.csv',index=False)
print(R.pivot_table(index=['data','cap'],columns='rule',values='worst').round(1).to_string())
