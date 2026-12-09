# ASSISTments 2009-2010 (corrected, collapsed): same pipeline as 2012; order_id gives time order; session = assignment.
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
K=3
d=pd.read_pickle('data/a09full.pkl')
d=d[(d.original==1)&d.skill_id.notna()&d.correct.isin([0,1])].copy()
d=d.sort_values(['user_id','order_id']).reset_index(drop=True); d['correct']=d.correct.astype(int)
g=d.groupby('user_id'); gs=d.groupby(['user_id','skill_id'])
d['n_prior']=g.cumcount(); d['prior_acc']=(g.correct.cumsum()-d.correct)/d.n_prior.replace(0,np.nan)
for w in (5,20): d[f'recent_acc{w}']=g.correct.transform(lambda s:s.shift(1).rolling(w,min_periods=1).mean())
c=1-d.correct; blk=(c!=c.shift()).cumsum(); run=c.groupby([d.user_id,blk]).cumsum()*c
d['consec']=run.groupby(d.user_id).shift(1).fillna(0)
d['n_skill']=gs.cumcount(); d['prior_skill_acc']=(gs.correct.cumsum()-d.correct)/d.n_skill.replace(0,np.nan)
d['skill_recent3']=gs.correct.transform(lambda s:s.shift(1).rolling(3,min_periods=1).mean())
d['hint_rate_prior']=(g.hint_count.transform(lambda s:(s>0).astype(int).cumsum())-(d.hint_count>0))/d.n_prior.replace(0,np.nan)
d['rt']=np.log1p(d.ms_first_response.clip(lower=0,upper=3.6e6)/1000)
d['pos_assign']=d.groupby(['user_id','assignment_id']).cumcount()
order=np.argsort(d.order_id.values,kind='mergesort')
uid=d.user_id.values; sk=d.skill_id.values; pr=d.problem_id.values; y=d.correct.values
th={}; ths={}; bq={}; nq={}; out=np.zeros((len(d),3))
for i in order:
    a=th.get(uid[i],0.0); s_=ths.get((uid[i],sk[i]),0.0); b=bq.get(pr[i],0.0); n=nq.get(pr[i],0)
    out[i]=(a,s_,b); e=y[i]-1/(1+np.exp(-(a+s_-b)))
    th[uid[i]]=a+0.1*e; ths[(uid[i],sk[i])]=s_+0.3*e; bq[pr[i]]=b-1/(1+0.05*n)*e; nq[pr[i]]=n+1
d['elo_a'],d['elo_s'],d['elo_b']=out[:,0],out[:,1],out[:,2]
nx=[gs.correct.shift(-k) for k in range(1,K+1)]
d['n_next']=sum(x.notna().astype(int) for x in nx); d['y']=(pd.concat(nx,axis=1).max(axis=1)==1).astype(int)
d['hint']=(d.hint_count>0).astype(int)
d['t_res']=gs.order_id.shift(-K)
ev=d[(d.correct==0)&(d.n_next==K)][['user_id','t_res','y']].sort_values('t_res')
ev['cs_y']=ev.groupby('user_id').y.cumsum(); ev['cs_n']=ev.groupby('user_id').cumcount()+1
q=d[['user_id','order_id']].reset_index().sort_values('order_id')
m=pd.merge_asof(q,ev[['user_id','t_res','cs_y','cs_n']].rename(columns={'t_res':'order_id'}).astype({'order_id':q.order_id.dtype}),on='order_id',by='user_id',allow_exact_matches=False)
m=m.set_index('index').sort_index()
d['past_rec_n']=m.cs_n.fillna(0).values; d['past_rec']=((m.cs_y+3)/(m.cs_n+3.5)).values; d.loc[d.past_rec_n==0,'past_rec']=np.nan
d['ptype']=d.answer_type.astype('category').cat.codes; d['first_action']=pd.to_numeric(d.first_action,errors='coerce')
f=d[(d.correct==0)&(d.n_next==K)].copy()
print('episodes',len(f),'learners',f.user_id.nunique(),'classes',f.student_class_id.nunique(),'recovery %.3f'%f.y.mean(),'hint %.3f'%f.hint.mean(),flush=True)
num=['n_prior','prior_acc','recent_acc5','recent_acc20','consec','n_skill','prior_skill_acc','skill_recent3','hint_rate_prior','rt','pos_assign',
     'elo_a','elo_s','elo_b','hint_count','bottom_hint','attempt_count','first_action','ptype','past_rec','past_rec_n']
f['p']=np.nan; f['p_lr']=np.nan; f['fold']=-1
for k,(tr,te) in enumerate(GroupKFold(5).split(f,groups=f.user_id)):
    trl=set(f.user_id.values[tr]); dtr=d[d.user_id.isin(trl)]
    ia=dtr.groupby('problem_id').correct.agg(['sum','count']); ia=(ia['sum']+2)/(ia['count']+4)
    X=f[num].copy(); X['item_acc']=f.problem_id.map(ia); X['skill_acc']=f.skill_id.map(dtr.groupby('skill_id').correct.mean())
    def te_enc(col,prior=0.8,w=10):
        enc=pd.Series(np.nan,index=f.index); ftr=f.iloc[tr]
        for itr,ival in GroupKFold(5).split(ftr,groups=ftr.user_id):
            st=ftr.iloc[itr].groupby(col).y.agg(['sum','count']); enc.iloc[tr[ival]]=ftr.iloc[ival][col].map((st['sum']+prior*w)/(st['count']+w)).values
        st=ftr.groupby(col).y.agg(['sum','count']); enc.iloc[te]=f.iloc[te][col].map((st['sum']+prior*w)/(st['count']+w)).values
        return enc.values
    X['item_rec']=te_enc('problem_id'); X['skill_rec']=te_enc('skill_id')
    mdl=HistGradientBoostingClassifier(max_iter=800,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=50,l2_regularization=1.0,early_stopping=True,validation_fraction=0.1,random_state=0)
    mdl.fit(X.iloc[tr],f.y.values[tr]); f.iloc[te,f.columns.get_loc('p')]=mdl.predict_proba(X.iloc[te])[:,1]
    Xs=X.fillna(X.iloc[tr].median()); mu,sd=Xs.iloc[tr].mean(),Xs.iloc[tr].std()+1e-9
    lr=LogisticRegression(max_iter=1000).fit((Xs.iloc[tr]-mu)/sd,f.y.values[tr]); f.iloc[te,f.columns.get_loc('p_lr')]=lr.predict_proba((Xs.iloc[te]-mu)/sd)[:,1]
    f.iloc[te,f.columns.get_loc('fold')]=k
    print('fold',k,'AUC GBM %.3f LR %.3f'%(roc_auc_score(f.y.values[te],f.p.values[te]),roc_auc_score(f.y.values[te],f.p_lr.values[te])),flush=True)
print('OOF AUC GBM %.3f  LR %.3f'%(roc_auc_score(f.y,f.p),roc_auc_score(f.y,f.p_lr)))
f['t']=f.order_id; f['day']=f.assignment_id
f[['user_id','student_class_id','teacher_id','school_id','problem_id','skill_id','t','day','y','hint','hint_count','bottom_hint','p','p_lr','fold','prior_acc','n_prior']].to_pickle('data/a09_fail.pkl')
