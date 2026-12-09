# v3: online counter policies (implementable live), relative and absolute capacity, label-free.
# Policy (lam2,lam3,mu,q): episodes of a class-day arrive in time order; an episode is supported if
#   prio = p - lam[g] - mu*hint <= tau_q  and fewer than B_d episodes were supported so far that class-day.
import numpy as np, pandas as pd, itertools, sys
src=sys.argv[1]; out=sys.argv[2]
f=pd.read_pickle(src).reset_index(drop=True)
f['g']=np.select([f.prior_acc.isna()|(f.prior_acc<0.60),f.prior_acc<0.75],[0,1],2)
f=f.sort_values(['student_class_id','day','t']).reset_index(drop=True)
f['cd']=f.groupby(['student_class_id','day']).ngroup()
cls_codes,cls=np.unique(f.student_class_id.values,return_inverse=True); f['cls']=cls; C=len(cls_codes); G=3
p=f.p.values; hint=f.hint.values; g=f.g.values; cd=f.cd.values; y=f.y.values
n_cd=np.bincount(cd); start=np.concatenate([[0],np.cumsum(n_cd)[:-1]])
nrm=(y==0); nr=f[nrm]
k_cug=nr.groupby(['cls','user_id','g']).ngroup().values; ncug=k_cug.max()+1
cug=nr.groupby(['cls','user_id','g']).size().reset_index()[['cls','g']].values
k_cu=nr.groupby(['cls','user_id']).ngroup().values; ncu=k_cu.max()+1
cu_cls=nr.groupby(['cls','user_id']).size().reset_index()['cls'].values
cnt_cug=np.bincount(k_cug,minlength=ncug); cnt_cu=np.bincount(k_cu,minlength=ncu)
def Z_of(sup):
    un=(~sup[nrm]).astype(float)
    Lcug=np.bincount(k_cug,un,ncug)/cnt_cug
    s=np.zeros((C,G)); m=np.zeros((C,G)); np.add.at(s,(cug[:,0],cug[:,1]),Lcug); np.add.at(m,(cug[:,0],cug[:,1]),1)
    Zg=np.where(m>0,s/np.maximum(m,1),np.nan)
    Lcu=np.bincount(k_cu,un,ncu)/cnt_cu; s1=np.bincount(cu_cls,Lcu,C); m1=np.bincount(cu_cls,None,C)
    Z=np.where(m1>0,s1/np.maximum(m1,1),np.nan)
    # per-class support count and supported non-recovered count (for precision)
    S=np.bincount(cls,sup.astype(float),C); P=np.bincount(cls,(sup&nrm).astype(float),C)
    return Zg.astype(np.float32),Z.astype(np.float32),S,P
def online(elig,B):
    cs=np.cumsum(elig); before=np.concatenate([[0],cs[:-1]])
    rank=before-before[start[cd]]          # eligible episodes already seen in this class-day
    return elig&(rank<B)

caps=[('rel',0.3),('rel',0.4),('rel',0.5),('rel',0.6),('abs',1),('abs',2),('abs',3),('abs',5)]
D=pd.read_pickle(out); res=D['res']
for kind,v in caps:
    B=np.round(v*n_cd[cd]) if kind=='rel' else np.full(len(f),v)
    res[((kind,v),'gurung')]=Z_of(online((g==0)|(hint==1),B))     # proactive for low group, reactive for others (Gurung et al. 2026)
    print(kind,v,flush=True)
D['res']=res; pd.to_pickle(D,out)
