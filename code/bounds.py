import numpy as np
def hoef_mp(x,dp):
    x=x[~np.isnan(x)]; n=len(x)
    if n<2: return 1.0
    h=x.mean()+np.sqrt(np.log(2/dp)/(2*n)); v=x.var(ddof=1)
    mp=x.mean()+np.sqrt(2*v*np.log(4/dp)/n)+7*np.log(4/dp)/(3*(n-1))
    return min(h,mp,1.0)
def wsr_upper(x,dp,seed=0,M=600,c=0.5):
    """Upper confidence bound for the mean of [0,1] variables by betting (Waudby-Smith & Ramdas 2024),
    predictable plug-in bets, fixed random order independent of the data values."""
    x=x[~np.isnan(x)]; n=len(x)
    if n<2: return 1.0
    x=x[np.random.default_rng(seed).permutation(n)]
    i=np.arange(1,n+1); mu=(0.5+np.cumsum(x))/(i+1); s2=(0.25+np.cumsum((x-mu)**2))/(i+1)
    s2p=np.concatenate([[0.25],s2[:-1]])                       # predictable variance estimate
    lam=np.sqrt(2*np.log(1/dp)/(n*s2p))
    ms=np.linspace(x.mean(),1,M)[1:]
    lamm=np.minimum(lam[None,:],c/(1-ms[:,None]+1e-12))
    logK=np.cumsum(np.log1p(-lamm*(x[None,:]-ms[:,None])),axis=1).max(axis=1)
    rej=np.where(logK>=np.log(1/dp))[0]
    return float(ms[rej[0]]) if len(rej) else 1.0
if __name__=='__main__':
    rng=np.random.default_rng(1); 
    for p in [0.1,0.4]:
        cov_w=cov_h=0; ww=wh=0
        for r in range(300):
            x=rng.beta(2,2/p-2,size=450)
            uw=wsr_upper(x,2.5e-5,seed=r); uh=hoef_mp(x,2.5e-5); cov_w+=(p<=uw); cov_h+=(p<=uh); ww+=uw-x.mean(); wh+=uh-x.mean()
        print('mean',p,'coverage WSR',cov_w/300,'HMP',cov_h/300,'width WSR %.3f HMP %.3f'%(ww/300,wh/300))
