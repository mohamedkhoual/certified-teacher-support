import os, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('figures',exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666',
                     'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'legend.frameon':False,'pdf.fonttype':42})
COL={'Reactive (online)':'#f47230','Risk priority (offline sort)':'#00b894','Certified min-max, betting':'#257de0'}
MRK={'Reactive (online)':'s','Risk priority (offline sort)':'^','Certified min-max, betting':'o'}
LAB={'Reactive (online)':'On-demand (hint requests)','Risk priority (offline sort)':'Risk priority','Certified min-max, betting':'Certified min-max (test)'}
D={'ASSISTments 2012-13':'results/res_v3_class.csv','ASSISTments 2009-10':'results/res_v3_a09_class.csv'}
fig,ax=plt.subplots(2,2,figsize=(7.0,4.6))
for i,(name,fn) in enumerate(D.items()):
    R=pd.read_csv(fn); R['kind']=R.cap.str.extract(r"'(\w+)'")[0]; R['v']=R.cap.str.extract(r", ([\d.]+)\)")[0].astype(float)
    for j,kind in enumerate(['rel','abs']):
        a=ax[i,j]; S=R[R.kind==kind]
        for rule in COL:
            m=S[S.rule==rule].groupby('v').test_worst.agg(['mean','min','max'])
            a.plot(m.index,m['mean'],color=COL[rule],marker=MRK[rule],ms=4,lw=1.6,label=LAB[rule])
            if rule.startswith('Certified'):
                a.fill_between(m.index,m['min'],m['max'],color=COL[rule],alpha=0.12,lw=0)
                c=S[S.rule==rule].groupby('v').cert_worst.mean()
                a.plot(c.index,c.values,color=COL[rule],ls='--',lw=1.4,label='Certified bound $\\hat\\alpha$')
        a.set_xlabel('Capacity share $c$ of a session\'s failures' if kind=='rel' else 'Fixed budget $b$ per class session')
        if j==0: a.set_ylabel('Worst-group under-assistance (%)')
        a.set_title(f'{name}', fontsize=8.5, loc='left')
        a.set_ylim(25,101)
        if kind=='abs': a.set_xticks([1,2,3,5])
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=4,fontsize=7.5,bbox_to_anchor=(0.5,1.0))
fig.tight_layout(rect=(0,0,1,0.94)); fig.savefig('figures/Fig2_frontier.pdf'); fig.savefig('figures/Fig2_frontier.png',dpi=200)
# Fairness paradox: per-group at c=0.5
fig,ax=plt.subplots(1,2,figsize=(7.0,2.4),sharey=True)
for a in ax: a.grid(axis='x',visible=False)
for i,(name,fn) in enumerate(D.items()):
    R=pd.read_csv(fn); S=R[R.cap=="('rel', 0.5)"]
    x=np.arange(3); w=0.26
    for k,rule in enumerate(COL):
        v=S[S.rule==rule][['test_low','test_mid','test_high']].mean().values
        b=ax[i].bar(x+(k-1)*w,v,w-0.02,color=COL[rule],label=LAB[rule].replace(' (test)',''))
        for xx,vv in zip(x+(k-1)*w,v): ax[i].text(xx,vv+1,f'{vv:.0f}',ha='center',fontsize=6.5,color='#191919')
    ax[i].set_xticks(x); ax[i].set_xticklabels(['Low prior\naccuracy','Middle','High prior\naccuracy'])
    ax[i].set_title(f'{name}, $c=0.5$',fontsize=8.5,loc='left'); ax[i].set_ylim(0,100)
ax[0].set_ylabel('Under-assistance (%)'); ax[1].legend(loc='upper left',fontsize=7)
fig.tight_layout(); fig.savefig('figures/Fig3_groups.pdf'); fig.savefig('figures/Fig3_groups.png',dpi=200)
