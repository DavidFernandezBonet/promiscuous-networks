import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
b='runs/2026-10-13_e5_rigour/'; o=b+'legacy_plots/'
def sat(df):
    npairs=df.n*(df.n-1)//2
    req=np.where(df.phi<1,(df.e_true*df.phi/(1-df.phi)).astype(int),0)
    return req>(npairs-df.e_true)
s3=pd.read_json(b+'s3_legacy/results.jsonl',lines=True); s3=s3[s3.skipped.isna()].copy()
s3['sat']=sat(s3); s3['dtot']=s3.d_true+s3.d_false
print('s3 sat rows',s3.sat.sum(),'of',len(s3))
g=s3.groupby(['m','phi']).agg({**{c:'median' for c in ['cpd_smacof','cpd_smacof_ci','cpd_cmds','sp_frob_rel','sp_frac_changed','d_true','dtot']},'sat':'mean'}).reset_index()
g['diff']=g.cpd_smacof_ci-g.cpd_smacof
ms=sorted(g.m.unique()); ps=sorted(g.phi.unique())
def grid(c): return g.pivot(index='phi',columns='m',values=c).reindex(index=ps,columns=ms).values
S=grid('sat')>=0.5
fig,ax=plt.subplots(1,4,figsize=(17,4.3),constrained_layout=True)
spec=[('cpd_smacof','CPD SMACOF random init (paper)','viridis',0,1),('cpd_smacof_ci','CPD SMACOF CMDS init','viridis',0,1),
      ('diff','CMDS init minus random init','RdBu',-0.6,0.6),('sp_frob_rel','relative Frobenius of hop matrix','magma',0,0.9)]
ext=[ms[0]-0.0175,ms[-1]+0.0175,ps[0]-0.0175,ps[-1]+0.0175]
for a,(c,t,cm,lo,hi) in zip(ax,spec):
    Z=np.ma.array(grid(c),mask=S)
    im=a.imshow(Z,origin='lower',extent=ext,aspect='auto',cmap=cm,vmin=lo,vmax=hi)
    a.imshow(np.ma.array(np.ones_like(Z),mask=~S),origin='lower',extent=ext,aspect='auto',cmap='Greys',vmin=0,vmax=4)
    a.set_title(t,fontsize=10); a.set_xlabel('max distance m (sets D_true)'); fig.colorbar(im,ax=a,shrink=.85)
ax[0].set_ylabel('phi = false fraction of all edges')
ax[0].text(0.6,0.85,'grey: complete graph\n(legacy would raise)',fontsize=8,ha='center')
fig.suptitle('S3 legacy grid, disk N=500, median of 5 seeds',fontsize=11)
fig.savefig(o+'s3_heatmaps.png',dpi=110)
# scatter
ns=s3[~s3.sat]
fig,ax=plt.subplots(1,2,figsize=(10,4.2),constrained_layout=True,sharey=True)
for a,c,t in zip(ax,['cpd_smacof','cpd_smacof_ci'],['random init (paper)','CMDS init']):
    sc=a.scatter(ns.sp_frob_rel,ns[c],c=ns.d_true,s=5,cmap='viridis',vmin=0,vmax=1)
    a.scatter(s3[s3.sat].sp_frob_rel,s3[s3.sat][c],c='lightgrey',s=4,marker='x',label='complete graph (excluded)')
    r=spearmanr(ns.sp_frob_rel,ns[c]).statistic; p=pearsonr(ns.sp_frob_rel,ns[c]).statistic
    a.set_title(f'{t}\nSpearman {r:.2f}, Pearson {p:.2f} (non-complete, n={len(ns)})',fontsize=9)
    a.set_xlabel('relative Frobenius |D_noisy - D_clean|_F / |D_clean|_F')
ax[0].set_ylabel('CPD'); ax[0].legend(fontsize=7,loc='lower left'); fig.colorbar(sc,ax=ax,label='D_true')
fig.savefig(o+'s3_frob_vs_cpd.png',dpi=110)
# S2
s2=pd.read_json(b+'s2_legacy/results.jsonl',lines=True); s2['sat']=sat(s2); s2['dtot']=s2.d_true+s2.d_false
print('s2 sat rows',s2.sat.sum(),'of',len(s2), 'skipped', s2.skipped.notna().sum() if 'skipped' in s2 else 0)
G=s2[~s2.sat].groupby(['kernel','phi','dens']).median(numeric_only=True).reset_index()
fig,ax=plt.subplots(2,2,figsize=(10,8),constrained_layout=True,sharex=True,sharey=True)
cols=plt.cm.plasma(np.linspace(0,.85,7))
for i,k in enumerate(['hard','gauss']):
    for j,(c,t) in enumerate([('cpd_smacof','random init (paper)'),('cpd_smacof_ci','CMDS init')]):
        a=ax[i,j]
        for col,p in zip(cols,sorted(G.phi.unique())):
            x=G[(G.kernel==k)&(G.phi==p)]
            a.plot(x.dtot,x[c],'-o',ms=2.5,lw=1,color=col,label=f'phi={p:.2f}')
        a.set_title(f'{k} RGG, {t}',fontsize=10); a.grid(alpha=.3)
for a in ax[1]: a.set_xlabel('observed edge density (true + false)')
for a in ax[:,0]: a.set_ylabel('CPD (median of 5 seeds)')
ax[0,0].legend(fontsize=7,loc='lower center')
fig.suptitle('S2 legacy grid, square N=500; cells where false edges exceed free pairs dropped',fontsize=10)
fig.savefig(o+'s2_cpd_vs_density.png',dpi=110)
# numbers
gn=g[g.sat<0.5]
print('S3 nonsat cells',len(gn),'cpd>=.8 rand',(gn.cpd_smacof>=.8).sum(),'ci',(gn.cpd_smacof_ci>=.8).sum(),'cmds',(gn.cpd_cmds>=.8).sum())
print('diff>0.2 cells',(gn['diff']>0.2).sum(),'diff<-0.05',(gn['diff']<-0.05).sum())
print(gn[gn['diff']>0.2][['m','phi','d_true','dtot','cpd_smacof','cpd_smacof_ci']].describe().round(2))
for c in ['cpd_smacof','cpd_smacof_ci','cpd_cmds']:
    print(c,'cell spearman frob',round(spearmanr(gn.sp_frob_rel,gn[c]).statistic,3),'frac',round(spearmanr(gn.sp_frac_changed,gn[c]).statistic,3),'pearson frob',round(pearsonr(gn.sp_frob_rel,gn[c]).statistic,3))
print('row spearman all incl sat', round(spearmanr(s3.sp_frob_rel,s3.cpd_smacof).statistic,3))
# frob at phi=0.105 low m; frob vs cpd mismatch: high-dens, frob small but cpd low
x=gn[(gn.sp_frob_rel<0.4)&(gn.cpd_smacof<0.5)]; print('low frob but fail cells',len(x)); print(x[['m','phi','dtot','sp_frob_rel','cpd_smacof','cpd_smacof_ci']].round(2).to_string())
# S2 init diffs
d=G.cpd_smacof_ci-G.cpd_smacof
print('S2 cells diff>0.2', (d>0.2).sum(), 'of', len(G)); print(G[d>0.2].groupby('kernel').dens.agg(['min','max','count']))
# S2 near-complete phi=0
print(G[(G.phi==0)&(G.dens>=.84)][['kernel','dens','cpd_smacof','cpd_smacof_ci']].round(2).to_string())
