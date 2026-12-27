
import numpy as np, pandas as pd
from scipy.stats import rankdata
def mets(tp,fp,fn,tn):
    R=tp/(tp+fn);S=tn/(tn+fp);f1=2*tp/(2*tp+fp+fn);f0=2*tn/(2*tn+fp+fn)
    return np.array([tp/np.maximum(tp+fp,1e-9),R,S,(f1+f0)/2,(tp+tn)/(tp+fp+fn+tn),(R+S)/2])
NM=['precision','recall','specificity','F1-macro','accuracy','balanced acc']
def auc(y,x):
    r=rankdata(x);n1=y.sum();n0=len(y)-n1;return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def table(d,subs):   # per-subject tp,fp,fn,tn
    y,p=d.y.values,d.pred.values
    t=pd.DataFrame(dict(subject=d.subject.values,tp=(y==1)&(p==1),fp=(y==0)&(p==1),fn=(y==1)&(p==0),tn=(y==0)&(p==0))).groupby('subject').sum()
    return t.loc[subs].to_numpy(float)
def analyse(P,variant,ref=('l1','linear'),new=('rfe','rbf'),B=10000,seed=0):
    P=P[P.variant==variant]; subs=sorted(P.subject.unique()); isPD=np.array([s.startswith('PD') for s in subs]); rng=np.random.default_rng(seed)
    iC,iP=np.where(~isPD)[0],np.where(isPD)[0]
    bs=np.concatenate([iC[rng.integers(0,len(iC),(B,len(iC)))],iP[rng.integers(0,len(iP),(B,len(iP)))]],1)
    rows=[];T={}
    for (s,k),d in P.groupby(['selector','kernel']):
        t=table(d,subs);T[s,k]=t; m=mets(*t.sum(0)); b=mets(*t[bs].sum(1).T); lo,hi=np.percentile(b,[2.5,97.5],axis=1)
        g={u:(x.y.values,x.prob.values) for u,x in d.groupby('subject')}; ab=[]
        for r in bs[:2000]: ab.append(auc(np.concatenate([g[subs[i]][0] for i in r]),np.concatenate([g[subs[i]][1] for i in r])))
        maj=(d.groupby('subject').prob.mean()>=.5); yy=d.groupby('subject').y.first()
        rows.append(dict(selector=s,kernel=k,N=len(d),subj=len(subs),**dict(zip(['TP','FP','FN','TN'],t.sum(0).astype(int))),**{n:f'{m[i]:.4f} [{lo[i]:.3f}, {hi[i]:.3f}]' for i,n in enumerate(NM)},AUC=f'{auc(d.y.values,d.prob.values):.4f} [{np.percentile(ab,2.5):.3f}, {np.percentile(ab,97.5):.3f}]',subj_acc=f'{(maj==(yy==1)).sum()}/{len(yy)}',med_n=d.groupby('subject').n.first().median()))
    def comp(a,b):
        A,Bt=T[a],T[b]; ob=mets(*Bt.sum(0))-mets(*A.sum(0)); bd=mets(*Bt[bs].sum(1).T)-mets(*A[bs].sum(1).T); lo,hi=np.percentile(bd,[2.5,97.5],axis=1)
        sw=rng.random((B,len(subs)))<.5; X=np.where(sw[...,None],Bt,A).sum(1);Y=np.where(sw[...,None],A,Bt).sum(1); pd_=mets(*Y.T)-mets(*X.T)
        pv=((np.abs(pd_)>=np.abs(ob)[:,None]-1e-12).sum(1)+1)/(B+1)
        return {n:f'{ob[i]:+.4f} [{lo[i]:+.3f}, {hi[i]:+.3f}] p={pv[i]:.4f}' for i,n in enumerate(NM) if n in('recall','specificity','F1-macro','accuracy')}
    C={f'{b} minus {a}':comp(a,b) for a,b in [(ref,new),(('l1','linear'),('l1','rbf')),(('rfe','linear'),('rfe','rbf')),(('l1','rbf'),('rfe','rbf')),(('l1','linear'),('rfe','linear')),(('none','rbf'),('rfe','rbf')),(('none','linear'),('none','rbf'))]}
    return pd.DataFrame(rows),pd.DataFrame(C).T
