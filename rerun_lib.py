
import warnings, numpy as np, pandas as pd, time
warnings.filterwarnings('ignore')
from sklearn.svm import SVC, LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel, RFE
# column order of the original feature files
F=['meanF0Hz','HNR','localJitter','localabsoluteJitter','rapJitter','ppq5Jitter','ddpJitter','localShimmer','localdbShimmer','apq3Shimmer','apq5Shimmer','apq11Shimmer','ddaShimmer','RPDE','DFA']
CS=np.logspace(0,2,4); GS=np.linspace(0.01,1,10)
def load(path, variant):
    d=pd.read_csv(path).dropna().reset_index(drop=True)      # drops PD_14 half_Ahh3 (apq11Shimmer missing)
    feats=list(F)
    d=d[~((d.cohort=='UCI')&(d.subject=='S31'))]              # not in the subject table of Little et al. (2009)
    if variant!='original': d=d[~((d.cohort=='ChulaPD')&(d.subject=='PD_16'))]  # exact copy of PD_09
    if variant=='corrected_noRPDE': feats.remove('RPDE')
    return d.reset_index(drop=True), feats
def f1m(y,p):   # sklearn f1_macro over labels present in y or p
    s=[]
    for c in (0,1):
        t=((y==c)&(p==c)).sum(); f=((y==c)!=(p==c)).sum()
        if t+f: s.append(2*t/(2*t+f))
    return np.mean(s)
def inner(X,y,g,kernel):
    grid=[(C,G) for C in CS for G in GS] if kernel=='rbf' else [(C,0.01) for C in CS]
    sc=np.zeros(len(grid)); us=np.unique(g)
    for u in us:
        te=g==u; tr=~te; m=X[tr].mean(0); s=X[tr].std(0); s[s==0]=1
        A=(X[tr]-m)/s; B=(X[te]-m)/s
        for i,(C,G) in enumerate(grid): sc[i]+=f1m(y[te],SVC(C=C,gamma=G,kernel=kernel).fit(A,y[tr]).predict(B))
    sc/=len(us); i=int(np.argmax(np.round(sc,12))); return sc[i],grid[i]
def fold(path,variant,subj,ns=None,combos=(('l1','linear'),('rfe','rbf'),('l1','rbf'),('rfe','linear'))):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        d,feats=load(path,variant); X=d[feats].to_numpy(float); y=d['class'].to_numpy(); g=(d.cohort+'_'+d.subject).to_numpy()
        te=g=='ChulaPD_'+subj; tr=~te; p=len(feats); ns=ns or range(1,p+1); sel={}
        l1=LinearSVC(penalty='l1',max_iter=10000,dual=False,random_state=0).fit(X[tr],y[tr])
        for n in ns:
            sel['l1',n]=tuple(np.where(SelectFromModel(l1,threshold=-np.inf,max_features=n,prefit=True).get_support())[0])
            sel['rfe',n]=tuple(np.where(RFE(LinearSVC(penalty='l2',max_iter=10000,dual=False,random_state=0),n_features_to_select=n,step=1).fit(X[tr],y[tr]).support_)[0])
        cache={}; val=[]; pred=[]; 
        for sname,k in combos:
            rows=[]
            for n in ns:
                s=sel[sname,n]
                if (s,k) not in cache: cache[s,k]=inner(X[tr][:,s],y[tr],g[tr],k)
                sc,(C,G)=cache[s,k]; rows.append((n,sc,C,G,s)); val.append(dict(variant=variant,subject=subj,selector=sname,kernel=k,n=n,score=sc,C=C,gamma=G,features='|'.join(feats[i] for i in s)))
            best=rows[int(np.argmax([round(r[1],12) for r in rows]))]
            for tag,r in (('best',best),('all',rows[-1])):
                if tag=='all' and sname=='rfe': continue
                s=list(r[4]); sca=StandardScaler().fit(X[tr][:,s])
                m=SVC(C=r[2],gamma=r[3],kernel=k,probability=True,random_state=0).fit(sca.transform(X[tr][:,s]),y[tr])
                Z=sca.transform(X[te][:,s]); pr=m.predict_proba(Z)[:,1]; df=m.decision_function(Z)
                for j,rec in enumerate(d.recording[te]): pred.append(dict(variant=variant,subject=subj,recording=rec,y=int(y[te][j]),selector=sname if tag=='best' else 'none',kernel=k,n=r[0],prob=pr[j],decision=df[j],pred=int(pr[j]>=.5)))
        coef=dict(variant=variant,subject=subj,**dict(zip(feats,l1.coef_[0])))
        return val,pred,coef,{f'{a}_{n}':s for (a,n),s in sel.items()}
