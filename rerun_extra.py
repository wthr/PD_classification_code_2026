
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import rerun_lib as R
def job(path,train,feats,kernel,subj):
    """All-feature models. train: 'ChulaPD' = leave-one-subject-out within ChulaPD; 'UCI' = train on UCI only, test on ChulaPD."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        d,_=R.load(path,'corrected'); g=(d.cohort+'_'+d.subject).to_numpy(); X=d[feats].to_numpy(float); y=d['class'].to_numpy()
        tr=(d.cohort==train).to_numpy()&(g!='ChulaPD_'+subj) if train=='ChulaPD' else (d.cohort=='UCI').to_numpy()
        te=(d.cohort=='ChulaPD').to_numpy() if train=='UCI' else g=='ChulaPD_'+subj
        sc,(C,G)=R.inner(X[tr],y[tr],g[tr],kernel); s=StandardScaler().fit(X[tr])
        m=SVC(C=C,gamma=G,kernel=kernel,probability=True,random_state=0).fit(s.transform(X[tr]),y[tr]); pr=m.predict_proba(s.transform(X[te]))[:,1]
        return pd.DataFrame(dict(subject=d.subject[te].values,y=y[te],prob=pr,pred=(pr>=.5).astype(int),train=train,kernel=kernel,rpde='RPDE' in feats,only=len(feats)==1,val=sc))
