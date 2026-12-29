"""Secondary models only. Frozen 100-draw training blocks, origin 26149."""
import numpy as np
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
SEED=26149

def features(y):
    # Row t excludes draw t. Input is the observed sequence of one zone.
    n,m=y.shape
    prior=y[0].sum()/m
    rows=np.arange(n)
    cs=np.vstack([np.zeros(m),y.cumsum(axis=0)])
    out=[]
    for w in (5,10,30,50,100,200,500,n):
        a=np.maximum(0,rows-w)
        out.append((cs[rows]-cs[a]+10*prior)/(rows-a+10)[:,None]-prior)
    for lag in (1,2,3,5,10,20):
        out.append(np.vstack([np.zeros((lag,m)),y[:-lag]]))
    last=np.maximum.accumulate(np.vstack([np.zeros(m),y[:-1]*rows[1:,None]]),axis=0)
    out.append(np.log1p(rows[:,None]-last))
    out.append(out[1]-out[4])
    return np.stack(out,axis=2).astype('float32')

def normalize(p,k):
    # Constant log-odds offset per zone and draw.
    p=np.clip(p,1e-10,1-1e-10)
    odds=(1-p)/p
    a,b=np.full((len(p),1),-40.),np.full((len(p),1),40.)
    for _ in range(60):
        z=(a+b)/2
        low=(1/(1+odds*np.exp(-z))).sum(axis=1,keepdims=True)<k
        a,b=np.where(low,z,a),np.where(low,b,z)
    return 1/(1+odds*np.exp(-z))

def pool(candidates,truth,i):
    # Composite likelihood only. Labels within zones are dependent.
    past=candidates[i-100:i]
    actual=truth[i-100:i,None,:]
    logs=np.log(np.clip(np.where(actual==1,past,1-past),1e-12,1)).sum(axis=(0,2))
    prior=np.full(len(logs),.5/(len(logs)-1))
    prior[0]=.5
    w=prior*np.exp(logs-logs.max())
    w/=w.sum()
    return w@candidates[i],w

def fit(y,original):
    n=len(y)
    if n<2967: raise ValueError('requires history through 26149')
    allp={m:np.zeros((101,47)) for m in ('LightGBM','CatBoost')}
    # Last 100 test features and one unknown draw, always using lagged data.
    for sl,k in [(slice(0,35),5),(slice(35,47),2)]:
        z=y[:,sl]
        x=features(np.vstack([z,np.zeros((1,z.shape[1]))]))
        first=n-100
        for t in range(2967+100*((first-2967)//100),n+1,100):
            a,b=max(first,t),min(n+1,t+100)
            models={
              'LightGBM':LGBMClassifier(max_depth=3,num_leaves=7,learning_rate=.03,n_estimators=40,
                 min_child_samples=200,reg_lambda=20,n_jobs=2,random_state=SEED,
                 verbosity=-1,deterministic=True,force_col_wise=True),
              'CatBoost':CatBoostClassifier(iterations=40,depth=3,learning_rate=.03,l2_leaf_reg=25,
                 allow_writing_files=False,thread_count=2,random_seed=SEED,verbose=False)}
            for name,c in models.items():
                c.fit(x[500:t].reshape(-1,x.shape[-1]),z[500:t].ravel().astype(int))
                xx=x[a:b].reshape(-1,x.shape[-1])
                p=c.booster_.predict(xx,num_threads=2) if name=='LightGBM' else c.predict_proba(xx,thread_count=2)[:,1]
                allp[name][a-first:b-first,sl]=normalize(p.reshape(b-a,-1),k)
    keys=['Uniform']+sorted(set(original)-{'Uniform'})
    matrix=np.stack([original[m] for m in keys]+list(allp.values()),axis=1)
    mixed,_=pool(matrix,y[-100:],100)
    return {**{m:p[-1].tolist() for m,p in allp.items()},'PseudoBMA':mixed.tolist()}

if __name__=='__main__':
    import sys,json
    with np.load(sys.argv[1],allow_pickle=False) as z:
        result=fit(z['truth'],{k:z[k] for k in z.files if k!='truth'})
    with open(sys.argv[2],'w') as f:json.dump(result,f,allow_nan=False)
