from scripts.holdout_features import ROOT,rows,lock,system,META,json,np
import csv,lightgbm as lgb
from scipy.stats import binomtest
from collections import defaultdict

def save(name,records):
    with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main():
    a=np.load(ROOT/'features.npy')
    groups=np.split(a,np.flatnonzero(np.diff(a[:,0]))+1)
    assert len(groups)==len(rows) and all(g[0,0]==i for i,g in enumerate(groups))
    e=np.load(ROOT/'e5_full.npz')['ix']
    assert e.shape==(len(rows),1000)
    keys=[system(json.loads(l)['sys_id']) for l in META.open(encoding='utf8')]
    assert len(set(keys))==len(keys)
    def dataset(split,ref=None):
        parts=[]
        for r,g in zip(rows,groups):
            if r['split']!=split:continue
            if split=='train':g=g[g[:,3]==0]
            if np.any(g[:,2]):parts.append(g)
        print(split,len(parts))
        x=np.vstack(parts)
        return lgb.Dataset(x[:,4:],label=x[:,2],group=list(map(len,parts)),reference=ref,
            feature_name='rank score relative unigram bigram performance process material structure'.split())
    train=dataset('train')
    val=dataset('validation',train)
    model=lgb.train(dict(objective='lambdarank',metric='ndcg',eval_at=[10],learning_rate=.05,
        num_leaves=15,min_data_in_leaf=30,num_threads=4,deterministic=True,force_col_wise=True,
        seed=12162026,verbosity=-1),train,300,valid_sets=[val],callbacks=[lgb.early_stopping(25)])
    model.save_model(str(ROOT/'model.txt'))
    pred=model.predict(a[:,4:],num_threads=4)
    results=defaultdict(list)
    detail=[]
    offset=0
    for i,(r,g) in enumerate(zip(rows,groups)):
        ltr=pred[offset:offset+len(g)]
        offset+=len(g)
        if r['split'] in ('train','validation'):continue
        target=system(r['gold'])
        idx=g[:,1].astype(int)
        base=-np.log2(g[:,4])
        b=g[:,8]
        f=g[:,9]+g[:,10]
        scores=dict(bm25=base,bigram=base+b,fields=base+f,joint=base+b+f,
            multi_field=base+b+f+g[:,11]+g[:,12],lambdamart=ltr)
        for d in lock['depths']:
            orders={k:idx[np.argsort(-v[:d],kind='stable')] for k,v in scores.items()}
            orders['e5']=e[i,:d]
            fusion=defaultdict(float)
            for order in (idx[:d],e[i,:d]):
                for pos,j in enumerate(order,1):fusion[j]+=1/(60+pos)
            orders['two_view_rrf']=sorted(fusion,key=fusion.get,reverse=True)[:d]
            record=dict(split=r['split'],source=r['source'],id=r['id'],depth=d)
            for k,order in orders.items():
                rank=next((p for p,j in enumerate(order,1) if keys[j]==target),0)
                record[k]=rank
                for name in [r['split'],r['split']+'/'+r['source']]:
                    results[name,d,k].append(rank)
            detail.append(record)
    save('ranks.csv',detail)
    table=[]
    for (name,d,k),rr in results.items():
        rank=np.array(rr)
        hit=(rank>0)&(rank<=10)
        ref=np.array(results[name,d,'bm25'])
        h0=(ref>0)&(ref<=10)
        diff=hit.astype(int)-h0
        wins=int(sum(diff>0))
        losses=int(sum(diff<0))
        p=binomtest(wins,wins+losses).pvalue if wins+losses else 1
        table.append(dict(split=name,depth=d,method=k,n=len(rr),pool_hit=np.mean(rank>0),hit1=np.mean(rank==1),
            hit10=hit.mean(),mrr10=np.mean(hit/np.maximum(rank,1)),ndcg10=np.mean(hit/np.log2(1+np.maximum(rank,1))),
            wins=wins,losses=losses,p_vs_bm25=p))
    save('summary.csv',table)
if __name__=='__main__':main()
