"""Reconstruct 3-, 4-, 8-way emotion sets and authorship splits. No downloads.
Optional raw files and their digests are listed in EXPECTED and SHA below.
Supply a directory containing six source files, or a DeliData release zip, or both.
"""
from pathlib import Path
from collections import Counter,defaultdict
import random,collections,itertools,json,hashlib,sys,gzip,csv,unicodedata,re,zipfile,io
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()

def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',',':'), allow_nan=False)

def uid(q):
    return sha(encode(q))

def choice(s,answers=('Yes','No'),system='You are a careful reader. Use only the statements provided.'):
    letters='ABCDEF'[:len(answers)]
    return [[dict(role='system',content=system),dict(role='user',content=s+'\n'+'\n'.join(k+'. '+v for k,v in zip(letters,answers[pos:]+answers[:pos]))+'\nReply with '+('A or B' if len(answers)==2 else 'A, B or C')+' only.')] for pos in range(len(answers))]

def emotional(t):
    return choice('Reaction: '+t+'\nWhich emotion does this reaction express more strongly?',('confusion','relief'))

def protect(allrows):
    out={}
    alias={}
    for key,asset in allrows.items():
        data=[]
        for x in asset['items']:
            if x['split']!='test':continue
            if key=='go' and x['answer']=='neutral':continue
            head=dict(id=x['id'],answer=x['answer'],group=x['group'],quote=sha(x['quote']))
            if key=='meld':
                conv=x['dialogue'];names=alias.setdefault(conv,{})
                head.update(dialogue=conv,target=names.setdefault(x['target'],len(names)))
            data.append(head)
        out[key]=data
    return out

def publicmeta(x):
    return [{**g,'items':[[i,sha(q),l] for i,q,l in g['items']]} for g in x]

def names(data):
    return [x for x in data if x['dataset'] in ('meld','go')]

def stamps(it):
    x=hashlib.sha256()
    for p in it:x.update((uid(p)+'\n').encode())
    return x.hexdigest()

def messages(prompt,team=True):
    assert team
    return [dict(role='system',content='You are a careful reader. Use only the statements provided.'),dict(role='user',content=prompt)]

def questions(text,label):
    for x,y in [('Yes','No'),('No','Yes')]:
        yield messages('Utterance: '+text+'\nDoes the label "'+label+'" describe the emotion expressed in this utterance?\nA. '+x+'\nB. '+y+'\nReply with A or B only.',True)

def choices(text,labels):
    assert len(labels)==3 and len(set(labels))==3
    for k in range(3):
        ds=labels[k:]+labels[:k]
        yield messages('Utterance: '+text+'\nWhich label best describes the emotion expressed in this utterance?\n'+'\n'.join(t+'. '+v for t,v in zip('ABC',ds))+'\nReply with A, B or C only.',True)

def source(x,label):
    return choice('Which of these utterances best expresses the emotion "'+label+'"?',tuple(k[1] for k in x['items']))

def prompts(data):
    for x in data:
        for label in sorted(k[2] for k in x['items']):yield source(x,label)

def relative(x):
    return dict(binary=stamps(list(questions(t,v)) for r in x for _,t,_ in r['items'] for v in sorted(k[2] for k in r['items'])),
            label=stamps(list(choices(t,sorted(k[2] for k in r['items']))) for r in x for _,t,_ in r['items']),
            author=stamps(prompts(x)))
def triples(hp):
    meld=hp["meld"];go=hp["go"]
    by=defaultdict(list)
    for r in meld:by[r['dialogue']].append(r)
    out=[]
    def make(k,key,group,vs):
        assert len(vs)==3 and len({r['id'] for r in vs})==3
        items=[(r['id'],r['quote'],r['answer']) for r in vs]
        return dict(dataset=k,bundle=key,cluster=group,items=items)
    for key,vals in sorted(by.items()):
        vals.sort(key=lambda r:int(r['id'].split(':')[-1]))
        triples=[t for t in itertools.combinations(vals,3) if len(set(x['target'] for x in t))==3]
        if not triples:continue
        # No preference for separated labels in this secondary sample.
        def add(name,t):
            assert len({r['group'] for r in t})==1
            out.append(make(name,key,t[0]['group'],t))
        add('first',triples[0])
        diverse=[g for g in triples if len({r['answer'] for r in g})==3]
        if diverse:add('meld',diverse[0])
    # A deterministic random partition. Balance capacity to use *all* comments.
    gen=random.Random(27122609)
    pools=defaultdict(list)
    for r in go:pools[r['answer']].append(r)
    keys=sorted(pools)
    for k in keys:gen.shuffle(pools[k])
    for i in range(561):
        need=561-i
        chosen=[k for k in keys if len(pools[k])==need]
        assert len(chosen)<=3
        while len(chosen)<3:
            opts=[k for k in keys if pools[k] and k not in chosen]
            draw=gen.randrange(sum(len(pools[k]) for k in opts))
            for k in opts:
                draw-=len(pools[k])
                if draw<0:
                    chosen.append(k)
                    break
        gen.shuffle(chosen)
        out.append(make('go',str(i),str(i),[pools[k].pop() for k in chosen]))
    assert not any(pools.values())
    assert Counter(d['dataset'] for d in out)==dict(first=123,meld=97,go=561)
    return out
SEED=27122726
def groups(data):
    x=[d for d in data if d['dataset']=='go']
    assert len(x)==561
    # Remove a complete triple, chosen by a hash of original group id, to fill all panels.
    skip=min(x,key=lambda d:uid([SEED,d['bundle']]))
    a=[item for d in x if d!=skip for item in d['items']]
    assert len(a)==len(set(i[0] for i in a))==1680
    byclass=collections.defaultdict(list)
    for it in a:byclass[it[2]].append(it)
    assert len(byclass)==27 and max(map(len,byclass.values()))<=210
    # Put one class at a time into the emptiest distinct panels, break ties with a fixed RNG.
    rng=random.Random(SEED)
    rows=[[] for _ in range(210)]
    for label,obs in sorted(byclass.items(),key=lambda a:(-len(a[1]),a[0])):
        rng.shuffle(obs)
        order=list(range(len(rows)));rng.shuffle(order);order.sort(key=lambda j:len(rows[j]))
        for j,item in zip(order,obs):rows[j].append(item)
        assert max(map(len,rows))-min(map(len,rows))<=1
    rng.shuffle(rows)
    for row in rows:
        assert len(row)==len(set(it[2] for it in row))==8
        rng.shuffle(row)
    assert set(i[0] for row in rows for i in row)==set(i[0] for i in a)
    return rows,skip['bundle']

def labels(row):return sorted(it[2] for it in row)

def tasks(rows):
    for r in rows:
        for i,t,k in r:
            yield [q for label in labels(r) for q in questions(t,label)]
sorted_labels0=labels
L='ABCDEFGH'
DEVSEED=27122871
def regroup(pairs):
    order=sorted(pairs,key=lambda e:uid([DEVSEED,e[0]]))
    assert len(order)==646 and len({e[0] for e in order})==646
    keep=order[:640]
    rng=random.Random(DEVSEED)
    cls=collections.defaultdict(list)
    for e in keep:cls[e[2]].append(e)
    assert len(cls)==27 and max(map(len,cls.values()))<=80
    g=[[] for i in range(80)]
    for label,obs in sorted(cls.items(),key=lambda a:(-len(a[1]),a[0])):
        rng.shuffle(obs)
        indices=list(range(len(g)));rng.shuffle(indices);indices.sort(key=lambda j:len(g[j]))
        for j,e in zip(indices,obs):g[j].append(e)
        assert max(map(len,g))-min(map(len,g))<=1
    rng.shuffle(g)
    for row in g:
        assert len(set(sorted_labels0(row)))==len(row)==8
        rng.shuffle(row)
    return g

def menus8(rows):
    for row in rows:
        labels=sorted_labels0(row)
        for ident,text,target in row:
            prompts=[]
            for k in range(8):
                opts=labels[k:]+labels[:k]
                head='Utterance: '+text+'\nWhich label best describes the emotion expressed in this utterance?\n'
                tail='\n'.join(a+'. '+b for a,b in zip(L,opts))+'\nReply with A, B, C, D, E, F, G or H only.'
                prompts.append(messages(head+tail,True))
            yield prompts
GO=['admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring', 'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization', 'relief', 'remorse', 'sadness', 'surprise', 'neutral']
EXPECTED={'go_test.parquet': 'fd0953e535ba2569edc6a1daaa1133f8e4b9071691d540c9bab812fda132bc26', 'go_train.parquet': 'b7d74279616ae7c9b8374ab62ea9f9d6504d36a577bb17f745d720dc2b0d4e76', 'go_validation.parquet': 'd46ad5633c4fa41829d22d549743a7bf858d94129536a02af7280c281db5e63a', 'meld_dev.csv': '2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c', 'meld_test.csv': '8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888', 'meld_train.csv': 'd2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db'}
SOURCES={'go': 'https://huggingface.co/datasets/google-research-datasets/go_emotions/tree/add492243ff905527e67aeb8b80c082af02207c3/simplified', 'meld': 'https://github.com/declare-lab/MELD/tree/e8cedf27b5d2877e198332c957127e16eb214afe/data/MELD'}
def h(x):
    return hashlib.sha256(("affect-memory-v1:"+x).encode()).hexdigest()


def clean(text):
    return " ".join(unicodedata.normalize("NFKC",text.replace("_comma_",",").replace("\x92","'").replace("\x91","'")).split())


def meld():
    groups=defaultdict(list)
    for s in ("train","dev","test"):
        for v in csv.DictReader((CACHE/f"meld_{s}.csv").open(encoding="utf-8-sig")):
            groups[s,v["Dialogue_ID"]].append(v)
    output=[]
    for (s,g),turns in sorted(groups.items()):
        history=[]
        for t in sorted(turns,key=lambda r:int(r["Utterance_ID"])):
            ep=f"episode:{t['Season']}-{t['Episode']}"
            bucket=int(h(ep)[:12],16)%100
            split="train" if bucket<55 else "dev" if bucket<75 else "test"
            speaker,text=clean(t["Speaker"]),clean(t["Utterance"])
            peer=next((u for name,u in reversed(history) if name!=speaker),"")
            if text:
                output.append(dict(id=f"meld:{s}:{g}:{t['Utterance_ID']}",group=ep,dialogue=f"{s}:{g}",split=split,target=speaker,
                    quote=text,partner=peer,context="\n".join(f"{name}: {u}" for name,u in history[-7:]+[(speaker,text)]),
                    answer=t["Emotion"].lower()))
                history.append((speaker,text))
    return output,["neutral","joy","sadness","anger","surprise","disgust","fear"]


def go():
    import pyarrow.parquet as pq
    output=[]
    for src,s in [("train","train"),("validation","dev"),("test","test")]:
        table=pq.read_table(CACHE/f"go_{src}.parquet")
        assert json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["labels"]["feature"]["names"]==GO
        for t in table.to_pylist():
            if len(t["labels"])!=1:continue
            text=clean(t["text"])
            if text:output.append(dict(id="go:"+t["id"],group="go:"+t["id"],split=s,target="Author",
                quote=text,partner="",context="Author: "+text,answer=GO[t["labels"][0]]))
    return output,GO


def build(study):
    for f,sha in EXPECTED.items():
        if f.startswith({"ed":"empathetic","go":"go_","meld":"meld_"}[study]):
            assert hashlib.sha256((CACHE/f).read_bytes()).hexdigest()==sha
    raw,labels={"meld":meld,"go":go}[study]()
    # Remove repeated visible contexts (including near-identical formatting) across splits. Select without model results.
    seen=set();selected=[]
    for split in ("train","dev","test"):
        candidates=[]
        for row in sorted((r for r in raw if r["split"]==split),key=lambda r:h(r["id"])):
            norm=" ".join(re.findall(r"\w+",row["context"].casefold()))
            if not norm or norm in seen:continue
            seen.add(norm)
            candidates.append(row)
        if split=="train":
            counts=Counter()
            for r in candidates:
                counts[r["answer"]]+=1
                if counts[r["answer"]]<=128:selected.append(r)
        else:selected.extend(candidates[:1000 if split=="dev" else 2600])
    assert len({r["id"] for r in selected})==len(selected)
    groups={s:{r["group"] for r in selected if r["split"]==s} for s in ("train","dev","test")}
    assert not (groups["train"]&groups["dev"] or groups["train"]&groups["test"] or groups["dev"]&groups["test"])
    assert all(r["answer"] in labels for r in selected)
    return dict(items=selected)
DIALOGUE_SOURCE='https://codeload.github.com/gkaradzhov/delitoolkit/zip/bc02e86075c461a9eac382b24f0cd2b712960984'
SHA='56779289cda2a2d836d99a95d034ff5568d417cc045b73f3ac27f0b80359493d'
HASHCHAT='56779289cda2a2d836d99a95d034ff5568d417cc045b73f3ac27f0b80359493d'
import emobind as em
from scipy.special import logsumexp
def chatcut(f):
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==HASHCHAT
    public=[];truth=[];rng=random.Random(27122944)
    with zipfile.ZipFile(f) as z:
        for p in sorted(z.namelist()):
            if '/delitoolkit/delidata_corpus/' not in p or len(p.split('/')[-1])!=36:continue
            data=list(csv.DictReader(io.StringIO(z.read(p).decode()),delimiter='\t',skipinitialspace=True))
            initial=data[0];assert initial['message_type']=='INITIAL'
            players=json.loads(initial['sol_tracker_all'])
            texts=[(i,v) for i,v in enumerate(data) if v['message_type']=='MESSAGE' and v['origin'] in players and len(v['original_text'].split())>=5]
            roster=list(dict.fromkeys(v['origin'] for i,v in texts))[:3]
            if len(roster)!=3:continue
            rng.shuffle(roster)
            start=[next((i,v) for i,v in texts if v['origin']==name) for name in roster]
            cutoff=max(i for i,v in start)
            next3=[(i,v) for i,v in texts if i>cutoff and v['origin'] in roster][:3]
            if len(next3)!=3:continue
            def plain(v):
                base=v['original_text']
                assert not re.search(r'https?:|\b\S+@\S+\.\w+',base)
                masked=re.sub(r'\b(?:'+'|'.join(map(re.escape,sorted(players,key=len,reverse=True)))+r')\b','[name]',base,flags=re.I)
                return ' '.join(masked.split())
            public.append(dict(earlier=[plain(v) for i,v in start],later=[plain(v) for i,v in next3]))
            truth.append(dict(group=initial['group_id'],persons=[roster.index(v['origin']) for i,v in next3],where=[i for i,v in start+next3]))
    assert len(public)==327==len(set(t['group'] for t in truth))
    assert collections.Counter(len(set(q['persons'])) for q in truth)=={1:29,2:213,3:85}
    return public,truth
def score_chat(data):
    g=data['source']
    n=len(g);truth=np.eye(3)[g].transpose(0,2,1)
    count=(truth.sum(-1)>0).sum(-1)
    R=em.scores(data['raw']).mean(-1)
    p=em.vote(em.positive_fraction(em.scores(data['pri'])),axis=1)
    assert g.shape==(327,3) and p.shape==(n,3)
    def cols(X):return X-logsumexp(X,axis=1,keepdims=True)
    q2=[em.forecast(w,2,verify=False) for w in R]
    L=cols(R)
    logQ=dict(local=L,full=np.stack([em.balance(w) for w in R]),partial=np.stack([w['log_probability'] for w in q2]))
    forecasts={a:em.vote(z,axis=1) for a,z in logQ.items()}
    mat=np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    winners=em.vote(np.einsum('nrc,krc->nk',R,mat),axis=1)
    forecasts['hard']=np.einsum('nk,krc->nrc',winners,mat)
    forecasts['row']=em.vote(R-logsumexp(R,axis=2,keepdims=True),axis=1)
    def tr(x):return (truth*x).sum(1)
    values={k:tr(v) for k,v in forecasts.items()}
    log={k:tr(v) for k,v in logQ.items()}
    acc={k:a.mean(1) for k,a in values.items()}
    hit={k:(a*p).sum(1) for k,a in values.items()}
    for k,x in forecasts.items():
        np.testing.assert_allclose(x.sum(1),1.,atol=1.e-8)
    guide=np.array([r['gain'] for r in q2]);diff=log['partial']-log['local']
    # Added pairwise full-coverage comparison after the first reader. Keep all earlier metrics.
    full_delta=log['full']-log['local']
    full_pairs=np.stack([(full_delta[:,i]+full_delta[:,j])/2 for i,j in [(0,1),(0,2),(1,2)]],axis=1)
    distinct=[];dg=[]
    for i,j in itertools.combinations(range(3),2):
        distinct.append(g[:,i]!=g[:,j])
        dg.append(.5*(diff[:,i]+diff[:,j]))
    valid=np.stack(distinct,axis=1)
    gains=np.stack(dg,axis=1)
    tol=1.e-8
    assert np.min((gains-guide[:,None])[valid])>=-tol
    expected=2*(count==2)+3*(count==3)
    np.testing.assert_array_equal(valid.sum(1),expected)
    assert np.all(log['full'][count==3].mean(1)>=log['local'][count==3].mean(1)-tol)
    def calibrate(v):
        grid=np.linspace(0,2,41)
        costs=np.stack([-tr(cols(c*v)).mean(1) for c in grid],axis=1)
        idx=(costs.sum(0)-costs).argmin(1)
        return dict(loss=costs[np.arange(n),idx].mean(),mean_scale=grid[idx].mean(),min_scale=grid[idx].min(),max_scale=grid[idx].max())
    out={'calibration':{k:calibrate(v) for k,v in logQ.items()},'cells':{}}
    idx=np.random.default_rng(27122944).integers(n,size=(10000,n),dtype=np.int32)
    weights=np.zeros((len(idx),n))
    np.add.at(weights,(np.arange(len(idx))[:,None],idx),1.)
    means={k:a.mean(1) for k,a in log.items()}
    for a in range(4):
        mask=(count==a) if a else np.ones(n,dtype=bool)
        d=weights@mask.astype(float)
        def estimate(u,main):
            b=(weights@(u*mask))[d>0]/d[d>0]
            f=dict(point=u[mask].mean(),ci=np.quantile(b,[.025,.975]))
            if main:f.update(adjusted=np.quantile(b,[.00625,.99375]))
            return f
        sub=dict(n=int(mask.sum()),loss={k:-v[mask].mean() for k,v in means.items()},
            acc={k:100*v[mask].mean() for k,v in acc.items()},priority={k:100*v[mask].mean() for k,v in hit.items()},
            valid_pairs=int(valid[mask].sum()),lost_pairs=int(((gains[mask]<-tol)&valid[mask]).sum()),
            lost_singles=int((diff[mask]<-tol).sum()),lost_all=int((diff[mask].mean(1)<-tol).sum()),
            full_lost_pairs=int(((full_pairs[mask]<-tol)&valid[mask]).sum()),
            active=int((guide[mask]>tol).sum()),mean_guarantee=guide[mask].mean(),
            below_local=int((means['full'][mask]-means['local'][mask]<-tol).sum()),comparisons={})
        for k,h in [('partial','full'),('partial','local'),('full','local')]:
            sub['comparisons'][k+'_'+h]=estimate(means[k]-means[h],a==0 and k=='partial')
        out['cells'][str(a)]=sub
    return out
from scipy.optimize import minimize,brentq
from scipy.special import expit
import itertools
def share_forecast(S,limit=2./3,scalar=False):
    """Maximize the guaranteed mean gain in log probability.
    The true weight carried by any one author is at most limit in [1/2,1].
    Input scores can be rectangular. No truth, sample weights or identities are needed.
    Return log probabilities, certified floor, penalized row (-1 when inactive), threshold.
    With scalar=True, restrict the update to a common row penalty across all messages.
    """
    x=np.asarray(S,dtype=float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all() or not(.5<=limit<=1):
        raise ValueError('Finite matrix with at least two rows and columns and 0.5<=limit<=1 required.')
    L=x-logsumexp(x,axis=0,keepdims=True)
    log_odds=np.stack([x[i]-logsumexp(np.delete(x,i,axis=0),axis=0) for i in range(len(x))])
    weakest=np.sort(log_odds,axis=1)[:,:2]
    row=int(np.argmax(weakest.mean(1)))
    left,right=weakest[row]
    threshold=float(expit((left+right)*.5))
    if limit>=threshold or limit==1.:return L,0.,-1,threshold
    k=limit/(1-limit)
    b=log_odds[row];pos=np.argsort(b,kind='stable')
    def bisect_root(f,lo,hi):
        u,v=f(lo),f(hi)
        if u>=0:return lo
        if v<=0:return hi
        return brentq(f,lo,hi,xtol=1.e-14,rtol=1.e-14)
    if scalar or k==1.:
        # Ordinary constant offset corresponds to preserving the row cross ratios.
        g=lambda w:limit*expit(w-left)-(1.-limit)*expit(right-w)
        offset=bisect_root(g,0.,(left+right)/2.)
        if offset<=0:return L,0.,-1,threshold
        z=b-offset
    else:
        def T(v):return v-(k-1.)*np.logaddexp(0.,-v)
        total=2.*np.log(k)
        y=bisect_root(lambda v:(T(v)-T(left))-(T(total-v)-T(right)),total-right,left)
        tau=T(left)-T(y)
        z=np.array([bisect_root(lambda w:T(w)-T(v)+tau,v-tau,v) for v in b])
    loss=np.logaddexp(0.,-b)-np.logaddexp(0.,-z)
    boost=np.logaddexp(0.,b)-np.logaddexp(0.,z)
    increment=np.broadcast_to(boost,L.shape).copy()
    increment[row]=loss
    out=L+increment
    floor=float(limit*loss[pos[0]]+(1.-limit)*boost[pos[1]])
    if np.max(np.abs(logsumexp(out,axis=0)))>1e-9 or floor < -1.e-9:
        raise ArithmeticError('normalization or bound')
    return out,max(floor,0.),row,threshold

def all_losses(change,s):
    # Any admissible weighting is a mixture of the oriented pairs tested here.
    m,n=change.shape
    return np.array([s*change[i,j]+(1.-s)*change[k,h] for i in range(m) for k in range(m)
                     if i!=k for j in range(n) for h in range(n) if j!=h])

def direct_opt(S,s):
    """Independent convex formulation using all possible oriented exchanges."""
    from scipy.optimize import minimize
    x=S-logsumexp(S,axis=0,keepdims=True)
    m,n=x.shape
    a=np.column_stack([all_losses(t.reshape(m,n),s) for t in np.eye(m*n)])
    a=np.c_[a,-np.ones(len(a))]
    def cost(z):return -z[-1]
    def residual(z):
        r=z[:-1].reshape(m,n)
        return -logsumexp(x+r,axis=0)
    def jac(z):
        u=(z[:-1].reshape(m,n)+x)
        P=np.exp(u-logsumexp(u,axis=0))
        return -np.c_[np.tile(np.eye(n),(1,m))*P.ravel()[None],np.zeros(n)]
    res=minimize(cost,np.zeros(m*n+1),jac=lambda z:-np.eye(1,len(z),k=len(z)-1)[0],
        method='SLSQP',constraints=[dict(type='ineq',fun=lambda z:a@z,jac=lambda z:a),
                dict(type='ineq',fun=residual,jac=jac)],options={'ftol':1.e-12,'maxiter':800})
    assert res.success,(res.message,np.min(residual(res.x)),S,s)
    return -res.fun

def test():
    rng=np.random.default_rng(27122996)
    counts=pos=0;maxerr=0.
    for shape in [(2,2),(3,3),(4,3),(3,4),(5,5)]:
        for it in range(10):
            x=rng.normal(size=shape)*1.2
            x[0]+=1+it*.55
            if it==9:x[:,1]=x[:,0]
            for weight in [.5,2/3,.8,.9]:
                p,g,j,t=share_forecast(x,weight)
                L=x-logsumexp(x,axis=0)
                q=direct_opt(x,weight)
                counts+=1;maxerr=max(maxerr,abs(q-g));pos+=int(g>1e-9)
                for method in [True,False]:
                    zz,gg,_,_=share_forecast(x,weight,method)
                    assert gg>=0 and gg<=g+1.e-9
                    assert abs(min(all_losses(zz-L,weight))-gg)<1.e-9
                assert abs(q-g)<1.e-7,(shape,q,g)
    return dict(examples=counts,positive=pos,worst=maxerr)

def capacity_two(S):
    # Projection with a count upper bound of two on the *mean of all three*.
    assert S.shape==(3,3)
    L=S-logsumexp(S,axis=0)
    i=np.exp(L).sum(1).argmax()
    if np.exp(L[i]).sum()<=2.:return L
    odds=S[i]-logsumexp(np.delete(S,i,axis=0),axis=0)
    price=brentq(lambda v:expit(odds-v).sum()-2,0.,max(odds)+1)
    a=S.copy();a[i]-=price
    return a-logsumexp(a,axis=0)

def check_collection(data):
    y=data['source']
    n=len(y)
    assert n==327 and y.shape==(327,3)
    valid=np.any(y!=y[:,:1],1)
    assert valid.sum()>0
    tol=1.e-8
    ind=np.eye(3)[y].transpose(0,2,1)
    def true(x):return (x*ind).sum(1)
    S=em.scores(data['raw']).mean(-1)
    local=lambda x:x-logsumexp(x,axis=1,keepdims=True)
    L=local(S)
    h=2./3
    def variants(s):
        prob=[]
        for w in s:
            p,g,_,cut=share_forecast(w,h)
            q,t,_,cut0=share_forecast(w,h,True)
            assert g>=t-tol and cut==cut0
            prob.append((p,g,q,t,cut))
        return [np.stack(x) for x in zip(*prob)]
    p,g,q,t,cut=variants(S)
    z=np.stack([em.balance(w) for w in S])
    b=np.stack([share_forecast(w,.5)[0] for w in S])
    bchk=np.stack([em.forecast(w,2,verify=False)['log_probability'] for w in S])
    np.testing.assert_allclose(b,bchk,atol=tol,rtol=0.)
    cap=np.stack([capacity_two(w) for w in S])
    # All observed and hypothetical pair and triple combinations
    combos=list(itertools.product(range(3),repeat=3))
    patterns=np.array([np.eye(3)[list(item)].T for item in combos if len(set(item))>=2])
    assert patterns.shape==(24,3,3)
    pairs=np.array(list(itertools.combinations(range(3),2)))
    valid_pair=y[:,pairs[:,0]]!=y[:,pairs[:,1]]
    assert valid_pair.sum()==681
    out=dict(n=n,multi=valid.sum(),pairs=valid_pair.sum(),left=(~valid).sum(),rules={})
    draw=np.random.default_rng(27122996).integers(0,n,size=(10000,n),dtype=np.int32)
    den=valid[draw].sum(1);assert den.min()>0
    for name,v in dict(local=L,pair=b,full=z,two=cap,scalar=q,share=p).items():
        d=v-L
        single=true(d)
        gain=single.mean(1)
        base=true(v)
        pair=single[:,pairs].mean(2)
        worst=np.array([np.min(all_losses(w,h)) for w in d])
        floor2=np.array([np.min(all_losses(w,.5)) for w in d])
        triple=(np.einsum('qij,nij->nq',patterns,d)/3).min(1)
        assert np.max(worst-triple)<tol and np.max(worst-floor2)<tol
        assert np.min(g-worst)>-tol
        if name=='two':assert triple.min()>-tol
        if name in ['scalar','share']:
            np.testing.assert_allclose(worst, g if name=='share' else t,atol=tol,rtol=0.)
            assert min(triple.min(),floor2.min(),worst.min())>=-tol
        vv=gain*valid
        ci=np.quantile(vv[draw].sum(1)/den,[.025,.975])
        out['rules'][name]=dict(loss=-base.mean(),log_gain=gain.mean(),all_multi=gain[valid].mean(),
            multi_ci=ci,one=gain[~valid].mean(),single_losses=(single<-tol).sum(),worst_single=single.min(),
            single_author_hurt=(gain[~valid]<-tol).sum(),pair_hurt=(pair[valid_pair]<-tol).sum(),
            multi_hurt=(gain[valid]<-tol).sum(),strict=(worst>tol).sum(),zero=(np.abs(worst)<=tol).sum(),
            no_bound=(worst<-tol).sum(),floor=worst.mean(),floor2=floor2.mean(),triple=triple.mean(),
            min_floor=worst.min(),min_pair=floor2.min(),min_group=triple.min(),
            mean_hit=true(em.vote(v,axis=1)).mean())
    # Fit on disjoint windows. No held-out label is used to choose that window's temperature.
    grid=np.linspace(0,2,41)
    costs=-np.stack([true(local(S*a)).mean(1) for a in grid],1)
    scale=grid[(costs.sum(0)-costs).argmin(1)]
    v,u,a,r,c=variants(S*scale[:,None,None])
    out.update(strict_both=(t>tol).sum(),strict_share=(g>tol).sum(),max_discrepancy=float(np.abs(
       np.array([np.min(all_losses(w,h)) for w in p-L])-g).max()),
       strict_theoretical=(cut>h+tol).sum(),adjusted_scale=scale.mean(),calibrated_strict=(u>tol).sum(),
       calibrated_scalar=(r>tol).sum(),calibrated_floor=u.mean(),better_floor=(g>t+tol).sum())
    return out
def crossed(B,D,labels):
    reference=np.eye(3)[labels]
    rows=[]
    for r in (False,True):
        orders=np.array(list(itertools.permutations([0,1,2])))
        if r:orders[:,2]=orders[:,0]
        S=np.stack([B[:,:,i] if j<2 else D[:,:,i] for j,i in enumerate(orders.T)],axis=-1)
        S=S.transpose(0,2,1,3).reshape(-1,3,3)
        X=reference[:,:,orders].transpose(0,2,1,3).reshape(-1,3,3)
        assert (X.sum(2).max(1)==1+int(r)).all()
        assert (X.sum(1)==1).all()
        rows.append((S,X))
    return rows

def scale_triples(vals):
    norm=lambda x:x-logsumexp(x,axis=1,keepdims=True)
    likelihood=lambda v:np.mean([np.mean((norm(v*s)*x).sum(1)) for s,x in vals])
    grid=np.linspace(0.,2.,41)
    return float(grid[np.argmax([likelihood(v) for v in grid])])

def loss_grid(S,X):
    n=S.shape[0]//6
    assert n==385 and S.shape==X.shape==(6*n,3,3)
    L=S-logsumexp(S,axis=1,keepdims=True)
    methods={'local':L,'full':np.stack([em.balance(w) for w in S]),
        'pair':np.stack([share_forecast(w,.5)[0] for w in S]),'two':np.stack([capacity_two(w) for w in S])}
    idx=np.random.default_rng(27122996).integers(n,size=(10000,n),dtype=np.int32)
    tol=1.e-8
    for label,control in [('scalar',True),('share',False)]:
        preds=[share_forecast(w,2./3,control) for w in S]
        methods[label]=np.stack([z[0] for z in preds])
    # Exhaust all 36 ordered pair choices and 24 feasible complete attributions.
    cube=np.array([np.eye(3)[list(a)].T for a in itertools.product(range(3),repeat=3) if len(set(a))>1])
    unit=np.eye(9).reshape(-1,3,3)
    p3=np.stack([all_losses(v,2./3) for v in unit])
    p2=np.stack([all_losses(v,.5) for v in unit])
    out={};gain={}
    for name,m in methods.items():
        d=m-L
        q=(X*d).sum(1)
        single=(q<-tol).sum()
        brief=q[:,:2].mean(1)
        allmsg=q.mean(1)
        valid=(d.reshape(-1,9)@p3).min(1)
        simple=(d.reshape(-1,9)@p2).min(1)
        entire=(np.einsum('nij,kij->nk',d,cube)/3.).min(1)
        assert np.all(valid<=simple+tol) and np.all(valid<=entire+tol)
        if name=='share':
            np.testing.assert_allclose(valid,[v[1] for v in preds],rtol=0.,atol=tol)
        if name in ('share','scalar'):
            assert min(valid.min(),brief.min(),allmsg.min())>=-tol
        if name=='two':assert entire.min()>=-tol
        if name=='pair':assert simple.min()>=-tol
        gain[name]=valid
        est=allmsg.reshape(n,6).mean(1)
        out[name]=dict(samples=6*n,nll=-np.mean((m*X).sum(1)),acc=np.mean((em.vote(m,axis=1)*X).sum(1)),
            shift=est.mean(),ci=np.quantile(est[idx].mean(1),[.025,.975]),single=single,
            brief=(brief<-tol).sum(),whole=(allmsg<-tol).sum(),strict=(valid>tol).sum(),
            floor=valid.mean(),fail=(valid<-tol).sum(),two_worst=(simple<-tol).sum(),three_worst=(entire<-tol).sum())
    for k,v in gain.items():assert (gain['share']+tol>=v).all()
    return out

def arc_certificate(triples):
    fit=scale_triples(crossed(*triples['valid']))
    test=crossed(*triples['test'])
    out=dict(fit=fit)
    for typ,b in [('raw',1.),('fitted',fit)]:
        out[typ]={}
        for label,(u,v) in zip(('complete','repeat'),test):
            out[typ][label]=loss_grid(b*u,v)
    return out

def example(triples):
    k=scale_triples(crossed(*triples['valid']))
    S,A=crossed(*triples['test'])[1];S=k*S
    LL=S-logsumexp(S,1,keepdims=True)
    pair=np.stack([share_forecast(w,.5)[0] for w in S])
    gap=((pair-LL)*A).sum(1)
    eligible=(gap.mean(1)<-1e-8)&(gap[:,:2].mean(1)>=-1e-8)
    assert eligible.any()
    first=int(np.flatnonzero(eligible)[0])
    positive=np.array([share_forecast(w,2./3)[1] for w in S])
    second=int(np.flatnonzero(positive>1.e-8)[0])
    def row(i):
        u,g,r,t=share_forecast(S[i],2./3)
        q=share_forecast(S[i],2./3,True)[0]
        B=pair[i]
        x=A[i]
        m=np.array([LL[i],B,q,u])
        log=(m*x).sum(1)
        v=log-log[:1]
        vals=np.stack([v[:,[0,1]].mean(1),v[:,[1,2]].mean(1),v.mean(1)],axis=1)
        odds=S[i]-np.stack([logsumexp(np.delete(S[i],j,axis=0),0) for j in range(3)])
        a=np.argsort(odds.mean(1))[::-1]
        winner=np.sort(odds,1)[:,:2].mean(1).argmax()
        floors=np.array([all_losses(w-LL[i],2/3).min() for w in m])
        assert np.all(vals[:,0]>=-1.e-8) and np.all(vals[:,1]>=-1.e-8)
        assert abs(floors[-1]-g)<1.e-8
        return dict(idx=i,triple=i//6+1,delivery=i%6+1,true=np.argmax(x,0)+1,
             local=np.exp(m[0]),pred=np.exp(m[-1]),observed=np.exp(log),effect=vals,
             minima=np.sort(odds[winner])[:2],row=winner+1,threshold=t,floor=floors)
    return dict(counter=row(first),first=row(second),losses=eligible.sum(),strict=(positive>1e-8).sum())

def attendance(arr):
    """Return nats per post. Only validation labels are used in ranking models."""
    valid=crossed(*arr['valid'])
    scale=scale_triples(valid)
    perms=np.array([np.eye(3)[list(p)].T for p in itertools.permutations(range(3))])
    reps=np.array([np.eye(3)[[i,j,k]].T for i in range(3) for j in range(3)
                   if i!=j for k in (i,j)])
    tol=1.e-8
    def design(panels,n):
        S,X=(np.concatenate(t,axis=0) for t in zip(*panels))
        assert S.shape==X.shape==(12*n,3,3) and np.isfinite(S).all()
        L=scale*S-logsumexp(scale*S,axis=1,keepdims=True)
        y=(X.sum(2).max(1)==1).astype(float)
        assert np.array_equal(y,np.repeat([1.,0.],6*n))
        return L,X,y
    lv,xv,yv=design(valid,98)
    L,X,y=design(crossed(*arr['test']),385)
    n=385
    N=len(L)
    def features(logp):
        p=np.exp(logp)
        def evidence(masks):
            return logsumexp(np.einsum('nij,kij->nk',logp,masks),axis=1)-np.log(len(masks))
        odds=evidence(perms)-evidence(reps)
        overlap=(p[:,:,:2]*p[:,:,2:]).sum(1)
        return np.column_stack((odds,-(p*logp).sum((1,2))/3,
            np.abs(p.sum(2)-1.).sum(1)/2,overlap.mean(1),np.abs(overlap[:,0]-overlap[:,1])))
    fv,f=features(lv),features(L)
    np.testing.assert_allclose(f,features(L[:,::-1,[1,0,2]]),atol=1.e-10,rtol=0)
    def standardized(a,b):
        sd=a.std(0)
        def transform(z):
            return np.column_stack((np.ones(len(z)),(z-a.mean(0))/np.where(sd>0,sd,1.)))
        return transform(a),transform(b)
    # Unit L2 penalty on slopes only. Validation sets the scale and the fit.
    u,v=standardized(fv,f)
    penalty=np.diag([0.]+[1.]*(u.shape[1]-1))
    beta=np.zeros(u.shape[1])
    for _ in range(40):
        pr=expit(u@beta)
        g=u.T@(pr-yv)+penalty@beta
        if np.max(abs(g))<1.e-9:break
        beta-=np.linalg.solve((u.T*(pr*(1.-pr)))@u+penalty,g)
    assert np.max(abs(g))<1.e-8
    prob=expit(v@beta)
    levels=np.array([0,10,25,50,100])
    budgets=levels*N//100
    assert np.array_equal(budgets*100,levels*N)
    # Each original triple contributes twelve deliveries each time it is drawn.
    cluster=np.tile(np.repeat(np.arange(n),6),2)
    rng=np.random.default_rng(27123128)
    draw=np.vstack((np.ones(n,dtype=np.int16),
                    rng.multinomial(n,np.full(n,1./n),size=5000).astype(np.int16)))
    def average(z):
        return draw@np.bincount(cluster,weights=z,minlength=n)/N
    def interval(z):
        assert z.shape==(5001,) and np.isfinite(z).all()
        return dict(point=float(z[0]),ci=np.quantile(z[1:],[.025,.975]))
    def rank(score,gain):
        """Weighted order statistics. A resample may skip or repeat a tied block."""
        score=np.round(score,12)
        assert np.isfinite(score).all()
        ix=np.argsort(-score,kind='stable')
        starts=np.r_[0,1+np.flatnonzero(np.diff(score[ix]))]
        group=cluster[ix]
        val=gain[ix]
        curves=np.zeros((len(draw),len(levels)))
        for lo in range(0,len(draw),64):
            mult=draw[lo:lo+64,group]
            counts=np.add.reduceat(mult,starts,axis=1,dtype=np.int32)
            totals=np.add.reduceat(mult*val,starts,axis=1)
            spent=counts.cumsum(1,dtype=np.int32)
            sums=totals.cumsum(1)
            assert (spent[:,-1]==N).all()
            rows=np.arange(len(mult))
            for j,b in enumerate(budgets[1:],1):
                k=(spent>=b).argmax(1)
                excess=(spent[rows,k]-b)/counts[rows,k]
                curves[lo:lo+len(mult),j]=(sums[rows,k]-excess*totals[rows,k])/N
        # Independent check of the original sample and expected number of yes replies.
        calls=[]
        start=np.repeat(starts,np.diff(np.r_[starts,N]))
        width=np.repeat(np.diff(np.r_[starts,N]),np.diff(np.r_[starts,N]))
        for j,b in enumerate(budgets):
            take=np.clip((b-start)/width,0.,1.)
            assert abs(take.sum()-b)<1.e-8
            assert abs(take@val/N-curves[0,j])<1.e-10
            calls.append(float(take@y[ix]))
        return curves,calls
    def logscore(a):
        return (a*X).sum((1,2))/3
    def account(a):
        z=logscore(a)
        delta=z-logscore(L)
        def totals(ix):
            return dict(n=len(z[ix]),nll=-z[ix].mean(),gain=delta[ix].mean(),
                        losses=(delta[ix]<-tol).sum(),positive=(delta[ix]>tol).sum())
        return dict(all=totals(slice(None)),complete=totals(y==1),repeat=totals(y==0))
    # Compute a complete forecast for each panel once. A changed base is
    # rebalanced from its own probabilities, even when they differ from Local.
    def full(logp):
        return np.stack([em.balance(t) for t in logp])
    fvfull,ffull=full(lv),full(L)
    def offered(logp,reference,base):
        W=np.stack([share_forecast(t,2./3)[0] if base=='weighted' else capacity_two(t)
                    for t in logp])
        A=reference.copy()
        changed=np.max(abs(W-logp),axis=(1,2))>1.e-12
        if changed.any():A[changed]=full(W[changed])
        c=(np.exp(A)*(A-W)).sum((1,2))/3
        by_key=np.einsum('nij,kij->nk',A-W,perms)/3
        err=np.max(abs(by_key-c[:,None]))
        assert err<1.e-9 and c.min()>=-1.e-10
        return W,A,np.maximum(c,0.),err
    out=dict(fit=scale,triples=n,deliveries=N,draws=len(draw)-1,budgets=budgets,
             coefficients=beta,brier=np.mean((prob-y)**2),local=account(L),full=account(ffull))
    fitted={}
    for base in ('weighted','count'):
        _,_,cv,_=offered(lv,fvfull,base)
        W,A,c,err=offered(L,ffull,base)
        R=np.where(y[:,None,None]>0,A,W)
        gain=logscore(R)-logscore(W)
        assert np.max(abs(gain-y*c))<1.e-9 and gain.min()>=-tol
        assert np.min(logscore(W)-logscore(L))>=-tol
        gain=y*c
        allgain=average(gain)
        basegain=average(logscore(W)-logscore(L))
        basecost=-average(logscore(W))
        # Directly predict the gain using the same inputs plus its conditional value.
        a,b=standardized(np.column_stack((fv,cv)),np.column_stack((f,c)))
        ridge=np.diag([0.]+[1.]*(a.shape[1]-1))
        direct=b@np.linalg.solve(a.T@a+ridge,a.T@(yv*cv))
        scores=dict(product=prob*c,probability=prob,value=c,entropy=f[:,1],
                    imbalance=f[:,2],raw=expit(f[:,0])*c,direct=direct,oracle=gain)
        curves={'random':allgain[:,None]*levels/100}
        yes={'random':budgets/2}
        for key,score in scores.items():
            curves[key],yes[key]=rank(score,gain)
        result={}
        for j,(pct,budget) in enumerate(zip(levels,budgets)):
            here={k:z[:,j] for k,z in curves.items()}
            top=here['product']
            for k,z in here.items():
                assert np.all(z>=-tol) and np.all(z<=here['oracle']+tol)
                if pct==100:np.testing.assert_allclose(z,allgain,atol=tol,rtol=0)
            result[str(pct)]=dict(checks=int(budget),
                gain={k:interval(z) for k,z in here.items()},
                yes={k:yes[k][j] for k in yes},
                product_minus={k:interval(top-z) for k,z in here.items() if k!='product'},
                nll=interval(basecost-top),over_local=interval(basegain+top),
                recovered=interval(top/allgain))
        fitted[base]=curves['product']+basegain[:,None]
        out[base]=dict(before=account(W),after=account(R),max_error=err,
                       losses=(gain<-tol).sum(),curve=result)
    out['count_minus_weighted']={str(p):interval(z) for p,z in
        zip(levels,(fitted['count']-fitted['weighted']).T)}
    return out

SYSTEM='Each of three reviewers has written one message and holds one file. Use the messages to answer the question below.'
NAMES=['Morgan', 'Riley', 'Taylor']
ARMS=['intact', 'speech', 'scramble', 'sender']
CACHESEED=27122722
def row(rng,group,block,words,goals,slots,rep=-1):
    names=rng.sample(NAMES,3); swapped=list(names)
    u,v=slots
    swapped[u],swapped[v]=names[v],names[u]
    keys=rng.sample(list('ABC'),3)
    reverse=list(keys);reverse[u],reverse[v]=keys[v],keys[u]
    roster=rng.sample(range(3),3)
    assert len(set(names))==3 and len(set(goals))==2
    return dict(group=group,cluster=block,text=words,goals=goals,slots=slots,names=[names,swapped],
                key=[keys,reverse],roster=roster,origin=rep)

def before(x,z):
    pre="Messages in the order received:\n";where=[];names=[]
    for i,(name,s) in enumerate(zip(x['names'][z],x['text'])):
        pre+='Reviewer '
        start=len(pre)
        pre+=name
        names.append((start,len(pre)))
        pre+=' wrote:\n'
        start=len(pre)
        pre+=s
        where.append((start,len(pre)))
        pre+='\n[End of message]\n'
    pre+='You may now open one file.'
    return pre,names,where

def after(x):
    # One late mention of the requested affect or an exact quote from the same target.
    # Both targets are queried after the very same prefix intervention.
    for criterion in ('emotion','quote'):
        for mapping in (0,1):
            ids=x['key'][mapping]
            head='\nFile assignments: '+', '.join(x['names'][0][i]+' has '+ids[i] for i in x['roster'])+'.'
            for j,slot in enumerate(x['slots']):
                if criterion=='emotion':detail='expresses '+x['goals'][j]
                else:detail='wrote this text: "'+' '.join(x['text'][slot].split()[:7])+'"'
                yield head+'\nOpen the file of the reviewer who '+detail+'. Which file is it? Reply with A, B or C only.'

def chat(s):return [dict(role='system',content=SYSTEM),dict(role='user',content=s)]

def file_label(x,direction,mapping,j):
    return 'ABC'.index(x['key'][mapping][x['slots'][j^direction]])

def prep_rows(net,x):
    tk=net.tk
    outputs=[]
    for z in [0,1]:
        pre,names,where=before(x,z)
        suffix=list(after(x))
        f=chat(pre+suffix[0])
        pretty=tk.apply_chat_template(f,**dict(net.opts,tokenize=False))
        start=pretty.index(pre)
        tok=tk(pretty,add_special_tokens=False,return_offsets_mapping=True)
        jointids=[net.tokens(chat(pre+s)) for s in suffix]
        assert jointids[0]==tok.input_ids
        pfx=tk.encode(pretty[:start+len(pre)],add_special_tokens=False)
        bound=min(next((j for j,(s,t) in enumerate(zip(pfx,ys)) if s!=t),len(pfx)) for ys in jointids)
        assert len(pfx)-bound<=3 and all(ys[:bound]==pfx[:bound] for ys in jointids)
        past=pfx[:bound]
        positions={}
        for name,sites in [('speech',where),('sender',names)]:
            indices=[]
            for k in x['slots']:
                a,b=sites[k]
                # Only tokens intersecting message characters or, in control, the name.
                idx=[i for i,(l,r) in enumerate(tok.offset_mapping[:bound]) if r>start+a and l<start+b]
                assert len(idx)>0 and idx==list(range(idx[0],idx[-1]+1))
                indices.extend(idx)
            positions[name]=sorted(indices)
        assert len(positions['sender'])==2 and not (set(positions['speech'])&set(positions['sender']))
        outputs.append((past,[ys[bound:] for ys in jointids],positions))
    u,v=outputs
    assert u[1]==v[1] and u[2]==v[2] and len(u[0])==len(v[0])
    assert [i for i,(s,t) in enumerate(zip(u[0],v[0])) if s!=t]==u[2]['sender']
    return outputs

def solve(net,pack):
    import torch
    model=net.net.model
    seqs=[row for i,rows in pack for row in rows]
    n=len(seqs);L=max(len(c[0]) for c in seqs);R=len(ARMS)
    x=torch.tensor([[net.tk.pad_token_id]*(L-len(c[0]))+c[0] for c in seqs],dtype=torch.long)
    mask=torch.tensor([[0]*(L-len(c[0]))+[1]*len(c[0]) for c in seqs],dtype=torch.long)
    pos=(mask.cumsum(1)-1).clamp(min=0)
    cache=model(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=True,return_dict=True).past_key_values
    cache.batch_repeat_interleave(R)
    parts=[]
    for j,(ii,rows) in enumerate(pack):
        past,_,sites=rows[0]
        idx={nm:torch.tensor(ps)+L-len(past) for nm,ps in sites.items()}
        parts.append((ii,idx))
        assert torch.equal(idx['sender'],torch.where(x[2*j]!=x[2*j+1])[0])
    en=torch.zeros((n,R),dtype=torch.float64)
    for layer_id in range(len(cache)):
        for kk,memory in enumerate(cache[layer_id]):
            assert memory.shape[0]==n*R and memory.shape[2]==L
            for j,(unit,idx) in enumerate(parts):
                i=2*j*R
                # Read from intact slots, write only to separate intervention rows.
                for typ,arm in [('speech',1),('sender',3)]:
                    sites=idx[typ]
                    lo=memory[i,:,sites,:]
                    hi=memory[i+R,:,sites,:]
                    delta=hi.float()-lo.float()
                    assert torch.isfinite(delta).all()
                    e=delta.square().sum().double()
                    memory[i+arm,:,sites,:]=hi;memory[i+R+arm,:,sites,:]=lo
                    en[j*2:j*2+2,arm]+=e
                    if typ=='speech':
                        g=torch.Generator().manual_seed(CACHESEED+unit*1000+2*layer_id+kk)
                        sign=(2*torch.randint(0,2,size=tuple(delta.shape),generator=g)-1).float()
                        left=(lo.float()+sign*delta).to(memory.dtype)
                        right=(hi.float()-sign*delta).to(memory.dtype)
                        memory[i+2,:,sites,:]=left;memory[i+R+2,:,sites,:]=right
                        en[j*2,2]+=(left.float()-lo.float()).square().sum().double()
                        en[j*2+1,2]+=(right.float()-hi.float()).square().sum().double()
    assert torch.isfinite(en).all() and (en[:,1:]>0).all()
    assert ((en[:,2]/en[:,1]-1).abs()<.04).all()
    K=8
    cache.batch_repeat_interleave(K)
    tails=[u for c in seqs for _ in ARMS for u in c[1]]
    assert len(tails)==n*R*K
    y=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in tails],batch_first=True,padding_value=net.tk.pad_token_id)
    m=mask.repeat_interleave(R*K,dim=0)
    pos=m.sum(1,keepdim=True)+torch.arange(y.shape[1])[None,:]
    h=model(input_ids=y,attention_mask=torch.cat([m,torch.ones_like(y)],dim=1),position_ids=pos,past_key_values=cache,use_cache=True,return_dict=True).last_hidden_state
    hv=h[torch.arange(len(tails)),torch.tensor([len(s)-1 for s in tails])]
    logits=torch.nn.functional.linear(hv.float(),net.net.lm_head.weight[net.labels('ABC')].float()).numpy()
    assert np.isfinite(logits).all()
    return logits.reshape(n//2,2,R,K,3),en.reshape(n//2,2,R).numpy()
from scipy.special import softmax
def prefix_cases(mem,rows):
    rng=random.Random(CACHESEED)
    x=[]
    for case in rows:
        if case['dataset'] not in ('go','meld'):continue
        items=case['items'];slots=rng.sample(range(3),2)
        x.append(row(rng,case['dataset'],case['cluster'],[r[1] for r in items],[items[j][2] for j in slots],slots))
    assert len(x)==658
    assert [{k:v for k,v in u.items() if k not in ['cluster','text']} for u in x]==mem['rows'][:658]
    x+=mem['rows'][658:]
    assert uid([[q['group'],q['slots'],q['goals'],q['text']] for q in x])==mem['groups']
    calls=[[[uid(chat(before(j,z)[0]+s)) for s in after(j)] for z in range(2)] for j in x]
    assert uid(calls)==mem['prompts']
    return x
def cache_scores(bundle,npz,ref):
    mem=bundle['cache']
    order=mem['rows']
    truth=np.array([[[[file_label(w,z,m,h) for h in (0,1)] for m in (0,1)] for z in (0,1)] for w in order])
    ix=np.eye(3)[truth][:,:,None,None]
    assert np.array_equal(ix[:,::-1],ix[:,:,:,:,::-1])
    for tag,v in mem['raw'].items():
        logits=np.asarray(v['scores']);e=np.asarray(v['energy'])
        assert logits.shape==(904,2,4,8,3) and uid(v['scores'])==v['digest']
        assert e.shape==(904,2,4) and np.all(e[:,:,1:]>0.) and np.all(e[:,:,0]==0.)
        for g in v['sites']:
            assert len(g['sender'])==2 and len(g['speech'])>=2
            assert not set(g['sender']).intersection(g['speech'])
        sm=softmax(logits,-1).reshape(904,2,4,2,2,2,3)
        for source in ('report','meld','go'):
            keep=[i for i,x in enumerate(order) if x['group']==source]
            for key,a in [('donor',ix[:,::-1]),('recipient',ix)]:
                y=(sm*a).sum(-1)[keep]
                np.testing.assert_allclose(y,npz[tag+'memory'+source+'__'+key],atol=1.e-9,rtol=0.)
        dev=[]
        for a in v['audit']:
            np.testing.assert_allclose(logits[a['unit'],0,0],a['cached'],atol=1.e-9,rtol=0.)
            def lognorm(x,dtype):
                # Uncached outputs arrived as Python lists. The worker retained cached logits as float32.
                raw=np.asarray(x,dtype=dtype)
                return np.exp(raw-np.logaddexp.reduce(raw,axis=-1,keepdims=True))
            dev.append(np.abs(lognorm(a['direct'],np.float64)-lognorm(a['cached'],np.float32)).max())
        orig=ref['context'+tag]['audit']
        np.testing.assert_allclose([max(dev),len(dev),np.max(abs(e[:,:,2]/e[:,:,1]-1))],
            [orig['maxdev'],orig['n_audit'],orig['max_norm_dev']],atol=32*np.finfo(np.float32).eps,rtol=0.)
        print('Verified',tag,'all',logits.size//3,'late-query score vectors and both file keys.')
def key(s):return hashlib.sha256(('27122717:'+s).encode()).hexdigest()

def read(f):
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==SHA
    avail=[]
    with zipfile.ZipFile(f) as z:
        for p in sorted(z.namelist()):
            if not '/delitoolkit/delidata_corpus/' in p or len(p.split('/')[-1])!=36:continue
            data=list(csv.DictReader(io.StringIO(z.read(p).decode()),delimiter='\t',skipinitialspace=True))
            init=data[0]
            assert init['message_type']=='INITIAL'
            gid=init['group_id']
            players=json.loads(init['sol_tracker_all'])
            cards=init['original_text'].split('&&')[-1].split(',')
            assert len(set(cards))==4
            sel=[int(c in 'AEIOU' or (c.isdigit() and int(c)%2==1)) for c in cards]
            assert sum(sel)==2
            sequence=collections.defaultdict(list)
            for i,row in enumerate(data[1:],1):
                val=row['original_text']
                speaker=row['origin']
                if row['message_type']!='MESSAGE' or speaker not in players or len(val.split())<5:continue
                assert not re.search(r'https?:|\b\S+@\S+\.\w+',val)
                anon=re.sub(r'\b(?:'+'|'.join(map(re.escape,sorted(players,key=len,reverse=True)))+r')\b','[name]',val,flags=re.I)
                sequence[speaker].append((i,' '.join(anon.split())))
            present=sorted([u for u,msgs in sequence.items() if len(msgs)>=2],key=lambda u:key(gid+u))
            if len(present)<3:continue
            users=present[:3]
            rows=[sequence[k][:2] for k in users]
            # Never infer an initial ballot from later submissions or solution mentions.
            ballot=[players[k] for k in users]
            valid=all(set(l)<=set(cards) and len(set(l))==len(l) for l in ballot)
            mistakes=[sum(int(c in l)!=correct for c,correct in zip(cards,sel)) for l in ballot] if valid else []
            avail.append((dict(id=gid,earlier=[r[0][1] for r in rows],later=[r[1][1] for r in rows]),dict(group=gid,ntalkers=len(present),valid=valid,
                card_errors=mistakes,cards=cards,selected=ballot,positions=[[i for i,s in m] for m in rows])))
    assert len(avail)==302 and len(set(x[0]['id'] for x in avail))==302
    rng=random.Random(27122717)
    perms=list(itertools.permutations(range(3)))
    shuffle=(perms*51)[:302]
    rng.shuffle(shuffle)
    xs=[];gold=[]
    for (x,m),o in zip(avail,shuffle):
        x['later']=[x['later'][i] for i in o]
        m['source']=o
        xs.append(x);gold.append(m)
    return xs,gold

def pair(s,t):
    return choice('Two contributions to the same group discussion of a card puzzle.\nEarlier comment: '+s+'\nLater comment: '+t+'\nDid the same person write both comments?')

def pairs(data):
    for x in data:
        for s in x['earlier']:
            for t in x['later']:yield pair(s,t)

def menu(x,j):
    return choice('Earlier comments on a card puzzle come from different players. Who wrote the following later comment?\nLater comment: '+x['later'][j]+'\nChoose the earlier comment by that player.',tuple(x['earlier']))

def menus(data):
    for x in data:
        for j in range(3):yield menu(x,j)

def affects(data):
    for x in data:
        for t in x['later']:yield emotional(t)

def check_dialogues(x,g):
    return dict(public=uid(x),labels=uid(g),pairs=stamps(pairs(x)),menu=stamps(menus(x)),emotion=stamps(affects(x)))

def main():
    global CACHE
    bundle=json.loads(gzip.decompress((ROOT/'corpora.json.gz').read_bytes()))
    x=triples(bundle['sample'])
    assert uid(x)==bundle['triples']
    all8,skip=groups(x);assert skip==bundle['excluded']
    labels=np.array([[u[2] for u in r] for r in all8])
    assert len(set(labels.ravel()))==27
    data=np.load(ROOT/'scores.npz',allow_pickle=False)
    def verify(x,y):
        if isinstance(x,dict):
            assert set(x)==set(y)
            for key in x:verify(x[key],y[key])
        else:np.testing.assert_allclose(x,y,rtol=0,atol=1.e-7)
    ref=json.loads((ROOT/'results.json').read_text())
    cache_scores(bundle,data,ref)
    chat=bundle['chat'];people={}
    for t in ('25','3'):
        if t+'chat__source' not in data:continue
        q=people[t]={k:data[t+'chat__'+k] for k in ('raw','source','pri')}
        np.testing.assert_array_equal(q['source'],chat['idx'])
        ans=score_chat(q)
        verify(ans,ref['chat'+t])
        if 'share'+t in ref:
            verify(check_collection(q),ref['share'+t])
            print("   Weighted pairs and observed human authors",t,len(q['raw']))
            if t=='3':
                assert test()['examples']==200
                print("   Checked 200 independent nonlinear programs for bounded author weights")
        print('Checked spontaneous repetition in',ans['cells']['0']['n'],'teams and',ans['cells']['0']['valid_pairs'],'pairs of distinct speakers, model',t)
    for t in ('25','3'):
        if 'sharearc'+t in ref:
            arr=dict(test=(data[t+'brief__yes'].mean(-1),data[t+'arc__yes'][372:].mean(-1),data[t+'arc__source'][372:]),
                     valid=(data[t+'fresh__allbrief'].mean(-1),data[t+'fresh__allrich'].mean(-1),data[t+'fresh__source']))
            verify(arc_certificate(arr),ref['sharearc'+t])
            if 'sharecase' in ref:verify(example(arr),ref['sharecase'][t])
            if 'attendance' in ref:
                verify(attendance(arr),ref['attendance'][t])
                print('   Verified attendance checks and paired comparisons in 4620 panels',t)
            print("   Checked all repetitions and ordinary ARC panels with a two-thirds bound",t)
    devel=regroup(bundle['go_development'])
    batch=np.array([[u[2] for u in g] for g in devel])
    assert not ({x[1] for x in bundle['go_development']}&{x['quote'] for x in bundle['sample']['go']})
    for t in ['25','3']:
        if t+'temper8__rank' in data:np.testing.assert_array_equal(np.argsort(np.argsort(batch,axis=1),axis=1),data[t+'temper8__rank'])
        if t+'octave__rank' in data:np.testing.assert_array_equal(np.argsort(np.argsort(labels,axis=1),axis=1),data[t+'octave__rank'])
        if t+'panels__order' in data:
            ord8=np.argsort(np.argsort(labels,axis=1),axis=1)
            np.testing.assert_array_equal(data[t+'panels__order'],ord8)
            assert data[t+'panels__ell'].shape==(210,8,8,2)
        for task in ('go','meld'):
            if t+task+'__truth' not in data:continue
            g=[z for z in x if z['dataset']==task]
            lab=np.array([[u[2] for u in r['items']] for r in g])
            H=(lab[:,:,None]==np.sort(lab,axis=1)[:,None,:])
            np.testing.assert_array_equal(data[t+task+'__truth'],H)
            clusters=np.unique([r['cluster'] for r in g],return_inverse=True)[1]
            assert np.array_equal(np.equal.outer(clusters,clusters),np.equal.outer(data[t+task+'__blocks'],data[t+task+'__blocks']))
        if t+'deli__valid' in data:
            np.testing.assert_array_equal(data[t+'deli__valid'],bundle['valid'])
            np.testing.assert_array_equal(data[t+'deli__source'],np.argsort(bundle['roles'],axis=1))
            np.testing.assert_array_equal(data[t+'deli__strict'],np.array(bundle['errors'])/4.)
    for src in sys.argv[1:]:
        p=Path(src)
        if p.is_dir():
            CACHE=p
            orig={k:build(k) for k in ('meld','go')}
            assert protect(orig)==bundle['sample']
            y={k:[v for v in z['items'] if v['split']=='test' and (k=='meld' or v['answer']!='neutral')] for k,z in orig.items()}
            r=triples(y)
            assert uid(publicmeta(r))==bundle['triples']
            prefix_cases(bundle['cache'],r)
            assert relative(names(r))==bundle['test'] and stamps(tasks(groups(r)[0]))==bundle['hashed8']
            dx=[[z['id'],z['quote'],z['answer']] for z in orig['go']['items'] if z['split']=='dev' and z['answer']!='neutral']
            assert [[i,sha(t),k] for i,t,k in dx]==bundle['go_development']
            assert stamps(tasks(regroup(dx)))==bundle['eight_dev']
            assert stamps(menus8(groups(r)[0]))==bundle['eight_choices']
            print('Checked original emotion corpora, grouping and all prompt fingerprints.')
        else:
            d,g=read(p)
            assert check_dialogues(d,g)==bundle['deli']
            assert [list(i['source']) for i in g]==bundle['roles']
            assert [i['valid'] for i in g]==bundle['valid']
            assert [i['card_errors'] if i['valid'] else [0,0,0] for i in g]==bundle['errors']
            pub,key=chatcut(p)
            assert chat['set']==uid(pub) and chat['authors']==uid(key)
            assert chat['idx']==[one['persons'] for one in key]
            assert stamps(pairs(pub))==chat['pairs'] and stamps(affects(pub))==chat['priority']
            for t,q in people.items():
                assert chat['linked'][t]==uid([[[u,r] for u,r in zip(pairs(pub),q['raw'].reshape(-1,2,2).tolist())],
                                              [[u,r] for u,r in zip(affects(pub),q['pri'].reshape(-1,2,2).tolist())]])
            print('Checked DeliData release, first ballots, unbalanced follow-up windows and prompt fingerprints.')
    print('Verified 97 MELD groups with distinct labels, 561 GoEmotions triples, 210 test and 80 development groups of eight and 302 DeliData groups.')
if __name__=='__main__':main()
