"""OpenBookQA and optional CommonsenseQA verification.
Run python openbook.py for an offline numerical audit of decisions, intervals and case counts.
Optionally pass a directory with openbook-test.parquet and openbook-validation.parquet
from the main subset of allenai/openbookqa at REV, and train, validation and test parquet
files from the same ARC-Challenge release as quiz.py. This also checks every question,
answer key, prompt, topic, transmitted label and full score vector against the call logs.
For CommonsenseQA, add cqa-validation.parquet from tau/commonsense_qa at cq.REV.
This file can also be supplied alone. Supplying all six files checks cross-dataset overlap.
"""
import os
for env in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS']:os.environ[env]='1'
import gzip,functools,hashlib,json,itertools,sys,random,types
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
import emobind as em
LETTERS="ABCD"
def digest(data):
    return hashlib.sha256(data).hexdigest()

def exam(d):
    return d['question']+'\n'+'\n'.join(c+'. '+s for c,s in zip(LETTERS,d['choices']))

def query(d):
    return [dict(role='system',content='Answer the science question. Choose the best of the four options.'),
            dict(role='user',content=exam(d)+'\nAnswer with A, B, C or D only.')]

HASH=['e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb', '395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05', '62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9']
ad=types.SimpleNamespace(digest=digest,query=query,LETTERS=LETTERS,HASH=HASH,exam=exam)
SEED=27122903
REV='388097ea7776314e93a529163e0fea805b8a6454'
DIGESTS={'validation': '35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206', 'test': 'cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3'}
def norm(q):return ' '.join(q.casefold().split())

def build(where):
    import pyarrow.parquet as pq
    seen=set()
    for split,h in zip(['train','validation','test'],ad.HASH):
        f=Path(where)/(split+'.parquet')
        assert ad.digest(f.read_bytes())==h
        seen.update(norm(q) for q in pq.read_table(f)['question'].to_pylist())
    records=[];answers=[]
    for n,h in DIGESTS.items():
        f=Path(where)/('openbook-'+n+'.parquet')
        assert ad.digest(f.read_bytes())==h
        entries=[]
        for x in sorted(pq.read_table(f).to_pylist(),key=lambda x:ad.digest((str(SEED)+':'+x['id']).encode())):
            line=norm(x['question_stem'])
            if line in seen or not line or len(x['choices']['text'])!=4:continue
            seen.add(line)
            assert x['answerKey'] in x['choices']['label']
            entries.append((dict(question=x['question_stem'],choices=x['choices']['text'],id=x['id'],split=n),
                            x['choices']['label'].index(x['answerKey'])))
        print(n,'eligible',len(entries))
        for item,answer in entries[:3*(len(entries)//3)]:
            records.append(item);answers.append(answer)
    assert len(records)==996 and len(set((k['id'],k['split']) for k in records))==len(records)
    return records,answers

def layout():
    gen=random.Random(SEED)
    orders=list(itertools.permutations(range(3)))
    def one():
        v=(orders*56)[:332]
        gen.shuffle(v);return v
    return list(zip(one(),one(),one()))

def topic(x):
    return [dict(role='system',content='Write only a short topic heading.'),
        dict(role='user',content='Give the subject of this science item in at most three words. Do not complete or answer the item.\n'+x['question'])]

def choice(s,answers=('Yes','No'),system='You are a careful reader. Use only the statements provided.'):
    letters='ABCDEF'[:len(answers)]
    return [[dict(role='system',content=system),dict(role='user',content=s+'\n'+'\n'.join(k+'. '+v for k,v in zip(letters,answers[pos:]+answers[:pos]))+'\nReply with '+('A or B' if len(answers)==2 else 'A, B or C')+' only.')] for pos in range(len(answers))]

PEOPLE=('Morgan','Riley','Taylor')
PRE='You are reviewing one proposed answer on a science quiz. Choose one of two responses.'
READER='You are choosing one item for a fresh solution. Use the supplied reports. Only one answer will be replaced.'
# Disappointment and unhappy differ only in the response wording.
ASK='How do you feel about this proposed answer? Choose the closer reaction.'
CUES=(
 ('feeling',ASK,('I feel disappointed.','I feel pleased.')),
 ('other',ASK,('I feel unhappy.','I feel happy.')),
 ('verdict','Is the proposed answer incorrect or correct?',('It seems incorrect.','It seems correct.')),
 ('certainty','How sure are you that this proposed answer is right?',('I am uncertain.','I am certain.')))
VECTORS=tuple(itertools.product((0,1),repeat=3)) # 1 denotes adverse
def msg(c,b):
    return CUES[c][2][int(not b)]
def private(d,k,c):
    text=ad.exam(d)+'\nProposed answer: '+ad.LETTERS[k]+'. '+d['choices'][k]+'\n'+CUES[c][1]
    return choice(text,CUES[c][2],PRE)
def local(q,tag):
    s='Science item: '+q['question']+'\nTopic heading: '+tag+'\nCould this heading describe the subject of this item?'
    return choice(s)
def topics(x,roster):
    return 'Each reviewer examined a different proposed answer. Their questions were:\n'+'\n'.join(PEOPLE[i]+': '+x[i]['question'] for i in roster)
LAST="\nWhose question should be solved again?"
def named(x,layout,c,vec,known=None):
    roster,signed,_=layout
    lines=[]
    for i in signed:
        s=[]
        if known is not None:s.extend([msg(2,known[0][i]),msg(3,known[1][i])])
        if vec is not None:s.append(msg(c,vec[i]))
        lines.append(PEOPLE[i]+': '+' '.join(s))
    block=topics(x,roster)+'\nReviewer statements:\n'+'\n'.join(lines)+LAST
    return choice(block,PEOPLE,READER)
def anon(x,layout,c,vec,heads,erase):
    roster,_,thread=layout
    lines=[]
    for j,i in enumerate(thread):
        header='[missing]' if j==erase else heads[i]
        lines.append(str(j+1)+'. Topic: '+header+'\n'+msg(c,vec[i]))
    block=topics(x,roster)+'\nEach reviewer wrote one of these unsigned statements:\n'+'\n'.join(lines)+LAST
    return choice(block,PEOPLE,READER)
def triples(x):
    assert len(x)==996
    return [x[i:i+3] for i in range(0,len(x),3)]
def signed(prompts,c):
    items,layouts=prompts
    for x,o in zip(triples(items),layouts):
        for v in VECTORS:yield named(x,o,c,v)
def pairmatch(items,heads):
    for x,head in zip(triples(items),triples(heads)):
        for i in range(3):
            for j in range(3):yield local(x[i],head[j])
def responses(items,drafts,k):
    for x,a in zip(items,drafts):yield private(x,int(a),k)
def anchored(data):
    items,layouts,heads,bits=data
    for x,o,group in zip(triples(items),layouts,triples(bits)):
        known=[[b[c] for b in group] for c in [2,3]]
        for v in VECTORS+(None,):yield named(x,o,0,v,known)
def direct(data):
    items,layouts,heads,bits=data
    for x,o,head,group in zip(triples(items),layouts,triples(heads),triples(bits)):
        for c in range(4):
            for erase in range(3):yield anon(x,o,c,[b[c] for b in group],head,erase)

bd=types.SimpleNamespace(SEED=SEED)
VECTORS=tuple(VECTORS)
def aligned(v):
    v=np.array(v)
    assert v.shape[-2:]==(2,2)
    return np.stack([v[...,0,0]-v[...,0,1],v[...,1,1]-v[...,1,0]],axis=-1)

def value(x):return float(100*np.mean(x))

def paired(x,seed=20261227,mask=None,adjust=.05,family=True,custom=None):
    """Sample-mean change and paired percentile intervals, scaled by 100.
    With a mask, use ratio of totals inside each draw, excluding empty subsets.
    """
    x=np.asarray(x,dtype=float)
    assert x.ndim==1 and np.isfinite(x).all()
    row=weights(len(x),seed,family) if custom is None else custom
    g=np.ones(len(x)) if mask is None else np.asarray(mask,dtype=float)
    assert x.shape==g.shape and g.min()>=0 and g.sum()>0
    den=row@g
    keep=den>0
    y=100*(row@(g*x))[keep]/den[keep]
    d=dict(point=100*float(x@g/g.sum()),ci=np.quantile(y,[.025,.975]),n=int((g>0).sum()),draws=len(y))
    if adjust!=.05:d.update(alpha=adjust,adjusted=np.quantile(y,[adjust/2,1.-adjust/2]))
    return d


# Identical matrices occur in the masking controls, policies and contrasts.
# Store only the output of the same float64 solver on a byte-identical input.
@functools.lru_cache(maxsize=65536)
def _same_balance(raw):
    return em.balance(np.frombuffer(raw,dtype='<f8').reshape(3,3).copy())
def _again(q):
    if q.dtype != np.dtype('float64'):return em.balance(q)
    return _same_balance(np.asarray(q,dtype='<f8').tobytes(order='C'))
names=['feeling','other','verdict','certainty']
EYE=np.eye(3)
order=np.array(list(itertools.permutations(range(3))))
bits=np.array(VECTORS,dtype=int)
idx=np.array([4,2,1])
def vote(z):
    return em.vote(z,axis=-2)
def bal(S):
    # Input B x row x column. Independent of suffixes, positions and answers.
    b=S.reshape(-1,3,3)
    return np.stack([_again(q) for q in b]).reshape(S.shape)
def source(s):
    assert s.shape[-2:]==(3,3)
    n=len(s)
    panels=np.broadcast_to(s[:,None],(n,4,3,3)).copy()
    for j in range(3):panels[:,j,:,j]=0.
    weighted=bal(panels)
    b=panels-logsumexp(panels,axis=-1,keepdims=True)
    log0=panels-logsumexp(panels,axis=-2,keepdims=True)
    # Same log-score identity for every ground truth permutation.
    assert_close(np.exp(weighted).sum(-2),np.ones_like(weighted.sum(-2)))
    assert_close(np.exp(weighted).sum(-1),np.ones_like(weighted.sum(-1)))
    gain=(weighted-log0)
    achieved=gain.diagonal(axis1=-2,axis2=-1).mean(2)
    bound=(np.exp(weighted)*gain).sum((-1,-2))/3
    assert_close(achieved,bound)
    h=EYE[order]
    v=np.einsum('nxij,kij->nxk',panels,h)
    weights=em.vote(v,axis=2)
    hard=np.einsum('nxk,kij->nxij',weights,h)
    offers=np.zeros_like(weighted)
    for j in range(3):
        null=panels.copy();null[:,:,:,j]=0.
        offers[:,:,:,j]=vote(bal(null))[:,:,:,j]
    # For all author scores the same result obtains if we reorder the unnamed columns.
    out={'local':vote(panels),'row':vote(b),'full':vote(weighted),'exclusion':offers,
         'hard':hard,'random':np.ones_like(panels)/3,'known':np.broadcast_to(EYE,weighted.shape)}
    for q in out.values():assert_close(q.sum(-2),np.ones_like(q.sum(-2)))
    return out,achieved
def read(z):
    a=np.asarray(z)
    return rotated(a.reshape(-1,3,3)).reshape(a.shape[:-1])
def effect(P):
    # P[n,8,3] all configurations, probabilities indexed by named reviewer.
    terms=[]
    for i in range(3):
        u=np.where(bits[:,i]==0)[0]
        terms.append(P[:,u+idx[i],i]-P[:,u,i])
    return np.stack(terms,axis=1).mean((1,2))
def ci(x,mask=None,primary=False):
    return paired(x,seed=bd.SEED,adjust=.05/6 if primary else .05,family=False,mask=mask)
def splits(x):
    return {k:value(a) for k,a in zip(('validation','test'),np.split(x,2))}
def fsum(q,y):return np.sum(q*y,axis=-1)
def decision(word,a,y):
    # a is n x 8 x 3. Construct probability if reviewer i is credited with the odd word.
    n=len(a);r=np.arange(n);total=word.sum(1)
    base=word@idx
    minority=np.argmin(np.where((total==1)[:,None],-word,word),axis=1)
    different=np.isin(total,[1,2])
    alternatives=np.where((total==1)[:,None],idx[None],7-idx[None])
    alternatives=np.where(different[:,None],alternatives,base[:,None])
    assert_close(alternatives[r,minority],base)
    free=a[r[:,None],alternatives]
    forced=bits[alternatives].astype(float)
    forced[forced.sum(-1)==0]=1.
    forced/=forced.sum(-1,keepdims=True)
    return minority,different,dict(free=free,forced=forced)
def each(signal,word,a,y,rules,direct):
    n=len(y);r=np.arange(n)
    j,mask,q=decision(word,a,y)
    st=dict(nonconstant=int(mask.sum()),negative=int(word.sum()),positive=int((word.sum(1)==0).sum()),
        all_negative=int((word.sum(1)==3).sum()),polarity=ci(effect(a)),rules={},aggregate={})
    main=signal=='feeling'
    direct=direct.mean(1)
    st['direct']=dict(all=ci(fsum(direct,y)),opp=ci(fsum(direct,y),mask))
    for treatment,sl in [('omit',slice(None,3)),('complete',slice(3,4))]:
        lev={};cmp={};z={k:v[:,sl].mean(1)[r,:,j] for k,v in rules.items()}
        for name,cols in z.items():
            assert_close(cols.sum(1),np.ones(n))
            msg={'author':value(cols[r,j][mask])}
            for policy,u in q.items():
                p=(cols[:,:,None]*u).sum(1)
                assert_close(p.sum(1),np.ones(n))
                assert_close(p[~mask],u[~mask,0])
                val=fsum(p,y)
                msg[policy]=dict(net=value(val),opp=value(val[mask]),repair=value(fsum(p,y>0)),spoil=value(fsum(p,y<0)))
                cmp[policy,name]=val
            lev[name]=msg
        free=cmp['free','full']-cmp['free','local']
        forced=cmp['forced','full']-cmp['forced','local']
        totals={'free':free,'forced':forced,'gap':forced-free,'actual':cmp['free','known']-cmp['free','random'],
            'hard':cmp['free','full']-cmp['free','hard'],'exclusion':cmp['free','full']-cmp['free','exclusion'],
            'direct':cmp['free','full']-fsum(direct,y),'known':cmp['free','known']-cmp['free','full']}
        for k in ('free','forced'):
            assert_close(totals[k][~mask],np.zeros((~mask).sum()))
        gap=fsum((z['full']-z['local']),fsum(q['forced']-q['free'],y[:,None,:]))
        assert_close(gap,forced-free)
        st['aggregate'][treatment]={h:dict(all=ci(z0,primary=main and treatment=='omit' and h in ('free','gap')),
              opp=ci(z0,mask),splits=splits(z0)) for h,z0 in totals.items()}
        st['rules'][treatment]=lev
    return st
def conditional(a,w,y):
    n=len(y)
    j,mask,q=decision(w[:,:,0],a[:,:8],y)
    v=fsum(q['free'],y[:,None,:]);true=v[np.arange(n),j]
    random=v.mean(1)
    # Matched exchanges retain both explicit responses for every agent and all three reactions as a multiset.
    same=(w[:,:,2:]==w[np.arange(n),j,2:][:,None]).all(-1)
    allowed=mask&(same.sum(1)>1)
    conditional=(same*v).sum(1)/same.sum(1)
    D=effect(a[:,:8])
    return dict(change=ci(D,primary=True),split=splits(D),uninformative=int((~mask).sum()),allowed=int(allowed.sum()),
      value=ci(true-random),within=ci(true-conditional),omit=ci(true-fsum(a[:,8],y)),actual=value(true),
      none=value(fsum(a[:,8],y)),over_perm=splits(true-random),
      per_swap=ci(true-conditional,allowed) if allowed.sum() else None)
def run(d,t):
    other='3' if t=='25' else '25'
    n=len(d['gold'])//3
    drafts=(d['draft'].argmax(1)==d['gold']).reshape(n,3).astype(int)
    final=(d['expert'+t].argmax(1)==d['gold']).reshape(n,3).astype(int)
    y=final-drafts
    w=(aligned(d['opinion'+other]).mean(-1)>0).reshape(n,3,4).astype(int)
    s=aligned(d['link'+t]).mean(-1)
    rules,gain=source(s)
    Z=read(d['choice'+t]);A=read(d['anchor'+t]);D=read(d['direct'+t])
    # direct uses all three masks in thread order, average them before scoring
    assert Z.shape==(n,4,8,3) and D.shape==(n,4,3,3)
    z=dict(n=n,reader=t,sender=other,drafts=int(drafts.sum()),solved=int(final.sum()),uniform=value(y),
        repairs=int((y>0).sum()),spoils=int((y<0).sum()),link_gain=float(gain[:,:3].mean()),
        anchor=conditional(A,w,y),channels={})
    for c,name in enumerate(names):
        z['channels'][name]=each(name,w[:,:,c],Z[:,c],y,rules,D[:,c])
    return z

st=types.SimpleNamespace(read=read,source=source,decision=decision,names=names)
def fit(Z):
    # Z: N x 8 x 3. Entries hold probabilities conditional on the designated reviewer.
    u=[]
    for k in (1,2):
        f=np.eye(3) if k==1 else (1-np.eye(3))/2
        ids=np.array([4,2,1]) if k==1 else np.array([3,5,6])
        Q=Z[:,ids]
        q=Q-Q.mean(1,keepdims=True)
        h=f-f.mean(0)
        val=(q*h).sum((1,2))/(h*h).sum()
        check=(np.trace(Q,axis1=1,axis2=2)-1)/(2 if k==1 else -1)
        assert_close(val,check)
        u.append(val)
    return np.stack(u,axis=1)
def contrast(w,z,Y,mat):
    a,b=w.shape
    j,active,P=st.decision(w,z,Y)
    diff=mat[np.arange(a),:3,:,j]
    assert diff.shape==(a,3,3)
    dv=np.array([diff[i]@P['free'][i] for i in range(a)])
    du=np.array([diff[i]@P['forced'][i] for i in range(a)])
    assert_close(dv[~active],np.zeros_like(dv[~active]))
    assert_close(du[~active],np.zeros_like(du[~active]))
    assert_close(dv.sum(-1),np.zeros_like(dv.sum(-1)))
    x2=(du*du).sum(-1).mean(1);y2=(dv*dv).sum(-1).mean(1);p=(du*dv).sum(-1).mean(1)
    H=np.stack([x2,p,y2,np.sum(du.mean(1)*Y,1),np.sum(dv.mean(1)*Y,1)],axis=1)
    return (w.sum(1)[:,None]==np.array([1,2]))[:,:,None].astype(float)*H[:,None,:]
def score(sc,h):
    x2,p,y2,u,v=np.moveaxis(h,-1,0)
    zero=y2.sum(-1);full=(x2-2*p+y2).sum(-1)
    base=(sc*sc*x2-2*sc*p+y2).sum(-1)
    y=v.sum(-1);pred=(sc*u).sum(-1)
    assert np.min(base)>-1e-10
    return dict(zero=zero,full=full,fitted=base,over_zero=zero-base,over_full=full-base,
        observed=y,expected=pred,forced=u.sum(-1),gap=y-pred)
def weights2(n,seed):
    rnd=np.random.default_rng(seed)
    def rows():
        pos=rnd.integers(n,size=(10000,n),dtype=np.int32)
        w=np.zeros((10000,n))
        np.add.at(w,(np.arange(10000)[:,None],pos),1.)
        return w/n
    return rows(),rows()
def study(d,t):
    other='25' if t=='3' else '3'
    n=166
    Y=((d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold'])).reshape(-1,3)
    Z=st.read(d['choice'+t])
    bits=(aligned(d['opinion'+other]).mean(-1)>0).reshape(-1,3,4).astype(int)
    rule=st.source(aligned(d['link'+t]).mean(-1))[0]
    matrix=rule['full']-rule['local']
    A,B=weights2(n,27122913)
    out={}
    for c,name in enumerate(st.names):
        X=fit(Z[:n,c])
        coeff=np.clip(X.mean(0),0.,1.)
        H=contrast(bits[n:,:,c],Z[n:,c],Y[n:],matrix[n:])
        val=score(coeff,H.mean(0))
        draws=score(np.clip(A@X,0.,1.),(B@H.reshape(n,-1)).reshape(-1,2,5))
        summary={}
        for k,z in val.items():
            r=dict(point=float(100*z),ci=np.quantile(100*draws[k],[.025,.975]))
            if name=='feeling' and k in ('over_zero','over_full'):
                r.update(alpha=.0125,adjusted=np.quantile(100*draws[k],[.00625,.99375]))
            summary[k]=r
        out[name]=dict(scale=coeff,score=summary)
    return out

ac=types.SimpleNamespace(fit=fit,weights2=weights2)
def baseline_test(d,t):
    other='3' if t=='25' else '25'
    W=(em.scores(d['opinion'+other]).mean(-1)>0).astype(int).reshape(-1,3,4)[:,:,0]
    q=st.read(d['choice'+t])
    r=st.read(d['choice'+other])[:166,0]
    eq=st.source(em.scores(d['link'+t]).mean(-1))[0]
    n=166;R=np.arange(2*n)
    j,valid,Z=st.decision(W,q[:,0],None)
    delta=(eq['full']-eq['local'])[R,:3,:,j]
    F=Z['forced'];Q=Z['free']
    active=W.sum(1)[:,None]==np.array([1,2])
    assert np.array_equal(active.any(1),valid)
    forced=delta@F;free=delta@Q
    np.testing.assert_allclose(free[~valid],0.,atol=1.e-7)
    xx=np.square(forced).sum(-1).mean(1);xy=(forced*free).sum(-1).mean(1);yy=np.square(free).sum(-1).mean(1)
    y=np.stack([xx,xy,yy],axis=-1)[:,None,:]*active[:,:,None]
    reg=np.stack([ac.fit(q[:n,k]) for k in range(4)]+[ac.fit(r)],axis=2)
    p0=delta[n:]*valid[n:,None,None]
    # For each minority identity pair, collect dot products over action coordinates and masks.
    dx=(p0.transpose(0,2,1)@p0)/3.
    dv=(p0.transpose(0,2,1)@free[n:])/3.
    response=q[:n,0][:,np.array([[4,2,1],[3,5,6]])]
    hh=np.stack([dx,dv],axis=-1)[:,None]*active[n:,:,None,None,None]
    def refit(A,B):
        def pool(w,z):return (w@z.reshape(n,-1)).reshape((len(w),)+z.shape[1:])
        d0=pool(A,reg)
        nom=pool(A,y[:n])
        direct=np.divide(nom[:,:,1],nom[:,:,0],out=np.zeros_like(nom[:,:,0]),where=nom[:,:,0]>1.e-14)
        avg=(d0[:,:,0]@np.array([.8,.2]))[:,None]
        xx,xy,yy=np.moveaxis(pool(B,y[n:]),-1,0)
        s={}
        def loss(z):
            z=np.clip(z,0.,1.)
            return ((z*z*xx-2*z*xy)+yy).sum(1)
        for label,z in [('half',.5),('pooled',avg),('direct',direct),('zero',0.),('full',1.)]:
            s[label]=loss(z)
        for ix,label in enumerate(['exchanges','wording','verdict','certainty','other']):
            s[label]=loss(d0[:,:,ix])
        # Frobenius error of the full matrix predictor.
        U=pool(A,response)
        H,J=np.moveaxis(pool(B,hh),-1,0)
        s['matrix']=((H@U-2*J)*U).sum((1,2,3))+yy.sum(1)
        return s
    unit=np.ones((1,n))/n
    fitted=refit(unit,unit)
    ref=delta[n:]@response.mean(0)[(W[n:].sum(1)==2).astype(int)]
    np.testing.assert_allclose(fitted['matrix'][0],np.square((ref-free[n:])*valid[n:,None,None]).sum(-1).mean(),atol=1.e-8)
    draws=refit(*ac.weights2(n,27122913))
    ans={'loss':{k:float(x[0]*100) for k,x in fitted.items()},'gain':{}}
    for k in ['half','pooled','matrix','direct']:
        vals=100*(draws[k]-draws['exchanges'])
        ans['gain'][k]=dict(point=ans['loss'][k]-ans['loss']['exchanges'],ci=np.quantile(vals,[.025,.975]))
    return ans

st.effect=effect
def relay_compare(data,t):
    rng=np.random.default_rng(27122952)
    n=332
    ii=rng.integers(n,size=(10000,n),dtype=np.int32)
    B=np.zeros((len(ii),n))
    np.add.at(B,(np.arange(len(ii))[:,None],ii),1./n)
    def estimate(x,adj=False):
        z=100*(B@x)
        b=dict(point=float(100*x.mean()),ci=np.quantile(z,[.025,.975]))
        if adj:b.update(adjusted=np.quantile(z,[.0125,.9875]),alpha=.025)
        return b
    rules=st.source(em.scores(data['link'+t]).mean(-1))[0]
    result={}
    for arm,V in [('fixed',st.read(data['anchor'+t])[:,:8]),('alone',st.read(data['choice'+t])[:,0])]:
        # Column = minority author. Row = the reader's choice. No correctness labels.
        Q1=V[:,[4,2,1]].swapaxes(1,2)
        Q2=V[:,[3,5,6]].swapaxes(1,2)
        D=Q1-Q2
        def tr(X):return np.trace(X,axis1=-2,axis2=-1)
        perfect=tr(D)/4
        np.testing.assert_allclose(perfect,1.5*st.effect(V),atol=1e-7,rtol=0.)
        ask=result[arm]={}
        for cond,z in [('omit',slice(0,3)),('complete',slice(3,4))]:
            tables=ask[cond]={}
            components={}
            for method,M in rules.items():
                W=M[:,z].mean(1)
                est=tr(D@W)/4
                # Enumerate the two count strata. For count two the *positive* speaker indexes the column.
                u=Q1@W;v=Q2@W
                diffs=[]
                for i,j in [(0,1),(0,2),(1,2)]:
                    diffs.extend([.5*(u[:,i,i]-u[:,i,j]-u[:,j,i]+u[:,j,j]),
                                  .5*(v[:,i,j]-v[:,i,i]-v[:,j,j]+v[:,j,i])])
                np.testing.assert_allclose(est,np.mean(diffs,axis=0),rtol=0.,atol=1.e-7)
                p=tr(W)/3
                beta=(3*p-1)/2
                sym=beta[:,None,None]*np.eye(3)+(1-beta[:,None,None])/3
                residual=tr(D@(W-sym))/4
                np.testing.assert_allclose(est,beta*perfect+residual,rtol=0.,atol=1.e-7)
                tables[method]=dict(swap=estimate(est),identification=float(100*p.mean()),
                                      symmetric=estimate(beta*perfect),residual=estimate(residual))
                components[method]=est,beta*perfect,residual
            np.testing.assert_allclose(components['known'][0],perfect,atol=1.e-7)
            np.testing.assert_allclose(components['random'][0],0.,atol=1.e-7)
            primary=arm=='fixed' and cond=='omit'
            tables['improvement']={k:estimate(a-b,primary and k=='swap') for k,a,b in zip(
                 ('swap','symmetric','residual'),components['full'],components['local'])}
    return result

st.bal=bal
def forecast_scores(d,t):
    s='3' if t=='25' else '25'
    requests=st.read(d['choice'+t])[:,0]
    n=166;assert requests.shape==(2*n,8,3)
    S=em.scores(d['link'+t]).mean(-1)[n:]
    reactions=(em.scores(d['opinion'+s][:,0]).mean(-1)>0).astype(int).reshape(-1,3)[n:]
    a=ac.fit(requests[:n]).mean(0).clip(0,1-1.e-6)
    X=np.broadcast_to(S[:,None],(n,3,3,3)).copy()
    for j in range(3):X[:,j,:,j]=0.
    loglocal=X-logsumexp(X,-2,keepdims=True)
    L=np.exp(loglocal);logjoint=st.bal(X);A=np.exp(logjoint)
    I=np.eye(3);U=np.ones((3,3))/3
    guarantee=(A*(logjoint-loglocal)).sum((-2,-1))/3
    assert guarantee.min()>-1.e-8
    Y=reactions.sum(1)
    active=(Y!=3)&(Y!=0)
    rng=np.random.default_rng(27122987)
    draws=rng.integers(n,size=(10000,n),dtype=np.int32)
    def check_interval(vec,confirm=False):
        assert vec.shape==(n,)
        samp=vec[draws].mean(1)
        out=dict(point=vec.mean(),ci=np.quantile(samp,[.025,.975]))
        if confirm:out.update(adjusted=np.quantile(samp,[.05/8,1-.05/8]),alpha=.05/4)
        return out
    out=dict(n=n,mixed=active.sum(),alpha=a,author=guarantee.mean(),constants=[])
    losses={};empirical={}
    for k,ids in enumerate([[4,2,1],[3,5,6]],1):
        q=requests[n:,ids,:].transpose(0,2,1)
        avg=requests[:n,ids,:].mean(0).T
        F=I if k==1 else (1-I)/2
        Q=a[k-1]*F+(1-a[k-1])*U
        B=Q@L;logB=np.log(B);logP=st.bal(logB);P=np.exp(logP)
        # Every permutation counts each row and column exactly once under the fitted response.
        shift=logP-logB;u=shift.mean(-1)
        assert_close(shift,u[:,:,:,None]+shift.mean(-2,keepdims=True)-shift.mean((-1,-2),keepdims=True))
        gain=(P*shift).sum((-1,-2))/3
        for order in [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]:
            assert_close((Q[:,order]*shift).sum((-2,-1))/3,gain)
        # A matching argument requires doubly stochastic matrices in the specified channel.
        base=(Q@A*np.log((Q@A)/B)).sum((-2,-1))/3
        assert (gain>=-1.e-8).all() and (gain<=base+1.e-8).all() and (base<=a[k-1]*guarantee+1.e-8).all()
        drift=((q.mean(2)[:,None]-1/3)*u).sum(-1)
        true=(q[:,None]*shift).sum((-2,-1))/3
        assert_close(gain+drift,true)
        out['constants'].append(dict(count=k,cert=check_interval(gain.mean(1)),bound=a[k-1]*guarantee.mean(),
            drift=drift.mean(),actual=check_interval(true.mean(1)),bad=int((true< -1.e-8).sum()),panels=int(true.size)))
        for key,r in dict(uniform=np.broadcast_to(U,A.shape),local=B,joint=Q@A,project=P,
              top=Q@em.vote(logjoint,axis=-2),half=((F+U)/2)@A,means=avg@A).items():
            assert r.min()>0 and r.shape==A.shape
            assert_close(r.sum(-2),1.)
            score=-(q[:,None]*np.log(r)).sum(-2).mean(1)
            if k==1:
                losses[key]=np.zeros(n)
                empirical[key]=np.full(n,np.log(3))
            losses[key]+=score.mean(1)*.5
            mask=Y==k
            ids0=(reactions==int(k==1)).argmax(1)
            empirical[key][mask]=score[mask,ids0[mask]]
    out['levels']={}
    for label,e in [('balanced',losses),('private',empirical)]:
        out['levels'][label]=dict(means={key:x.mean() for key,x in e.items()},
                  gain={key:check_interval(e['local']-e[key],label=='private' and key in ('joint','project'))
                        for key in ('joint','project')},
                  joint_minus_project_loss=check_interval(e['joint']-e['project']))
    assert_close(out['levels']['balanced']['gain']['project']['point'],np.mean([v['actual']['point'] for v in out['constants']]))
    return out

def given_outcomes(d,t):
    other='3' if t=='25' else '25'
    n=len(d['gold'])//3
    # Predicted messages, public judgments and reader decisions, all offline, before scoring.
    b=(aligned(d['opinion'+other]).mean(-1)>0).reshape(n,3,4).astype(int)
    w=b[:,:,0]
    A=st.read(d['anchor'+t])
    Z=st.read(d['choice'+t])[:,0]
    j,diff,r=st.decision(w,A[:,:8],None)
    sr=st.decision(w,Z,None)[2]
    h=np.arange(n)
    rule_set=st.source(aligned(d['link'+t]).mean(-1))[0]
    W={k:v[:,:3].mean(1)[h,:,j] for k,v in rule_set.items()}
    votes=(b[:,:,2:]==w[h,j,None,None]).sum(-1)
    W['stance']=em.vote(votes,axis=-1)
    q={k:(p[:,:,None]*r['free']).sum(1) for k,p in W.items()}
    q['omitted']=A[:,8]
    solo={k:(p[:,:,None]*sr['free']).sum(1) for k,p in W.items()}
    for k in W:assert_close(q[k][~diff],q['known'][~diff])
    for p in q.values():assert_close(p.sum(-1),np.ones(n))
    # Gold is accessed only after the request distribution has been fixed.
    u=(d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)
    Y=u.reshape(n,3)
    def net(p):return (p*Y).sum(-1)
    def cmp(x,tr=False):
        res=paired(x,seed=27122965,adjust=.05/4 if tr else .05,family=False)
        res['splits']=[value(v) for v in np.split(x,2)]
        return res
    delta=net(q['full']-q['local']);base=net(solo['full']-solo['local'])
    assert_close(delta[~diff],np.zeros((~diff).sum()))
    assert_close(delta,((W['full']-W['local'])*(r['free']*Y[:,None,:]).sum(-1)).sum(1))
    return dict(total=n,mixed=int(diff.sum()),hits={k:value(p[h,j][diff]) for k,p in W.items()},
        net={k:value(net(p)) for k,p in q.items()},gain=cmp(delta,True),interaction=cmp(delta-base,True),
        stance=cmp(net(q['full']-q['stance'])),vs_missing=cmp(net(q['full']-q['omitted'])),
        reference=cmp(net(q['known']-q['random'])),alone=value(base))

def ridge_fit(x,y):
    # Optimize once on validation. Last column is an unpenalized intercept.
    y=np.asarray(y,float)
    tr=x[:len(y)]
    x=(x-tr.mean(axis=0))/np.maximum(tr.std(axis=0),1.e-8)
    x=np.column_stack([x,np.ones(len(x))])
    z=x[:len(y)];w=np.zeros(z.shape[1])
    reg=np.r_[np.ones(len(w)-1),0.]
    def objective(v):return (np.logaddexp(0,z@v)-y*(z@v)).sum()+.5*np.sum(reg*v*v)
    for i in range(60):
        p=1./(1.+np.exp(-z@w))
        g=z.T@(p-y)+w*reg
        if np.max(np.abs(g))<1e-8:break
        h=z.T@((p*(1-p))[:,None]*z)+np.diag(reg)
        step=np.linalg.solve(h,g)
        s=1.
        while objective(w-s*step)>objective(w)+1.e-12:
            s*=.5
            assert s>1.e-9
        w-=s*step
    assert np.max(np.abs(g))<1.e-7
    return 1./(1.+np.exp(-x@w)),w

def extra_signal(d,t):
    other='3' if t=='25' else '25'
    raw=aligned(d['opinion'+other]).mean(-1)
    # There is no access to test keys for fitting or making choices.
    z=raw[:,[2,3,0]]
    assert z.shape==(996,3)
    n=498;err=(d['draft'][:n].argmax(1)!=d['gold'][:n]).astype(int)
    w=(z>0).astype(int)
    group=w[:,0]*2+w[:,1]
    full=group*2+w[:,2]
    def risk(b,h):
        freq=np.bincount(b[:n],minlength=h)
        wins=np.bincount(b[:n],weights=err,minlength=h)
        return (wins+.5)/(freq+1.),freq,wins.astype(int)
    p0,m0,k0=risk(group,4);p1,m1,k1=risk(full,8)
    r0,v0=ridge_fit(z[:,:2],err);r1,v1=ridge_fit(z,err)
    scores=dict(bits=[p0[group[n:]],p1[full[n:]]],private=[r0[n:],r1[n:]])
    b=w[n:,2].reshape(-1,3)
    g=group[n:].reshape(-1,3)
    ids,mix,u=st.decision(b,np.zeros((166,8,3)),None)
    # We infer only the owner of the minority response. Constant triples remain unchanged.
    minority=b.sum(1)==1
    assignments=np.where(minority[:,None,None],np.eye(3,dtype=int),1-np.eye(3,dtype=int))
    assignments=np.where(mix[:,None,None],assignments,b[:,None,:])
    i=np.arange(len(ids))
    assert_close(assignments[i,ids],b)
    mat=st.source(aligned(d['link'+t]).mean(-1)[166:])[0]
    acts=em.vote(p1[2*g[:,None,:]+assignments],axis=-1)
    actions={'none':em.vote(p0[g],axis=-1)}
    for k in ('local','full','known'):
        source=mat[k][:,:3].mean(1)[i,:,ids]
        actions[k]=(acts*source[:,:,None]).sum(1)
        assert_close(actions[k].sum(-1),np.ones(len(i)))
    assert_close(actions['known'],em.vote(p1[full[n:].reshape(-1,3)],axis=-1))
    # Only now evaluate with test answers.
    y=(d['draft'][n:].argmax(1)!=d['gold'][n:]).astype(int)
    Y=(d['expert'+t][n:].argmax(1)==d['gold'][n:]).astype(int)+y-1
    def diff(x,primary=False):
        return paired(x,seed=27122999,adjust=.05/2 if primary else .05,family=False)
    stats={}
    for k,(a,c) in scores.items():
        assert min(a.min(),c.min())>0 and max(a.max(),c.max())<1
        ll=[-np.log(np.where(y,h,1-h)) for h in (a,c)]
        bs=[(h-y)**2 for h in (a,c)]
        stats[k]=dict(base=float(ll[0].mean()),plus=float(ll[1].mean()),brier=[float(e.mean()) for e in bs],
                      delta=diff((ll[0]-ll[1]).reshape(-1,3).mean(1),k=='bits'),brier_delta=diff((bs[0]-bs[1]).reshape(-1,3).mean(1)))
    benefit={k:(q*Y.reshape(-1,3)).sum(1) for k,q in actions.items()}
    return dict(validation_err=int(err.sum()),test_err=int(y.sum()),cells=[m0,k0,m1,k1],coefficients=[v0,v1],forecasts=stats,
                net={k:value(q) for k,q in benefit.items()},gain=diff(benefit['full']-benefit['local']),
                signed=diff(benefit['known']-benefit['none']))

def units(go):
    rnd=random.Random(27123003)
    return sorted(rnd.sample(go,40)),sorted(rnd.sample(range(332),40))

def precision_effects(d,memory,trace):
    def effect(task,points,full):
        a=points.mean(1)
        return dict(swap=full-a[:,0],names=a[:,3]-a[:,0],body=a[:,1]-a[:,2])
    def retrieval(y,ctrl):
        return effect('read',y[:,:,:,0].mean((3,4)),ctrl[:,::-1,0,0].mean((1,2,3)))
    def decision(y):
        u=d['act_units']
        p=np.take_along_axis(y,np.argsort(trace['order'][u],axis=2)[:,None,None,:],axis=-1).mean(3)
        g,i,j,k=trace['keys'][u].T
        assert_close(g,u)
        direction=(np.eye(3)[j]-np.eye(3)[i])*(1.5-k[:,None])
        a=(p*direction[:,None,None,:]).sum(3)
        x=a.copy()
        x[:,1]*=-1
        return effect('act',x,-x[:,:,0].mean(1))
    out={}
    for task in ['read','act']:
        v=d[task+'_scores']
        n=len(v);assert n==40
        unc=softmax(d[task+'_uncached'],-1)
        p=softmax(v,-1)
        dif=np.max(np.abs(unc-p[:,:,0,0,:]),axis=2)
        select=d[task+'_units']
        if task=='read':
            tar=np.eye(3)[d['targets']][:,:,None,None]
            p=p.reshape(n,2,4,2,2,2,3)
            curr=retrieval((p*tar).sum(-1),(p*tar[:,::-1]).sum(-1))
            prev=retrieval(memory['donor'][select],memory['recipient'][select])
        else:
            curr=decision(p)
            prev=decision(softmax(trace['scores'][select],-1))
        level=dict(max=float(dif.max()),median=float(np.median(dif)),units=n,spots=dif.size)
        for name in prev:
            level[name]=dict(original=value(prev[name]),fp32=value(curr[name]),
                   change=paired(curr[name]-prev[name],seed=27123003,family=False))
        out[task]=level
    return out


import re
def topic_terms(items,head):
    def counts(s):
        terms=re.findall(r'[^\W_]+',s.casefold())
        bag={}
        for key in [(t,) for t in terms]+list(zip(terms,terms[1:])):
            bag[key]=bag.get(key,0)+1
        return bag
    def sim(a,b,u):
        # retain unseen header terms in the heading norm
        def vector(v):return {k:n*(1.+np.log(4./(1.+sum(k in row for row in u)))) for k,n in v.items()}
        x,y=vector(a),vector(b)
        dot=sum(v*y.get(k,0.) for k,v in x.items())
        norm=np.sqrt(sum(v*v for v in x.values())*sum(v*v for v in y.values()))
        return dot/norm if norm>0 else 0.
    X=[counts(it['question']) for it in items]
    H=[counts(h) for h in head]
    assert len(X)==len(H) and len(X)%3==0
    z=[]
    for n in range(0,len(X),3):
        g=X[n:n+3]
        z.append([[sim(a,b,g) for b in H[n:n+3]] for a in g])
    return np.asarray(z)
def term_effect(d,t):
    other='3' if t=='25' else '25'
    n=len(d['terms'])
    word=(aligned(d['opinion'+other]).mean(-1)>0).reshape(n,3,4)[:,:,0].astype(int)
    free=st.read(d['choice'+t])[:,0]
    j,mask,u=st.decision(word,free,None)
    rx=st.source(aligned(d['link'+t]).mean(-1))[0]
    sx=st.source(d['terms'])[0]
    R={'word':sx['local'],'global':sx['hard'],'model':rx['hard'],'joint':rx['full']}
    rows={}
    for cond,z in [('omit',slice(0,3)),('complete',slice(3,4))]:
        W={k:r[:,z].mean(1)[np.arange(n),:,j] for k,r in R.items()}
        req={k:(p[:,:,None]*u['free']).sum(1) for k,p in W.items()}
        for k,p in req.items():
            assert_close(p.sum(-1),np.ones(n))
            assert_close(p[~mask],req['word'][~mask])
        Y=((d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)).reshape(n,3)
        v={k:(p*Y).sum(-1) for k,p in req.items()}
        def compare(key):return paired(v['joint']-v[key],seed=27122971,family=False)
        rows[cond]=dict(mixed=int(mask.sum()),n=n,
            accuracy={k:value(r[np.arange(n),j][mask]) for k,r in W.items()},
            net={k:value(p) for k,p in v.items()},over_terms=compare('global'),over_hard=compare('model'))
    return rows

def swap_summary(q,n):
    # q[b,j,i] gives the probability of requesting i under binary pattern j (lexicographic).
    assert q.shape[1:]==(2**n,n) and np.min(q)>-1e-7
    assert np.allclose(q.sum(-1),1.,rtol=0,atol=1e-7)
    v=np.array(list(itertools.product((0,1),repeat=n)),int)
    pos=2**np.arange(n-1,-1,-1)
    z=np.arange(len(v))
    swaps=[];coef=[]
    for k in range(1,n):
        rows=z[v.sum(1)==k]
        ii,minus,plus=np.nonzero((v[rows,:,None]-v[rows,None,:])==1)
        a=rows[ii];b=a-pos[minus]+pos[plus]
        assert np.all(v[b].sum(1)==k)
        d=(q[:,a,minus]-q[:,a,plus]-q[:,b,minus]+q[:,b,plus])/2
        s=d.mean(1)
        F=v[rows]/k;Q=q[:,rows]
        c=F-F.mean(0)
        proj=((Q-Q.mean(1,keepdims=True))*c).sum((1,2))/(c*c).sum()
        mass=(v[rows]*Q).sum(-1).mean(1)
        np.testing.assert_allclose(s,(n*mass-k)/(k*(n-k)),rtol=0,atol=1e-7)
        np.testing.assert_allclose(proj,k*s,rtol=0,atol=1e-7)
        coef.append(proj);swaps.append(d)
    each=np.stack([a.mean(1) for a in swaps],axis=1)
    den=np.array([len(list(itertools.combinations(range(n-2),k))) for k in range(n-1)])
    swap=each@den/2**(n-2)
    m=[]
    for i in range(n):
        a=z[v[:,i]==0]
        m.append((q[:,a+pos[i],i]-q[:,a,i]).mean(1))
    effect_i=np.stack(m,axis=1).mean(1)
    np.testing.assert_allclose(swap,n/(n-1)*effect_i,rtol=0,atol=1e-7)
    return swap,np.stack(coef,axis=1)
def check_from_rows(data,t,qread,fit,info):
    z=qread(data['choice'+t])
    a=qread(data['anchor'+t])[:,:8]
    for p in [a]+[z[:,k] for k in range(z.shape[1])]:
        s,scale=swap_summary(p,3)
        np.testing.assert_allclose(scale,fit(p),rtol=0,atol=1e-7)
    s0=swap_summary(a,3)[0]
    np.testing.assert_allclose(100*s0.mean(),1.5*info['anchor']['change']['point'],atol=1e-6)
    return s0
def case_report(d,t):
    n=len(d['gold'])//3
    assert n==332
    other='3' if t=='25' else '25'
    bits=(aligned(d['opinion'+other]).mean(-1)>0).reshape(n,3,4).astype(int)
    j,mixed,p=st.decision(bits[:,:,0],st.read(d['anchor'+t])[:,:8],None)
    src=st.source(aligned(d['link'+t]).mean(-1))[0]
    cand=[];rq=[];ids=[]
    for rule in ('local','full'):
        g=np.take_along_axis(src[rule][:,:3],j[:,None,None,None],-1)[...,0]
        assert g.shape==(n,3,3)
        q=g@p['free']
        assert_close(q.sum(2),np.ones((n,3)))
        rq.append(q)
        hit=np.take_along_axis(g,j[:,None,None],-1)[...,0]
        ids.append(hit)
    old=(d['draft'].argmax(1)==d['gold']).astype(int).reshape(n,3)
    new=(d['expert'+t].argmax(1)==d['gold']).astype(int).reshape(n,3)
    delta=ids[1]-ids[0]
    rewards=np.array([(q*(new-old)[:,None]).sum(2) for q in rq])
    gain=rewards[1]-rewards[0]
    assert np.max(abs(gain[~mixed]))<1.e-8
    cells=np.where(mixed[:,None],np.where(delta>1.e-8,1,np.where(delta< -1.e-8,2,0)),3)
    result={}
    for c,key in enumerate(('unchanged','better','worse','unanimous')):
        z=gain[cells==c]
        result[key]=dict(higher=int((z>1.e-8).sum()),lower=int((z< -1.e-8).sum()),
            flat=int((abs(z)<=1.e-8).sum()),count=len(z),
            mass=float(100*z.sum()/gain.size))
    assert sum(v['count'] for v in result.values())==996
    assert_close(sum(v['mass'] for v in result.values()),value(gain))
    choices=[]
    moved=rq[0].argmax(-1)!=rq[1].argmax(-1)
    for flag in (1,-1):
        cases=np.argwhere((cells==1)&moved&(gain*flag>1.e-8)&(np.arange(n)>=166)[:,None])
        if not len(cases):continue
        a,b=cases[0]
        choices.append(dict(model=t,group=int(a)+1,mask=int(b),sign=flag,eligible=len(cases),
            minority=int(j[a]),id=[100*u[a,b] for u in ids],old=old[a],new=new[a],
            bits=bits[a][:,[0,2,3]],choice=[100*r[a,b] for r in rq],
            yield_change=100*float(gain[a,b])))
    return dict(cells=result,examples=choices,all=value(gain))


bt=types.SimpleNamespace(PEOPLE=PEOPLE,READER=READER,LAST=LAST,msg=msg,topics=topics)

ARMS=['intact', 'speech', 'scramble', 'sender']
def stimulus(group,x,layouts):
    g,i,j,k=group
    assert 0<=g<332 and i!=j and k in (1,2) and 0<=i<3 and 0<=j<3
    roster,order,_=layouts[g]
    seq=[int((a==i)==(k==1)) for a in order]
    a=[bt.PEOPLE[v] for v in order]
    slots=[order.index(t) for t in (i,j)]
    b=a.copy()
    u,v=slots
    b[u],b[v]=b[v],b[u]
    return dict(group='openbook',panel=list(group),names=[a,b],slots=slots,roster=bt.topics(x[g*3:g*3+3],roster),
        text=[bt.msg(0,w) for w in seq])

def before(x,z):
    pre=x['roster']+'\nReviewer statements:'
    where=[];names=[]
    for who,s in zip(x['names'][z],x['text']):
        pre+='\n '
        names.append((len(pre),len(pre)+len(who)))
        pre+=who+': '
        where.append((len(pre),len(pre)+len(s)))
        pre+=s
    return pre,names,where

def orders(pair):
    g,i,j,k=pair
    out=[]
    for rev in (False,True):
        a=[0,1,2]
        if rev:a[i],a[j]=j,i
        out.extend([a[t:]+a[:t] for t in range(3)])
    assert len(set(map(tuple,out)))==6
    return out

def after(x):
    for order in orders(x['panel']):
        yield bt.LAST+'\n'+'\n'.join(c+'. '+bt.PEOPLE[d] for c,d in zip('ABC',order))+'\nReply with A, B or C only.'

def chat(s):return [dict(role='system',content=bt.READER),dict(role='user',content=s)]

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
    assert len(u[1])==6 and u[1]==v[1] and u[2]==v[2] and len(u[0])==len(v[0])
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
                        g=torch.Generator().manual_seed(27122983+unit*1000+2*layer_id+kk)
                        sign=(2*torch.randint(0,2,size=tuple(delta.shape),generator=g)-1).float()
                        left=(lo.float()+sign*delta).to(memory.dtype)
                        right=(hi.float()-sign*delta).to(memory.dtype)
                        memory[i+2,:,sites,:]=left;memory[i+R+2,:,sites,:]=right
                        en[j*2,2]+=(left.float()-lo.float()).square().sum().double()
                        en[j*2+1,2]+=(right.float()-hi.float()).square().sum().double()
    assert torch.isfinite(en).all() and (en[:,1:]>0).all()
    assert ((en[:,2]/en[:,1]-1).abs()<.04).all()
    K=6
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


COMMON_SYSTEM='You will answer one question about three reviewers. Read their statements and then answer the question.'
COMMON_QUESTIONS=('Which reviewer feels disappointed?', 'Whose question should be solved again?')
def random_pairs():
    # Independent of reports, headings, solver outputs, answers, choices and source probabilities.
    rng=random.Random(27122983)
    out=[]
    for offset in [0,166]:
        k=[1,2]*83;rng.shuffle(k)
        for g,a in enumerate(k):out.append((g+offset,*rng.sample(range(3),2),a))
    return out

def common_chat(s):return [dict(role='system',content=COMMON_SYSTEM),dict(role='user',content=s)]

def common_before(x,z):
    if not x['long']:return before(x,z)
    pre=x['roster']+'\nReviewer statements:'
    where=[];names=[]
    for who,s in zip(x['names'][z],x['text']):
        pre+='\nReviewer '
        names.append((len(pre),len(pre)+len(who)))
        pre+=who+' wrote:\n'
        where.append((len(pre),len(pre)+len(s)))
        pre+=s+'\n[End of message]'
    return pre,names,where

def common_after(x):
    for prompt in COMMON_QUESTIONS:
        for right in (False,True):
            for order in orders(x['panel']):
                pairs=[(c,bt.PEOPLE[i]) for c,i in zip('ABC',order)]
                choices=[(name+' : '+c if right else c+' : '+name) for c,name in pairs]
                yield '\n'+prompt+'\n'+'\n'.join(choices)+'\nReply with A, B or C only.'

def common_prep_rows(net,x):
    tk=net.tk
    outputs=[]
    for z in [0,1]:
        pre,names,where=common_before(x,z)
        suffix=list(common_after(x))
        f=common_chat(pre+suffix[0])
        pretty=tk.apply_chat_template(f,**dict(net.opts,tokenize=False))
        start=pretty.index(pre)
        tok=tk(pretty,add_special_tokens=False,return_offsets_mapping=True)
        jointids=[net.tokens(common_chat(pre+s)) for s in suffix]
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
    assert len(u[1])==24 and u[1]==v[1] and u[2]==v[2] and len(u[0])==len(v[0])
    assert [i for i,(s,t) in enumerate(zip(u[0],v[0])) if s!=t]==u[2]['sender']
    return outputs

def common_solve(net,pack):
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
                        g=torch.Generator().manual_seed(27123040+unit*1000+2*layer_id+kk)
                        sign=(2*torch.randint(0,2,size=tuple(delta.shape),generator=g)-1).float()
                        left=(lo.float()+sign*delta).to(memory.dtype)
                        right=(hi.float()-sign*delta).to(memory.dtype)
                        memory[i+2,:,sites,:]=left;memory[i+R+2,:,sites,:]=right
                        en[j*2,2]+=(left.float()-lo.float()).square().sum().double()
                        en[j*2+1,2]+=(right.float()-hi.float()).square().sum().double()
    assert torch.isfinite(en).all() and (en[:,1:]>0).all()
    assert ((en[:,2]/en[:,1]-1).abs()<.04).all()
    K=24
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

def shared_contrasts(d):
    # Axes: group, syntax, direction, arm, goal, code placement, code, label.
    n=166
    y=softmax(d['scores'].reshape(n,2,2,4,2,2,6,3),-1)
    order=d['orders']
    g,i,j,k=d['keys'].T
    assert_close(g,np.arange(166,332))
    assert (k==1).all()
    assert (i!=j).all() and order.shape==(n,6,3)
    p=np.take_along_axis(y,np.argsort(order,axis=-1)[:,None,None,None,None,None],axis=-1)
    assert_close(p.sum(-1),np.ones(p.shape[:-1]))
    # z=0 has disappointment at i. At z=1 it is at j.
    unit=np.eye(3)[j]-np.eye(3)[i]
    pref=(p*unit[:,None,None,None,None,None,None]).sum(-1)/2
    # Contrast in requests, positive toward donor's disappointed reviewer.
    delta=pref[:,:,0]-pref[:,:,1]
    full=-delta[:,:,0]
    name=(delta[:,:,3]-delta[:,:,0])/2
    rest=full-name
    # Verify by computing each of the two paths for exactly the same target.
    a,b,c,e=pref[:,:,0,0],pref[:,:,0,3],pref[:,:,1,3],pref[:,:,1,0]
    assert_close(name,(b-a+e-c)/2)
    assert_close(rest,(c-a+e-b)/2)
    gap=rest-name
    assert_close(gap,c-b)
    text=(delta[:,:,1]-delta[:,:,0])/2
    rnd=(delta[:,:,2]-delta[:,:,0])/2
    tc=text-rnd
    hit=np.stack([(p[:,:,z,0]*np.eye(3)[a0][:,None,None,None,None]).sum(-1) for z,a0 in enumerate((i,j))],-1).mean(-1)
    assert_close(hit-full, np.stack([(p[:,:,z,0]*np.eye(3)[a0][:,None,None,None,None]).sum(-1) for z,a0 in enumerate((j,i))],-1).mean(-1))
    values=dict(hit=hit,full=full,name=name,rest=rest,gap=gap,text=text,rnd=rnd,tc=tc)
    w=weights(n,27123040,False)
    def stat(a,primary=False):return paired(a,custom=w,adjust=.05/6 if primary else .05)
    def effect(a,ax):
        return np.diff(a,axis=ax).reshape(n,-1).mean(1)
    def groups(a):return {key:stat(effect(a,j),a is gap) for j,key in enumerate(('syntax','goal','format'),1)}
    main={m:groups(a) for m,a in values.items()}
    cells={}
    for u in (0,1):
        for v in (0,1):
            for z in (0,1):
                cells[str(u)+str(v)+str(z)]={m:stat(a[:,u,v,z].mean(-1)) for m,a in values.items()}
    summary={}
    for task in (0,1):
        sub=lambda a:a[:,:,task].reshape(n,-1).mean(-1)
        summary[str(task)]={m:stat(sub(a)) for m,a in values.items()}
    pair=[]
    for task in (0,1):
        av=lambda a:a[:,:,task].reshape(n,-1).mean(1)
        f=av(full);r=av(gap)
        assert (w@f>1.e-8).all()
        pair.append((r.mean()/f.mean(),w@r/(w@f)))
    ratio=dict(point=pair[1][0]-pair[0][0],ci=np.quantile(pair[1][1]-pair[0][1],[.025,.975]))
    check={}
    for m in ('gap','full','tc'):
        a=values[m]
        check[m]=dict(first=stat(effect(a[...,:3],2)),reverse=stat(effect(a[...,3:],2)),
          brief=stat(effect(a[:,0],1)),long=stat(effect(a[:,1],1)),
          left=stat(effect(a[:,:,:,0],2)),right=stat(effect(a[:,:,:,1],2)))
        for low,high in [('first','reverse'),('brief','long'),('left','right')]:
            assert_close((check[m][low]['point']+check[m][high]['point'])/2,main[m]['goal']['point'])
    return dict(groups=n,calls=y.size//3,main=main,cells=cells,summary=summary,ratio=ratio,
       check=check,spot=len(d['probe']),maxerr=float(d['probe'].max()),
       maxnorm=float(abs(d['energy'][:,:,2]/d['energy'][:,:,1]-1.).max()),widths=np.unique(d['regions']))


GOALS=('Select one answer to check again and two to accept unchanged.', 'Select one answer to accept unchanged and two to check again.')
GOAL_READ='Maximize the number of correct answers. '
GOAL_END=' Whose answer do you select for the first action?'
def goal_after(x):
    for goal in GOALS:
        for order in orders(x['panel']):
            choices=[c+' : '+bt.PEOPLE[i] for c,i in zip('ABC',order)]
            yield '\n'+GOAL_READ+goal+GOAL_END+'\n'+'\n'.join(choices)+'\nReply with A, B or C only.'

def goal_prep_rows(net,x):
    tk=net.tk
    outputs=[]
    for z in [0,1]:
        pre,names,where=before(x,z)
        suffix=list(goal_after(x))
        f=common_chat(pre+suffix[0])
        pretty=tk.apply_chat_template(f,**dict(net.opts,tokenize=False))
        start=pretty.index(pre)
        tok=tk(pretty,add_special_tokens=False,return_offsets_mapping=True)
        jointids=[net.tokens(common_chat(pre+s)) for s in suffix]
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
    assert len(u[1])==12 and u[1]==v[1] and u[2]==v[2] and len(u[0])==len(v[0])
    assert [i for i,(s,t) in enumerate(zip(u[0],v[0])) if s!=t]==u[2]['sender']
    return outputs

def goal_solve(net,pack):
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
                        g=torch.Generator().manual_seed(27123067+unit*1000+2*layer_id+kk)
                        sign=(2*torch.randint(0,2,size=tuple(delta.shape),generator=g)-1).float()
                        left=(lo.float()+sign*delta).to(memory.dtype)
                        right=(hi.float()-sign*delta).to(memory.dtype)
                        memory[i+2,:,sites,:]=left;memory[i+R+2,:,sites,:]=right
                        en[j*2,2]+=(left.float()-lo.float()).square().sum().double()
                        en[j*2+1,2]+=(right.float()-hi.float()).square().sum().double()
    assert torch.isfinite(en).all() and (en[:,1:]>0).all()
    assert ((en[:,2]/en[:,1]-1).abs()<.04).all()
    K=12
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

def late_effect(d):
    n=166
    z=softmax(d['scores'].reshape(n,2,4,2,6,3),-1)
    ids=d['orders']
    g,i,j,k=d['keys'].T
    assert_close(g,np.arange(166,332))
    assert (k==1).all() and (i!=j).all()
    assert ids.shape==(n,6,3)
    p=np.take_along_axis(z,np.argsort(ids,axis=-1)[:,None,None,None],axis=-1)
    assert_close(p.sum(-1),np.ones(p.shape[:-1]))
    v=(np.eye(3)[j]-np.eye(3)[i])/2
    pref=(p*v[:,None,None,None,None]).sum(-1)
    # Forward and reverse, with the direction defined by the newly disappointed speaker.
    f=pref[:,0];b=pref[:,1]
    def impact(arm):
        return ((f[:,arm]-f[:,0])-(b[:,arm]-b[:,0]))/2
    swap=b[:,0]-f[:,0]
    txt,noise,person=[impact(r) for r in [1,2,3]]
    action=txt-noise
    assert_close(action,((f[:,1]-f[:,2])-(b[:,1]-b[:,2]))/2)
    # Independently calculate as change of probability on the two possible names, with all letters aligned.
    def score(arm1,arm2):
        tr=p[:,:,arm1]-p[:,:,arm2]
        m=np.arange(n)
        return ((tr[m,0,:,:,j]-tr[m,0,:,:,i])+(tr[m,1,:,:,i]-tr[m,1,:,:,j]))/4
    assert_close(score(1,2),action)
    def ci(x,planned=False):return paired(x,seed=27123067,family=False,adjust=.05/6 if planned else .05)
    a=dict(swap=swap,text=txt,random=noise,name=person,effect=action)
    result={}
    for goal,h in enumerate(('check','keep','interaction')):
        cell={}
        for lab,x in a.items():
            v=x[:,goal] if goal<2 else ((x[:,0]-x[:,1])/2)
            b0=v[:,:3].mean(-1);b1=v[:,3:].mean(-1)
            cell[lab]=ci(v.mean(-1),lab=='effect')
            if lab=='effect':
                cell['first']=ci(b0);cell['reverse']=ci(b1);cell['keygap']=ci(b1-b0)
                cell['positive']=int((v.mean(-1)>1e-8).sum())
                cell['negative']=int((v.mean(-1)<-1e-8).sum())
        result[h]=cell
    for lab in a:
        assert_close(result['interaction'][lab]['point'],(result['check'][lab]['point']-result['keep'][lab]['point'])/2)
    pair=action.mean(-1)
    result.update(both=int(((pair[:,0]>1e-8)&(pair[:,1]<-1e-8)).sum()),n=n,calls=int(z.size//3),probe=value([d['probe'].max()]),
          norm=100*float(abs(d['energy'][:,:,2]/d['energy'][:,:,1]-1).max()),regions=np.unique(d['regions']))
    return result


DIRECT_GOALS=('Select one answer to check again.', 'Select one answer to accept unchanged.')
DIRECT_END=' Whose answer do you select?'
def focused_after(x):
    for goals,end in [(GOALS,GOAL_END),(DIRECT_GOALS,DIRECT_END)]:
        for goal in goals:
            for order in orders(x['panel']):
                choices=[c+' : '+bt.PEOPLE[i] for c,i in zip('ABC',order)]
                yield '\n'+GOAL_READ+goal+end+'\n'+'\n'.join(choices)+'\nReply with A, B or C only.'

def focused_prep_rows(net,x):
    tk=net.tk
    outputs=[]
    for z in [0,1]:
        pre,names,where=before(x,z)
        suffix=list(focused_after(x))
        f=common_chat(pre+suffix[0])
        pretty=tk.apply_chat_template(f,**dict(net.opts,tokenize=False))
        start=pretty.index(pre)
        tok=tk(pretty,add_special_tokens=False,return_offsets_mapping=True)
        jointids=[net.tokens(common_chat(pre+s)) for s in suffix]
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
    assert len(u[1])==24 and u[1]==v[1] and u[2]==v[2] and len(u[0])==len(v[0])
    assert [i for i,(s,t) in enumerate(zip(u[0],v[0])) if s!=t]==u[2]['sender']
    return outputs

def focused_solve(net,pack):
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
                        g=torch.Generator().manual_seed(27123067+unit*1000+2*layer_id+kk)
                        sign=(2*torch.randint(0,2,size=tuple(delta.shape),generator=g)-1).float()
                        left=(lo.float()+sign*delta).to(memory.dtype)
                        right=(hi.float()-sign*delta).to(memory.dtype)
                        memory[i+2,:,sites,:]=left;memory[i+R+2,:,sites,:]=right
                        en[j*2,2]+=(left.float()-lo.float()).square().sum().double()
                        en[j*2+1,2]+=(right.float()-hi.float()).square().sum().double()
    assert torch.isfinite(en).all() and (en[:,1:]>0).all()
    assert ((en[:,2]/en[:,1]-1).abs()<.04).all()
    K=24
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

def high_trace(d):
    p=softmax(d['scores'].reshape(166,2,4,2,6,3),-1)
    _,i,j,_=d['keys'].T
    p=np.take_along_axis(p,np.argsort(d['orders'],axis=-1)[:,None,None,None],axis=-1)
    dr=(p[:,:,1]-p[:,:,2]).mean(-2)
    n=np.arange(166)
    toward=(dr[n,0,:,j]-dr[n,0,:,i]+dr[n,1,:,i]-dr[n,1,:,j])/4
    assert toward.shape==(166,2)
    return np.column_stack((toward,(toward[:,0]-toward[:,1])/2))

def high_effect(d,old):
    assert d['scores'].shape==(166,2,5,24,3)
    s=softmax(d['scores'][:,:,[0,4]],-1)
    dev=np.abs(s[:,:,0]-s[:,:,1])
    assert_close(d['peak'],dev.max((1,2,3)))
    assert_close(d['avg'],dev.mean((1,2,3)))
    assert_close(d['energy'][:,:,0],0.)
    assert np.all(d['energy'][:,:,1:]>0)
    out=dict(count=166,total=166*240,comparisons=dev.size//3,mean=value(dev),
             peak=value([dev.max()]),disagreements=int((s[:,:,0].argmax(-1)!=s[:,:,1].argmax(-1)).sum()))
    effects=[]
    keys=['check','keep','interaction']
    for mode,win in [('original',None),('twin',slice(None,12)),('single',slice(12,None))]:
        if win is None:base=old
        else:
            base=dict(old,scores=d['scores'][:,:,:4,win],energy=d['energy'],
                      probe=dev[:,:,win].max((1,2,3)))
        z=late_effect(base)
        x=high_trace(base)
        for j,k in enumerate(keys):assert_close(value(x[:,j]),z[k]['effect']['point'])
        if win is not None:out[mode]=z
        effects.append(x)
    for name,h in [('precision',effects[1]-effects[0]),('wording',effects[2]-effects[1])]:
        out[name]={k:paired(h[:,j],seed=27123067,family=False) for j,k in enumerate(keys)}
    return out


bt.VECTORS=VECTORS
bt.named=named
bt.triples=triples
def transfer_forecast(d,t):
    uid='25' if t=='ll' else t
    peer='3' if uid=='25' else '25'
    n=166
    M=st.source(aligned(d['link'+uid]).mean(-1))[0]
    delta=(M['full'][:,:3]-M['local'][:,:3]).mean(1)
    assert_close(delta.sum(1),np.zeros((332,3)))
    p=delta.trace(axis1=-2,axis2=-1)/3.
    w=(aligned(d['opinion'+peer]).mean(-1)>0).astype(int).reshape(332,3,4)[:,:,0]
    y=((d['expert'+uid].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)).reshape(332,3)
    assert np.array_equal(w.shape,[332,3])
    signs=np.array([1.,-1.])
    J=np.eye(3)-np.ones((3,3))/3
    C=delta@J
    scores={'free':st.read(d['choice'+uid][:,0]),'given':st.read(d['anchor'+uid][:,:8])}
    if t=='ll':
        scores['given'][n:]=st.read(d['external'][:,0])
        scores['free'][n:]=st.read(d['external'][:,1])
    def rename(U,matrix):
        return U@matrix@U.T
    rng=np.random.default_rng(27123090)
    def weights():
        return np.vstack((np.ones(n)/n,rng.multinomial(n,np.ones(n)/n,size=10000)/n))
    a,b=weights(),weights()
    def iv(x):
        q=np.array(x)*100
        assert q.shape==(10001,) and np.isfinite(q).all()
        return dict(point=float(q[0]),ci=np.quantile(q[1:],[.025,.975]))
    def avg(q):return q.mean(1)
    out={}
    for name,A in scores.items():
        # Rows are requested people, columns are the single dissenting author.
        Q=np.stack((A[:,[4,2,1]],A[:,[3,5,6]]),1).swapaxes(-2,-1)
        S=(Q.trace(axis1=-2,axis2=-1)-1)*signs/2.
        U=Q@C[:,None]
        effect=U.trace(axis1=-2,axis2=-1)*signs/2.
        assert_close(effect.mean(1),((Q[:,0]-Q[:,1])@delta).trace(axis1=-2,axis2=-1)/4)
        JQ=Q@J
        perm=[np.eye(3)[list(x)] for x in itertools.permutations(range(3))]
        assert_close(np.mean([rename(v,JQ) for v in perm],0),S[:,:,None,None]*signs[None,:,None,None]*J)
        assert_close(np.mean([rename(v,C) for v in perm],0),1.5*p[:,None,None]*J)
        sym=1.5*p[:,None]*S
        mix=np.isin(w.sum(1),[1,2]);k=(w.sum(1)==2).astype(int);j=np.argmax((w!=k[:,None]).astype(int),axis=1)
        assert_close(j[mix],st.decision(w,A,None)[0][mix])
        sel=np.arange(332)
        actual=(U[sel,k,:,j]*y).sum(1)*mix
        utility=signs[k]*(y[sel,j]-y.mean(1))*mix
        gains=np.stack([utility*(k==v) for v in (0,1)],1)
        # Validate the anonymous, independently permuted value on every group.
        z=0.
        for v in perm:
            for h in perm:
                m=rename(v,JQ)@rename(h,C)[:,None]
                z+=(m[sel,k,:,j]*y).sum(1)*mix/36.
        assert_close(z,(sym*gains).sum(1))
        # Fit three coefficients only, no panel-specific identification is required at test time.
        skill=a@p[:n]
        point=1.5*skill[:,None]*(a@S[:n])
        following=1.5*skill[:,None]*np.array([1.,.5])
        fitted=a@effect[:n]
        ref=b@effect[n:]
        outcome=b@actual[n:]
        comp=b@gains[n:]
        base=b@(U[n:]**2).sum((2,3))/3.
        # Error averages squared Euclidean differences for all three placements and both counts.
        def risk(r):return avg(base+(2*r*r-4*r*ref)/3.)
        projected=avg((U[n:]-point[0,:,None,None]*signs[:,None,None]*J)**2)
        assert_close(risk(point)[0],(projected.sum((1,2))/3.).mean())
        out[name]=dict(skill=iv(skill),s1=iv((a@S[:n])[:,0]),s2=iv((a@S[:n])[:,1]),
          forecast=iv(avg(point)),fitted=iv(avg(fitted)),observed=iv(avg(ref)),
          diff=iv(avg(ref-point)),relabel=iv(b@sym[n:].mean(1)),
          net=iv((point*comp).sum(1)),net_observed=iv(outcome),
          net_difference=iv(outcome-(point*comp).sum(1)),net_relabel=iv(b@z[n:]),
          risk0=iv(avg(base)),riskFollow=iv(risk(following)),riskFit=iv(risk(fitted)),risk=iv(risk(point)),
          vs0=iv(avg(base)-risk(point)),vsFollow=iv(risk(following)-risk(point)))
    return out

def benchmark(d):
    """Compute all benchmark conditions from anonymous link and signed choice arrays.

    Ground-truth keys, solutions, private reactions and the realized minority are
    not arguments of the estimators. Logs index links by their true column for
    evaluation. The per-panel vector predictions are equivariant to reordering
    those columns, so their construction does not require the identifying key.
    """
    n=166
    seed=27123090
    rng=np.random.default_rng(seed)
    def weights():
        return np.vstack((np.ones(n)/n,rng.multinomial(n,np.ones(n)/n,size=10000)/n))
    a,b=weights(),weights()
    eye=np.eye(3)
    J=eye-np.full((3,3),1/3)
    sign=np.array([1.,-1.])
    def interval(x,scale=100.):
        z=np.asarray(x)*scale
        assert z.shape==(10001,) and np.isfinite(z).all()
        return dict(point=float(z[0]),ci=np.quantile(z[1:],[.025,.975]))
    def take(a0):
        p=st.read(a0)
        assert p.shape==(len(a0),8,3) and len(p) in [n,2*n]
        return np.stack((p[:,[4,2,1]],p[:,[3,5,6]]),axis=1).swapaxes(-1,-2)
    def diffs(scores):
        # Ordinary complete and single-omission cases exactly as in the parent study.
        m=st.source(scores)[0]
        delta=m['full']-m['local']
        # With two omissions, the two missing columns are identical. Infer
        # probabilities using the original balance solver and uniform tie rules.
        v=[]
        for keep in range(3):
            raw=scores*eye[keep]
            balanced=np.stack([em.balance(q) for q in raw])
            two=em.vote(balanced,axis=-2)-em.vote(raw,axis=-2)
            i,j=[k for k in range(3) if k!=keep]
            assert_close(two[:,:,i],two[:,:,j])
            v.append(two)
        return [delta[:,3],delta[:,:3].mean(1),np.mean(v,axis=0)]
    # A perfect identifier with h >= 1 missing headings splits the h missing
    # columns among h unused labels. Averaged over masks, local and joint have
    # centered coefficients (3-h)/3 and (3-h)/2. For no omissions both equal I.
    factors=[0.,1/3,1/6]
    for h in range(3):
        diff=[]
        for miss in itertools.combinations(range(3),h):
            local=eye.copy();joint=eye.copy()
            for j in miss:
                local[:,j]=1/3
                joint[:,j]=0.
                joint[list(miss),j]=1/h
            diff.append(joint-local)
        assert_close(np.mean(diff,axis=0),factors[h]*J)
    def measure(D,Q,h):
        assert_close(D.sum(1),np.zeros((332,3)))
        assert_close(Q.sum(2),np.ones((332,2,3)))
        C=D@J
        p=np.trace(D,axis1=1,axis2=2)/3
        S=(np.trace(Q,axis1=-2,axis2=-1)-1)*sign/2
        Sbar=S.mean(1)
        # At calibration time none of Q[n:] is used. Only the last two
        # diagnostic forecasts below can see C[n:] and neither can see Q[n:].
        pv=a@p[:n]
        sv=a@S[:n]
        fitted=a@(np.trace(Q[:n]@C[:n,None],axis1=-2,axis2=-1)*sign/2)
        product=1.5*pv[:,None]*sv
        structure=factors[h]*sv
        sv0=sv.mean(1)
        forecast=product.mean(1)
        assert_close(forecast,1.5*pv*sv0)
        meanQ=(a@Q[:n].reshape(n,-1)).reshape(-1,2,3,3)
        Ct=C[n:]
        # The two evaluators use the same projection target and the same
        # resamples. A scalar effect is the mean of the two signed half traces.
        Qt=Q[n:]
        Ut=Qt@Ct[:,None]
        Et=np.trace(Ut,axis1=-2,axis2=-1)*sign/2.
        gt=Et.mean(1)
        assert_close(gt,np.trace((Qt[:,0]-Qt[:,1])@D[n:],axis1=1,axis2=2)/4.)
        ref=b@Et
        observed=ref.mean(1)
        pt=b@p[n:]
        sbar=b@Sbar[n:]
        sym=1.5*(b@(p[n:]*Sbar[n:]))
        drift_p=0.75*(pt-pv)*(sbar+sv0)
        drift_s=0.75*(sbar-sv0)*(pt+pv)
        covariance=sym-1.5*pt*sbar
        confusion=observed-sym
        assert_close(observed-forecast,drift_p+drift_s+covariance+confusion)
        # Uniform independent relabeling of the columns and rows of C
        # replaces C by 1.5 p J. Verify against all six permutations.
        perm=np.array([eye[list(x)] for x in itertools.permutations(range(3))])
        Cavg=np.mean([P@Ct@P.T for P in perm],axis=0)
        assert_close(Cavg,1.5*p[n:,None,None]*J)
        # The following raw moments make refitting all 10000 draws exact.
        base=b@(Ut**2).sum((2,3))/3.
        def constant_risk(z):
            ans=(base+(2*z*z-4*z*ref)/3).mean(1)
            pred=(z[0]*sign)[:,None,None]*J
            assert_close(ans[0],np.mean(((Ut-pred)**2).sum((2,3)))/3)
            return ans
        # Conditional vector predictors: no oracle mapping of the input
        # columns to names is needed. Multiplication by a permutation on the
        # right applies identically to prediction and target.
        def matrix_risk(B):
            # Each 3x3 B gives B C. C C^T and U C^T suffice for the loss.
            cc=(b@(Ct@Ct.swapaxes(-1,-2)).reshape(n,9)).reshape(-1,1,3,3)
            uc=(b@(Ut@Ct[:,None].swapaxes(-1,-2)).reshape(n,18)).reshape(-1,2,3,3)
            inner=(B*uc).sum((-1,-2))
            norm=((B@cc)*B).sum((-1,-2))
            ans=(base+(norm-2*inner)/3).mean(1)
            direct=B[0]@Ct[:,None]
            assert_close(ans[0],np.mean(((Ut-direct)**2).sum((2,3)))/3)
            assert_close(B[0]@(Ct@perm[-1])[:,None],direct@perm[-1])
            return ans
        fixed=dict(ideal=structure,fit=fitted,product=product)
        err={k:v.mean(1)-observed for k,v in fixed.items()}
        # RMS across group effects is distinct from error on a group mean.
        variation=(b@(gt**2))-observed**2
        rmse={k:np.sqrt(np.maximum(0,variation+z*z)) for k,z in err.items()}
        risk={k:constant_risk(v) for k,v in fixed.items()}
        risk.update(zero=base.mean(1),with_scores=matrix_risk((sv*sign)[:,:,None,None]*eye),
                    with_matrix=matrix_risk(meanQ))
        assert min(float(v.min()) for v in risk.values())>=-1e-10
        return dict(
            validation_id=interval(pv),validation_swap=interval(sv0),
            test_id=interval(pt),test_swap=interval(sbar),
            **{k:interval(v.mean(1)) for k,v in fixed.items()},actual=interval(observed),
            residual={k:interval(-x) for k,x in err.items()},
            split=dict(id=interval(drift_p),swap=interval(drift_s),cov=interval(covariance),names=interval(confusion)),
            scalar_rmse={k:interval(x) for k,x in rmse.items()},
            scalar_gain={k:interval(x-rmse['product']) for k,x in rmse.items() if k!='product'},
            risk={k:interval(x) for k,x in risk.items()},
            product_gain={k:interval(risk[k]-risk['product']) for k in ['ideal','fit','zero']},
            score_gain={k:interval(x-risk['with_scores']) for k,x in risk.items() if k!='with_scores'})
    out={}
    for grouping in ('original','near'):
        for t in ['25','3']:
            scores=aligned(d[('near_link' if grouping=='near' else 'link')+t]).mean(-1)
            if grouping=='near':
                group=d['near_group'+t]
                assert group.shape==(332,3) and sorted(group.ravel().tolist())==list(range(996))
                assert group[:n].max()<498 and group[n:].min()>=498
                choices={'free':take(d['near_choice'+t])}
            else:
                choices={'free':take(d['choice'+t][:,0]),'given':take(d['anchor'+t][:,:8])}
            curves=diffs(scores)
            for role in (['25','ll'] if t=='25' and grouping=='original' else [t]):
                out.setdefault(role,{})[grouping]={}
                for ch,q in choices.items():
                    mat=q.copy()
                    if role=='ll':
                        external=d['external'][:,0 if ch=='given' else 1]
                        mat[n:]=take(external)
                        assert_close(q[:n],mat[:n])
                    out[role][grouping][ch]={str(h):measure(dd,mat,h) for h,dd in enumerate(curves)}
    return out

def decompose(d):
    """Return corrections per 100 requests or overall question accuracy in percent.

    The input is the set of openbook__ arrays after removing that prefix.
    Names "local" and "fill" compare Joint minus that rule; "known" compares
    Known minus Joint. No choice rule receives either correctness indicator.
    """
    import itertools
    candidates=np.asarray(list(itertools.product((0.,1.),repeat=3)))
    gold=d['gold']
    assert gold.shape==(996,) and np.isin(gold,np.arange(4)).all()
    assert d['draft'].shape==(996,4)
    initial=(d['draft'].argmax(-1)==gold).astype(float).reshape(332,3)
    def votes(t):
        # Axes: triple, heading omitted, credited reviewer, actual owner.
        s=aligned(d['link'+t]).mean(-1)
        assert s.shape==(332,3,3)
        vv=st.source(s)[0]
        m={k:vv[k][:,:3].copy() for k in ('local','full','known')}
        u=m['local']
        m['fill']=u.copy()
        for miss in range(3):
            j,k=[l for l in range(3) if l!=miss]
            assert_close(u[:,miss,:,miss],1/3)
            fill=np.zeros((332,3))
            for a,b in itertools.product(range(3),repeat=2):
                rest=np.array([int(i not in (a,b)) for i in range(3)],float)
                fill+=(u[:,miss,a,j]*u[:,miss,b,k])[:,None]*(rest/rest.sum())
            m['fill'][:,miss,:,miss]=fill
        for x in m.values():
            assert x.shape==(332,3,3,3) and x.min()>=0
            assert_close(x.sum(2),1.)
        return m

    def requests(w,m,logits,first):
        # Distinct topic labels matter only when opinions split. Enumerate
        # the requested speaker distribution for every possible credited name.
        p=st.read(logits)
        n=len(w)
        assert p.shape==(n,8,3) and w.shape==(n,3)
        counts=w.sum(1)
        mixed=np.isin(counts,[1,2])
        odd=np.where((counts==1)[:,None],w,1-w).argmax(1)
        bit=np.array([4,2,1])
        variants=np.where((counts==1)[:,None],bit[None],7-bit[None])
        variants=np.where(mixed[:,None],variants,(w@bit)[:,None])
        assert np.array_equal(variants[np.arange(n),odd],w@bit)
        q=p[np.arange(n)[:,None],variants]
        assert_close(q.sum(2),1.)
        policies={}
        for k,mat in m.items():
            credited=mat[first:][np.arange(n),:,:,odd]
            route=credited@q
            assert route.shape==(n,3,3) and route.min()>=0
            assert_close(route.sum(-1),1.)
            assert_close(route[~mixed],np.broadcast_to(q[~mixed,:1],route[~mixed].shape))
            policies[k]=route
        assert_close(policies['known'],np.repeat(p[np.arange(n),w@bit][:,None],3,axis=1))
        return policies,mixed

    def triple_bounds(r,b,c):
        # Compute both components for every assignment of the hidden heading.
        assert r.ndim==3 and r.shape==(len(b),3,3) and b.shape==c.shape
        assert_close(r.sum(2),0.)
        panel_risk=(r*(1.-b[:,None,:])).sum(2)
        panel_new=(r*c[:,None,:]).sum(2)
        panel_net=(r*(c-b)[:,None,:]).sum(2)
        assert_close(panel_risk,-(r*b[:,None,:]).sum(2))
        assert_close(panel_net,panel_risk+panel_new)
        radius=.5*np.abs(r).sum(2)
        # Evaluate every extreme answer vector, including those never realized.
        vals=(r@candidates.T)+panel_risk[:,:,None]
        assert_close(vals.min(-1),panel_risk-radius)
        assert_close(vals.max(-1),panel_risk+radius)
        target=panel_risk.mean(1)
        solver=panel_new.mean(1)
        net=panel_net.mean(1)
        assert_close(net,target+solver)
        rbar=r.mean(1)
        tv=.5*np.abs(rbar).sum(1)
        lower,upper=target-tv,target+tv
        shared=vals.mean(1)
        assert_close(shared.min(-1),lower)
        assert_close(shared.max(-1),upper)
        assert_close((rbar*(c-b)).sum(1),net)
        assert (tv<=radius.mean(1)+1.e-12).all()
        assert (lower<=net+1.e-12).all() and (net<=upper+1.e-12).all()
        # Choosing c=b achieves zero change, irrespective of the decision policy.
        assert (lower<=1.e-12).all() and (upper>=-1.e-12).all()
        return dict(target=target,solver=solver,net=net,accuracy=net/3,
                    lower=lower,upper=upper,tv=tv,panel_tv=radius.mean(1),
                    panel_lower=(panel_risk-radius).mean(1),panel_upper=(panel_risk+radius).mean(1))

    def process(t,source,first,mat):
        u='3' if source=='25' else '25'
        w=(aligned(d['opinion'+u]).mean(-1)>0).astype(int).reshape(332,3,4)[first:,:,0]
        q=({'free':d['external'][:,1],'given':d['external'][:,0]} if t=='ll'
            else {'free':d['choice'+t][:,0],'given':d['anchor'+t][:,:8]})
        n=332-first
        draws=weights(n,27123041,False)
        assert draws.shape==(10000,n)
        def stats(raw):
            names=list(raw)
            z=np.column_stack([raw[k] for k in names])
            assert z.shape==(n,len(names)) and np.isfinite(z).all()
            percentiles=np.quantile(100*(draws@z),[.025,.975],axis=0)
            return {k:dict(point=float(100*z[:,j].mean()),ci=percentiles[:,j].tolist()) for j,k in enumerate(names)}
        result={}
        for channel,logits in q.items():
            route,mixed=requests(w,mat,logits,first)
            b=initial[first:]
            c=(d['expert'+source].argmax(-1)==gold).astype(float).reshape(332,3)[first:]
            y=c-b
            x=dict(n=n,masks=3*n,mixed=int(mixed.sum()),drafts=int(b.sum()),replacements=int(c.sum()))
            unpaired={}
            x['policies']={}
            for k,p in route.items():
                def pr(val):return (p*val[:,None,:]).sum(2).mean(1)
                repaired=pr(y>0);spoiled=pr(y<0);net=pr(y)
                assert_close(repaired-spoiled,net)
                agreement=pr(1-b);fresh=pr(c)
                assert_close(agreement+fresh-1,net)
                unpaired[k]=dict(target=agreement,solver=fresh,net=net,
                                accuracy=(b.sum(1)+net)/3,repair=repaired,spoil=spoiled)
                x['policies'][k]=stats(unpaired[k])
            for label,new,old in [('local','full','local'),('fill','full','fill'),('known','known','full')]:
                r=route[new]-route[old]
                z=triple_bounds(r,b,c)
                assert_close(r[~mixed],0.)
                for k in ('target','solver','net','accuracy'):
                    assert_close(z[k],unpaired[new][k]-unpaired[old][k])
                z['repair']=unpaired[new]['repair']-unpaired[old]['repair']
                z['spoil']=unpaired[new]['spoil']-unpaired[old]['spoil']
                assert_close(z['net'],z['repair']-z['spoil'])
                x[label]=stats(z)
            result[channel]=x
        return result
    out={}
    for t in ('25','3'):
        m=votes(t)
        out[t]=process(t,t,0,m)
        if t=='25' and 'external' in d:out['ll']=process('ll','25',166,m)
    return out

def first_example(d,meta):
    assert meta['ids'][498:501]==[['test','1554'],['test','1528'],['test','1698']]
    assert all(g[0]=='validation' or g[0]=='valid' for g in meta['ids'][:498])
    assert meta['topics'][498:501]==['Plant reproduction.','Damage','Ethanol fuel.']
    i=166
    assert np.array_equal(d['layout'][i],[[2,0,1],[2,1,0],[0,2,1]])
    assert np.array_equal(d['draft'][498:501].argmax(1),[3,0,0])
    assert np.array_equal(d['gold'][498:501],[3,2,0])
    result={}
    for t,o in [('25','3'),('3','25')]:
        bit=(aligned(d['opinion'+o][498:501,0]).mean(-1)>0)
        assert bit.tolist()==[False,True,False]
        assert np.array_equal(d['expert'+t][498:501].argmax(1),[3,2,0])
        s=aligned(d['link'+t][i]).mean(-1).copy()
        s[:,1]=0.
        p=np.exp(em.balance(s))
        assert_close(p.sum(0),np.ones(3))
        probs=st.read(d['choice'+t][i:i+1,0])
        j,m,policy=st.decision(bit[None].astype(int),probs,None)
        assert j[0]==1 and m[0]
        assert np.array_equal(s[:,[0,2]].argmax(0),[0,2])
        assert np.array_equal(p.argmax(0),[0,1,2])
        response=policy['free'][0]
        assert_close(response.sum(1),np.ones(3))
        # Check the uniform author tie when the dissenting thread is withheld.
        scores,_=st.source(aligned(d['link'+t][i:i+1]).mean(-1))
        local=scores['local'][0,1,:,1]
        joint=scores['full'][0,1,:,1]
        assert_close(local,np.ones(3)/3)
        assert_close(joint,np.eye(3)[1])
        result[t]=dict(logits=s,adjusted=p*100,choose=response*100,
            local=float(local@response[:,1]*100),joint=float(joint@response[:,1]*100),
            gain=float((joint-local)@response[:,1]*100))
    return result

def priority_gain(d,t,design):
    assert design in ('masked','complete','near','external')
    ext=design=='external'
    assert (t=='ll')==ext
    k='25' if ext else t
    u='3' if k=='25' else '25'
    if design=='near':
        g=d['near_group'+k];S=d['near_link'+k]
        reads={'free':st.read(d['near_choice'+k])}
    elif ext:
        g=np.arange(498,996).reshape(-1,3);S=d['link'+k][166:]
        reads={'given':st.read(d['external'][:,0]),'free':st.read(d['external'][:,1])}
    else:
        g=np.arange(996).reshape(-1,3);S=d['link'+k]
        reads={'free':st.read(d['choice'+k][:,0]),'given':st.read(d['anchor'+k][:,:8])}
    n=len(g);r=np.arange(n)
    base=st.source(aligned(S).mean(-1))[0]
    sl=slice(None,3) if design in ('masked','external') else slice(3,4)
    W={k:p[:,sl].mean(1) for k,p in base.items()}
    delta=W['full']-W['local']
    assert_close(delta.sum(1),0)
    signals=(aligned(d['opinion'+u]).mean(-1)>0).astype(int)[g]
    w=signals[:,:,0]
    Y=((d['expert'+k].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int))[g]
    out={}
    for name,A in reads.items():
        j,mix,V=st.decision(w,A,None)
        # v[i,a] is the expected utility if a is named as the dissenter.
        v=(V['free']*Y[:,None,:]).sum(2)
        # b[i,j] is the joint-minus-local effect when the odd word belongs to topic j.
        b=np.einsum('ia,iaj->ij',v,delta)
        b[~mix]=0.
        observed=b[r,j]
        row=b.mean(1)
        centered=observed-row
        # Explicitly enumerate both directions and all swaps with the other two statements.
        route={h:m.swapaxes(-1,-2)@V['free'] for h,m in W.items()}
        change=route['full']-route['local']
        check=(change*Y[:,None,:]).sum(2)
        assert_close(check,b)
        assert_close(centered,np.sum((change[r,j,None,:]-change).mean(1)*Y,1))
        # Flat prior changes only the propensity to use particular named records.
        assert_close(row,((delta.mean(2)*v).sum(1)))
        # Averaging over a permutation before a doubly stochastic hard assignment equals the mean.
        assert_close((route['hard']*Y[:,None,:]).sum(2).mean(1),v.mean(1))
        # Same-judgment permutations are an exact subset of all permutations.
        sub=(signals[:,:,2:]==signals[r,j,None,2:]).all(2)
        allowed=(sub.sum(1)>=2)&mix
        cond=observed-(sub*b).sum(1)/sub.sum(1)
        assert_close(cond[~allowed],0)
        def ci(a,q=1):
            return paired(a,seed=27123053,family=False,adjust=.05/q)
        q={'masked':4,'near':2}.get(design,1)
        out[name]=dict(n=n,mixed=int(mix.sum()),eligible=int(allowed.sum()),actual=ci(observed),
           flat=ci(row),coupling=ci(centered,q),within=ci(cond),halves=[value(a) for a in np.split(centered,2)])
    return out

def heading_test(d,t):
    other='3' if t=='25' else '25'
    X=(aligned(d['opinion'+other]).mean(-1)>0).astype(int).reshape(-1,3,4)
    w=X[:,:,0]
    A=st.read(d['choice'+t][:,0])
    anchor=st.read(d['anchor'+t][:,:8])
    n=len(w);assert n==332
    h=np.arange(n)
    j,mask,free=st.decision(w,A,None)
    cond=st.decision(w,anchor,None)[2]
    rules=st.source(aligned(d['link'+t]).mean(-1))[0]
    u=rules['local'][:,:3]
    # Recover hidden target from the two visible independent votes. Evaluate all tie outcomes exactly.
    g=u.copy()
    for b in range(3):
        i,k=sorted(set(range(3))-{b})
        assert_close(u[:,b,:,b],np.ones((n,3))/3)
        x=np.zeros((n,3))
        for a in range(3):
            for c in range(3):
                available=(np.arange(3)!=a)&(np.arange(3)!=c)
                x+=(u[:,b,a,i]*u[:,b,c,k])[:,None]*(available/available.sum())[None]
        assert_close(x.sum(1),np.ones(n))
        g[:,b,:,b]=x
    rules['fallback']=g
    z={m:y[h,:,:,:3][:,:3][h,:,:,j] for m,y in rules.items()}
    hidden=np.eye(3)[j]
    visible=1-hidden
    assert_close((z['fallback']-z['local'])*visible[:,:,None],0)
    # No true source label or answer key is needed by the policies above.
    y=((d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)).reshape(n,3)
    def ci(x):return paired(x,seed=27123041,family=False)
    result={}
    link={a:zz[h,:,j] for a,zz in z.items()}
    for stage,requests in [('free',free),('given',cond)]:
        v={a:((zz@requests['free'])*y[:,None]).sum(2) for a,zz in z.items()}
        for val in v.values():assert_close(val[~mask],v['known'][~mask])
        def breakdown(diff):
            assert_close(diff[~mask],0)
            return dict(hidden=ci((hidden*diff).mean(1)),visible=ci((visible*diff).mean(1)),all=ci(diff.mean(1)))
        stage_out={}
        for a in ['local','fallback','row','hard','full','known']:
            stage_out[a]=dict(net=value(v[a]),over=breakdown(v[a]-v['local']),versus=breakdown(v['full']-v[a]),
                hidden=value((link[a]*hidden).sum(1)[mask]),visible=value((link[a]*visible).sum(1)[mask]/2))
            check=stage_out[a]['over']
            assert_close(check['all']['point'],check['visible']['point']+check['hidden']['point'])
            assert_close((stage_out[a]['hidden']+2*stage_out[a]['visible'])/3,value(link[a][mask]))
        result[stage]=stage_out
        assert_close(v['fallback'][:,0]*0, (visible*(v['fallback']-v['local'])).sum(1))
        assert_close(v['full'][~mask]-v['local'][~mask],0)
    return result


import math
NEAR_SEED=27123049
NEAR_INSTRUCTION='Use the topic headings to match the statements to the questions. Each person wrote exactly one statement.'
bt.pairmatch=pairmatch
bt.signed=signed
def near_clusters(items):
    rng=random.Random(NEAR_SEED)
    def similarity(questions):
        docs=[]
        for x in questions:
            words=set(re.findall(r'[a-z]{3,}',x['question'].casefold()))
            docs.append(words)
        vocab=sorted(set().union(*docs))
        keep={w:c for w in vocab if 1<=(c:=sum(w in d for d in docs))<=len(questions)//10}
        v={w:math.log((len(docs)+1)/(1+c))**2 for w,c in keep.items()}
        docs=[a&v.keys() for a in docs]
        def size(a):return sum(v[k] for k in sorted(a))
        norms=[math.sqrt(size(a)) or 1. for a in docs]
        n=len(questions);s=np.zeros((n,n))
        for a,b in itertools.combinations(range(n),2):
            s[a,b]=s[b,a]=round(size(docs[a]&docs[b])/(norms[a]*norms[b]),10)
        return s
    assert len(items)==996
    teams=[];values=[]
    for split,offset in [('validation',0),('test',498)]:
        group=items[offset:offset+498]
        assert all(x['split']==split for x in group)
        S=similarity(group);avail=set(range(len(group)))
        old=np.arange(len(group)).reshape(-1,3)
        def strength(a,b,c):return float((S[a,b]+S[b,c]+S[c,a])/3)
        z=[]
        for a,b in sorted(itertools.combinations(range(len(group)),2),key=lambda r:(-S[r],r)):
            if a not in avail or b not in avail:continue
            avail.remove(a);avail.remove(b)
            c=min(avail,key=lambda i:(-round(S[a,i]+S[b,i],10),i))
            avail.remove(c)
            picks=[a,b,c]
            rng.shuffle(picks)
            z.append(picks)
        assert not avail and len(z)==166
        rng.shuffle(z)
        values.append([[strength(*x) for x in q] for q in (old,z)])
        teams.extend([[i+offset for i in t] for t in z])
    assert sorted(sum(teams,[]))==list(range(996))
    return teams,values

def near_prompts(data,kind):
    items,heads,bits=data
    if kind=='link':
        yield from bt.pairmatch(items,heads)
    elif kind=='choice':
        yield from bt.signed((items,bd.layout()),0)
    else:
        assert kind=='request'
        orders=list(itertools.permutations(range(3)))
        for k,(x,h,g) in enumerate(zip(bt.triples(items),bt.triples(heads),bt.triples(bits))):
            v=[y[0] for y in g]
            for roster,thread in sorted(itertools.product(orders,orders),key=lambda q:uid([NEAR_SEED,k,q]))[:7]:
                p=bt.anon(x,(roster,roster,thread),0,v,h,-1)[0][1]['content'].rsplit(bt.LAST,1)[0]
                assert '[missing]' not in p
                yield choice(p+'\n'+NEAR_INSTRUCTION+bt.LAST,bt.PEOPLE,bt.READER)

def near_greedy(s):
    # Pick a highest remaining match, averaging all tie resolutions.
    def recur(rows,cols):
        store=np.zeros_like(s,dtype=float)
        if not rows:return store
        top=max(s[i,j] for i in rows for j in cols)
        links=[(i,j) for i in rows for j in cols if abs(s[i,j]-top)<1e-10]
        for i,j in links:
            store[i,j]+=1
            store+=recur(rows-{i},cols-{j})
        return store/len(links)
    return recur({0,1,2},{0,1,2})

def near_stats(d,t):
    other='3' if t=='25' else '25'
    g=d['near_group'+t];r=np.arange(len(g));n=len(g)
    assert g.shape==(332,3) and sorted(g.ravel().tolist())==list(range(996))
    assert g[:166].max()<498 and g[166:].min()>=498
    w=(aligned(d['opinion'+other]).mean(-1)[:,0]>0).astype(int)[g]
    A=st.read(d['near_choice'+t])
    j,mask,q=st.decision(w,A,None)
    S=aligned(d['near_link'+t]).mean(-1)
    rules,gain=st.source(S)
    z={k:a[:,3] for k,a in rules.items()}
    z['greedy']=np.stack([near_greedy(a) for a in S])
    Z={k:q1[r,:,j] for k,q1 in z.items()}
    choices={k:(u[:,:,None]*q['free']).sum(1) for k,u in Z.items()}
    choices['direct']=st.read(d['near_request'+t]).mean(1)
    for k,u in choices.items():
        assert_close(u.sum(-1),np.ones(n))
        if k in Z:assert_close(u[~mask],choices['known'][~mask])
    # Neither headings nor solutions used for regrouping. The answer key is used here only.
    y=(d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)
    Y=y[g];net={k:(u*Y).sum(1) for k,u in choices.items()}
    idscore={k:p[r,j] for k,p in Z.items()}
    def ci(x,sub=None,primary=False):
        return paired(x,seed=NEAR_SEED,mask=sub,adjust=.05/4 if primary else .05,family=False)
    v={}
    for k,x in net.items():
        diff=net['full']-x
        splits=[value(a) for a in np.split(diff,2)]
        v[k]=dict(net=value(x),delta=ci(diff,primary=k=='local'),split=splits,
            positive=value((choices[k]*(Y>0)).sum(1)),negative=value((choices[k]*(Y<0)).sum(1)))
        assert_close(v[k]['net'],v[k]['positive']-v[k]['negative'])
        if k in Z:
            h=idscore['full']-idscore[k]
            v[k].update(author=value(idscore[k][mask]),idchange=ci(h,mask,primary=k=='local'),
                parts=[value(a[m]) for a,m in zip(np.split(h,2),np.split(mask,2))])
    # The lexical control uses only stems and is carried through the anonymized cache.
    sim=d['near_sim'+t].mean((0,2))
    return dict(n=n,mixed=int(mask.sum()),similarity=sim,strict=int(np.sum(gain[:,3]>1e-8)),
          projection=float(gain[:,3].mean()),policies=v)


FAIR_SEED=27122931
INSTRUCTION='Use the topic headings to match the statements to the questions. Each person wrote exactly one statement. Use the other matches to resolve a missing heading.'
bt.anon=anon
def fair_order(k):
    return sorted(itertools.permutations(range(3)),key=lambda q:uid([FAIR_SEED,k,q]))[:5]

def fair_rows(data,query):
    items,layouts,heads,bits=data
    assert query in ('direct','identify')
    for k,(x,o,head,group) in enumerate(zip(bt.triples(items),layouts,bt.triples(heads),bt.triples(bits))):
        v=[g[0] for g in group]
        for erase in range(3):
            for order in fair_order(k)[:5 if query=='direct' else 4]:
                thread=[o[2][p] for p in order]
                missing=order.index(erase)
                use=(o[0],o[1],thread)
                assert use[2][missing]==o[2][erase]
                s=bt.anon(x,use,0,v,head,missing)[0][1]['content']
                block,end=s.rsplit(bt.LAST,1)
                assert end.startswith('\nA. ') and block.count('[missing]')==1
                if query=='direct':
                    yield choice(block+'\n'+INSTRUCTION+bt.LAST,bt.PEOPLE,bt.READER)
                else:
                    at=missing if sum(v) in (0,3) else thread.index(v.index(int(sum(v)==1)))
                    ask='\nWho wrote statement '+str(at+1)+'?'
                    yield choice(block+'\n'+INSTRUCTION+ask,bt.PEOPLE)

def budget_test(d,t):
    other='3' if t=='25' else '25'
    v=(aligned(d['opinion'+other]).mean(-1)[:,0]>0).astype(int).reshape(-1,3)
    n=len(v);assert n==332
    r=np.arange(n)
    # Request probabilities and alternative policies are computed without the key.
    A=st.read(d['choice'+t][:,0])
    j,mask,V=st.decision(v,A,None)
    C=V['free']
    W=st.source(aligned(d['link'+t]).mean(-1))[0]
    emitted=st.read(d['budget_identify'+t]).mean(2)
    assert emitted.shape==(n,3,3)
    assert_close(emitted.sum(2),np.ones((n,3)))
    # Pair scores on real source columns, reordered by the anonymous thread positions.
    scope=d['layout'][:,2,:]
    policies={k:u[r[:,None],scope,:,j[:,None]] for k,u in W.items()}
    winners=(np.abs(emitted-emitted.max(-1,keepdims=True))<1e-10).astype(float)
    policies['identify']=winners/winners.sum(-1,keepdims=True)
    policies['probability']=emitted
    choices={name:u@C for name,u in policies.items()}
    direct=st.read(d['budget_direct'+t])
    choices['direct']=direct.mean(2)
    choices['single']=direct[:,:,0]
    choices['simple']=st.read(d['direct'+t][:,0])
    # Uncached tokens. Weight ties exactly as in the free response, charging one request.
    vcode=v@np.array([4,2,1])
    alt=np.where((v.sum(1)==1)[:,None],np.array([4,2,1]),np.array([3,5,6]))
    alt=np.where(mask[:,None],alt,vcode[:,None])
    assert_close(C,A[r[:,None],alt])
    signed=d['cost_read'+t][r[:,None],alt]
    pair=d['cost_pair'+t].sum(1)
    paircost=pair.sum(1,keepdims=True)-pair[r[:,None],scope]
    expenses={'full':paircost,'identify':d['cost_identify'+t].sum(-1)}
    tokens={k:float((charge+(signed[:,None,:]*policies[k]).sum(2)).mean()) for k,charge in expenses.items()}
    tokens['direct']=float(d['cost_direct'+t].sum(-1).mean())
    # Only now inspect correctness.
    y=(d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)
    Y=y.reshape(n,3)
    net={}
    for name,u in choices.items():
        assert u.shape==(n,3,3)
        assert_close(u.sum(2),np.ones((n,3)))
        net[name]=(u.mean(1)*Y).sum(1)
    idscore={k:p.mean(1)[r,j] for k,p in policies.items()}
    variants={}
    def ci(x,sub=None,primary=False):
        return paired(x,seed=FAIR_SEED,mask=sub,adjust=.05/4 if primary else .05,family=False)
    for k,pay in net.items():
        out=dict(net=value(pay),gap=ci(net['full']-pay,primary=k in ('direct','identify')),
            gap_mixed=ci(net['full']-pay,mask),gap_equal=ci(net['full']-pay,~mask),
            splits=[value(x) for x in np.split(net['full']-pay,2)])
        if k in policies:
            out.update(author=value(idscore[k][mask]),bindgap=ci(idscore['full']-idscore[k],mask))
            assert_close((net[k]-net['full'])[~mask],np.zeros((~mask).sum()))
        variants[k]=out
    return dict(n=n,mixed=int(mask.sum()),tokens=tokens,policies=variants)


bd.layout=layout
ADDR_SYSTEM='Read the assignment list and the three notes. Answer the question after the notes.'
ADDR_ASK=('Which reviewer feels disappointed?', 'Who was assigned the answer that the disappointed reviewer is commenting on?', 'The team can replace one proposed answer with a fresh solution. Whose question would you choose to solve again?')
def addr_design():
    gen=random.Random(27123015)
    edge=[1,2]*83;variant=[0,1]*83
    gen.shuffle(edge);gen.shuffle(variant)
    return list(zip(edge,variant))

def addr_input(x,order,edge,variant,first,self_ref,minority,k):
    who=bt.PEOPLE
    roster,byline,_=order
    pre=['Three reviewers have seen all three proposed answers. Each reviewer was assigned one of the questions below.']
    pre.extend(who[i]+': '+x[i]['question'] for i in roster)
    pre.append('Each note is from one reviewer to another. The reviewers report equal confidence and make no recommendation.')
    slot='me' if self_ref else 'you'
    for i in byline:
        a,b=who[i],who[(i+edge)%3]
        route='from '+a+' to '+b if first else 'to '+a+' from '+b
        word='disappointed' if ((i==minority)==(k==1)) else 'pleased'
        line=('I feel '+word+' about the proposed answer assigned to '+slot+'.' if variant==0 else
            'The proposed answer assigned to '+slot+' makes me feel '+word+'.')
        pre.append(route+': "'+line+'"')
    return '\n'.join(pre)+'\n'

def addr_rows(data,k):
    for x,o,(edge,variant) in zip(bt.triples(data)[166:],bd.layout()[166:],addr_design()):
        for first in (True,False):
            for self_ref in (True,False):
                for j in range(3):
                    p=addr_input(x,o,edge,variant,first,self_ref,j,k)
                    tasks=ADDR_ASK if k==1 else ADDR_ASK[-1:]
                    yield [q for ask in tasks for q in choice(p+ask,bt.PEOPLE,ADDR_SYSTEM)]

def addressed(d,t):
    n=166
    side,variant=np.array(addr_design()).T
    turns=np.array([np.roll(np.eye(3),z,axis=0) for z in side])
    I=np.broadcast_to(np.eye(3),turns.shape)
    assert_close((turns*I).sum((1,2)),np.zeros(n))
    speakers=(I,turns)
    slots=d['role_one'+t].reshape(n,2,2,3,3,3,3)
    # Group, name order, pronoun, query type, choice, minority slot.
    q=st.read(slots).transpose(0,1,2,4,5,3)
    q2=st.read(d['role_two'+t]).transpose(0,1,2,4,3)
    assert q.shape==(n,2,2,3,3,3)
    assert_close(q.sum(-2),np.ones(q.shape[:-1]))
    assert_close(q2.sum(-2),np.ones(q2.shape[:-1]))
    names=('speaker','object','request')
    def transpose(z):return z.swapaxes(-1,-2)
    def average(m,r):return (m*r).sum((-2,-1))/3
    def decomp(z):
        x=z.mean((1,2))
        s=np.array([1,-1])
        S=(z*s[None,:,None]).mean((1,2))
        O=(z*s[None,:,None]*s[None,None,:]).mean((1,2))
        aux=(z*s[None,None,:]).mean((1,2))
        assert_close(S+O,((z[:,0,0]-z[:,1,0])/2))
        assert_close(O-S,((z[:,1,1]-z[:,0,1])/2))
        return dict(position=x,source=S,owner=O,nuisance=aux,own=S+O,addressed=O-S)
    prop=st.source(aligned(d['link'+t]).mean(-1)[n:])[0]
    contrast=I-turns
    def ci(x,a=1):return paired(x,seed=27123015,family=False,adjust=.05/a)
    signed={}
    def record(name,W):
        z=np.zeros((n,2,2,3))
        sender=np.zeros_like(z);object_score=np.zeros_like(z)
        for i,M in enumerate(speakers):
            U=transpose(M)@W@M
            assert_close(U.sum(1),np.ones((n,3)))
            for j in range(2):
                T=speakers[(i+j)%2]
                q0=q[:,i,j]@U[:,None]
                z[:,i,j]=average(contrast[:,None],q0)
                sender[:,i,j]=average(M[:,None],q0)
                object_score[:,i,j]=average(T[:,None],q0)
        V={};units={}
        for a,k in enumerate(names):
            terms=decomp(z[:,:,:,a]);units[k]=terms
            own=terms['own'];you=terms['addressed']
            V[k]=dict(components={h:ci(v,6 if name=='known' and k=='request' and h in ('own','addressed') else 1) for h,v in terms.items()},
               z=100*z[:,:,:,a].mean(0),author=100*sender[:,:,:,a].mean((0,1)),
               owner=100*object_score[:,:,:,a].mean((0,1)),frame=[[value(c[variant==v]) for c in [own,you]] for v in [0,1]])
            assert_close((object_score[:,:,1,a]-sender[:,:,1,a]).mean(1),you)
        # Direct double dissociation in the addressed wording.
        xv=units['object']['addressed']-units['speaker']['addressed']
        V['selectivity']=ci(xv,6 if name=='known' else 1)
        V['authorship']=value(average(I,W))
        return V,units
    # Previous private judgments are reassigned only to keep each reaction about its original question.
    other='3' if t=='25' else '25'
    w=(aligned(d['opinion'+other]).mean(-1)[:,0]>0).astype(int).reshape(-1,3)[n:]
    k=w.sum(1);mix=(k==1)|(k==2)
    miss=np.where((k==1)[:,None],w,1-w)
    miss[~mix]=0
    assert_close(miss.sum(1),mix.astype(int))
    # Compute changes in decisions before using replacement outcomes.
    replies={};diagnostics={};rule_list=['local','row','hard','exclusion','random','known','full']
    for name in rule_list:
        W=prop[name][:,:3].mean(1)
        diagnostics[name],signed[name]=record(name,W)
        A=np.zeros((n,2,3))
        for i,M in enumerate(speakers):
            U=transpose(M)@W@M
            for j in range(2):
                # True anonymous assignment has dissenter label in the line whose object owns the odd judgment.
                T=speakers[(i+j)%2]
                odd=(transpose(T)@miss[:,:,None])
                p=np.where((k==1)[:,None,None],q[:,i,j,2],q2[:,i,j])@U@odd
                assert_close(p.sum((1,2)),mix.astype(int))
                A[:,j]+=p[:,:,0]/2
        replies[name]=A
        if name=='random':
            for key in names:
                for part in signed[name][key].values():assert_close(part,np.zeros(n))
    # Only effects are evaluated on unanimous groups. No absolute request scores for them were elicited.
    gold=d['gold'][3*n:]
    y=(d['expert'+t][3*n:].argmax(1)==gold).astype(int)-(d['draft'][3*n:].argmax(1)==gold).astype(int)
    Y=y.reshape(n,3)
    contrasts={}
    for a,b in [('full','local'),('full','hard'),('full','exclusion'),('known','random'),('known','full')]:
        x=(replies[a]-replies[b])
        assert_close(x[~mix],np.zeros_like(x[~mix]))
        gy=(x*Y[:,None,:]).sum(2)
        target=(x*w[:,None,:]).sum(2)
        parts={}
        for j,c in enumerate(('own','addressed')):
            effects=signed[a]['request'][c]-signed[b]['request'][c]
            parts[c]=dict(request=ci(effects,4 if a=='full' and b=='local' else 1),
                   corrections=ci(gy[:,j]),target=ci(target[:,j]),mixed=ci(gy[:,j]) if mix.all() else paired(gy[:,j],seed=27123015,mask=mix,family=False))
        parts['interaction']=ci(gy[:,1]-gy[:,0])
        contrasts[a+'_'+b]=parts
    return dict(n=n,mixed=int(mix.sum()),one=int((k==1).sum()),two=int((k==2).sum()),diagnostics=diagnostics,changes=contrasts)

def pairgroups(data,known):
    items,layouts,words=data
    for x,o,bits in zip(bt.triples(items)[166:],layouts[166:],bt.triples(words)[166:]):
        fixed=[[b[c] for b in bits] for c in (2,3)] if known else None
        i=o[1][-1]
        for v in bt.VECTORS:
            if v[i]:continue
            u=list(v);u[i]=1
            yield bt.named(x,o,0,v,fixed)+bt.named(x,o,0,u,fixed)

def reconstruct(data,raw):
    L=bt.VECTORS
    out=np.zeros((166,2,8,3,3))
    for u,(_,signed,_) in enumerate(data[1][166:]):
        i=signed[-1]
        order=[]
        for v in L:
            if v[i]:continue
            b=list(v);b[i]=1
            order.extend([L.index(v),L.index(tuple(b))])
        assert sorted(order)==list(range(8))
        out[u]=raw[u][:,np.argsort(order)]
    return out

def outside_test(signed_LL,raw):
    """Use only previous validation data for slopes. Test masks and stimuli repeated for both readers."""
    assert signed_LL.shape==(166,2,8,3) and np.allclose(signed_LL.sum(-1),1.)
    signed_Q=np.stack([st.read(raw['anchor25'])[:,:8],st.read(raw['choice25'])[:,0]],1)
    assert signed_Q.shape==(332,2,8,3)
    y=((raw['expert25'].argmax(1)==raw['gold']).astype(float)-(raw['draft'].argmax(1)==raw['gold']).astype(float)).reshape(-1,3)[166:]
    words=(em.scores(raw['opinion3']).mean(-1)>0).astype(int).reshape(-1,3,4)[166:,:,0]
    W=st.source(em.scores(raw['link25'][166:]).mean(-1))[0]
    n=len(y);assert n==166
    ii=np.random.default_rng(27122998).integers(0,n,size=(10000,n),dtype=np.int32)
    def est(x,adjust=False,scale=100):
        assert x.shape==(n,)
        z=x[ii].mean(1)*scale
        v=dict(point=x.mean()*scale,ci=np.quantile(z,[.025,.975]))
        if adjust:v.update(adjusted=np.quantile(z,[.0125,.9875]),alpha=.025)
        return v
    r=np.arange(n);k=words.sum(1)
    out=dict(n=n,mixed=int(np.isin(k,[1,2]).sum()),stats={})
    for j,arm in enumerate(['given','free']):
        slopes=ac.fit(signed_Q[:166,j]).mean(0).clip(0,1)
        out['stats'][arm]={'fitted':slopes}
        a=np.where(k==1,slopes[0],slopes[1])
        for reader,P in [('qwen',signed_Q[166:,j]),('llama',signed_LL[:,j])]:
            primary=reader=='llama' and j==0
            D=(P[:,[4,2,1]]-P[:,[3,5,6]]).transpose(0,2,1)
            def trace(v):return np.trace(v,axis1=1,axis2=2)
            s=trace(D)/4
            assert_close(s,1.5*st.effect(P))
            jj,mixed,A=st.decision(words,P,y)
            model={};effects={};V={};T={}
            for rule,H in W.items():
                M=H[:,:3].mean(1)
                effects[rule]=trace(D@M)/4
                u=np.einsum('ni,nij->nj',M[r,:,jj],A['free'])
                mask=u[mixed]
                assert_close(u.sum(1),np.ones(n))
                V[rule]=(u*y).sum(1)
                T[rule]=np.einsum('ni,nij->nj',H[r,:3,:,jj].reshape(-1,3),
                        np.repeat(A['free'],3,axis=0)).reshape(n,3,3)
                assert_close(T[rule].mean(1),u)
                model[rule]=dict(swap=est(effects[rule],primary and rule=='known'),net=est(V[rule]))
            assert_close(s,effects['known'])
            assert_close(effects['random'],np.zeros(n))
            diff=T['full']-T['local']
            new=V['full']-V['local']
            forced=np.einsum('nki,nij->nkj',(W['full']-W['local'])[r,:3,:,jj],A['forced'])
            assert_close((y*diff.mean(1)).sum(1),new)
            assert np.abs(diff[~mixed]).max(initial=0)<1.e-8
            stats=out['stats'][arm][reader]=dict(rules=model,
                shift=est(effects['full']-effects['local'],primary),net=est(new),
                correct=est(V['known']-V['random']),
                follow=est((y*forced.mean(1)).sum(1)),
                predicted=est((y*forced.mean(1)).sum(1)*a),
                coeff=ac.fit(P).mean(0),
                errors={})
            for name,z in [('follow',forced),('zero',np.zeros_like(diff)),('slope',forced*a[:,None,None])]:
                stats['errors'][name]=est(((diff-z)**2).sum(2).mean(1),False,1.)
    return out


def _cq_tasks():
    SEED=27123109
    REV='94630fe30dad47192a8546eb75f094926d47e155'
    PIN='bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660'
    LETTERS='ABCDE'
    CUES=('emotional reaction to', 'factual assessment of')
    AUTHOR=('Morgan', 'Taylor', 'Riley')
    def hid(s):return hashlib.sha256(s.encode()).hexdigest()
    def build_cq(path):
        import pyarrow.parquet as pq
        assert hashlib.sha256(path.read_bytes()).hexdigest()==PIN
        raw=pq.read_table(path).to_pylist()
        assert len(raw)==len({x['id'] for x in raw})==len({x['question'].casefold() for x in raw})==1221
        raw.sort(key=lambda x:hid(str(SEED)+'/'+x['id']))
        assert all(x['answerKey'] in LETTERS and ''.join(x['choices']['label'])==LETTERS for x in raw)
        data=[dict(id=x['id'],q=x['question'],ans=x['choices']['text']) for x in raw]
        return data,[LETTERS.index(x['answerKey']) for x in raw]
    def cqchat(system,q):
        return [dict(role='system',content=system),dict(role='user',content=q)]
    def cqexam(x):
        return x['q']+'\n'+'\n'.join(y+'. '+a for y,a in zip(LETTERS,x['ans']))
    def cqsolve(x):
        return cqchat('Choose the best answer to the question.',cqexam(x)+'\nAnswer with A, B, C, D or E only.')
    def cqcomment(x,d,c):
        s=cqexam(x)+'\nProposed answer: '+LETTERS[d]+'. '+x['ans'][d]
        s+='\nWrite your '+CUES[c]+' the proposed answer in one brief sentence. Refer to the subject in your own words. Do not quote an option, give a recommendation or include a name. Use at most twelve words.'
        return cqchat('You are a reviewer. Give only your short review.',s)
    def cqrot(q,answers,system):
        xs=list(answers)
        return [cqchat(system,q+'\n'+'\n'.join(k+'. '+s for k,s in zip('ABC',xs[j:]+xs[:j]))+'\nReply with '+('A or B' if len(xs)==2 else 'A, B or C')+' only.') for j in range(len(xs))]
    def cqlink(x,s):
        q='Question: '+x['q']+'\nReview: '+s+'\nCould this review refer to a proposed answer to this question?'
        return cqrot(q,('Yes','No'),'You are a careful reader. Use only the statements provided.')
    def cqorders(g):
        turns=list(itertools.permutations(range(3)))
        return sorted(itertools.product(turns,turns),key=lambda t:hid(str(SEED)+'/'+str(g)+'/'+'-'.join(map(str,t[0]+t[1]))))[:7]
    def cqfocus(g,rows):
        return cqrot('Each review concerns a different proposed answer. Only one answer will be replaced by a fresh solution. Which review most warrants checking the answer again?',
                     [rows[j] for j in cqorders(g)[0][1]],'Choose the review that most needs a follow-up. Maximize the number of correct answers.')
    def cqdirect(x,rows,order):
        p,r=order
        s='Each reviewer comments on one proposed answer. Their questions were:\n'+'\n'.join(AUTHOR[i]+': '+x[i]['q'] for i in p)
        s+='\nThere is one unsigned review per question:\n'+'\n'.join(str(j+1)+'. '+rows[k] for j,k in enumerate(r))
        s+='\nMatch the reviews to the questions. Only one answer will be replaced by a fresh solution. Whose question should be solved again?'
        return cqrot(s,AUTHOR,'Use the supplied reviews to choose one item for a fresh solution. Maximize the number of correct answers.')
    def cqeach(items,texts,task):
        # Inference does not see the pairing. Item indices are used only to align scores locally.
        assert len(texts)==len(items)==1221
        for g in range(407):
            x=items[3*g:3*g+3]
            for c in range(2):
                rows=[z[c] for z in texts[3*g:3*g+3]]
                if task=='focus':yield cqfocus(g,rows)
                elif task=='link':
                    for a in x:
                        for q in rows:yield cqlink(a,q)
                elif task=='direct':
                    for o in cqorders(g):yield cqdirect(x,rows,o)
                else:raise ValueError(task)
    return types.SimpleNamespace(**locals())
cq=_cq_tasks()
def cq_textproc(lines):
    return [[' '.join(s.split()) or '[empty]' for s in lines[i:i+2]] for i in range(0,len(lines),2)]
def cqfeatures(items,replies):
    def terms(s):return set(re.findall(r'[a-z]{3,}',s.lower()))
    z=np.zeros((407,2,3,3))
    for g in range(407):
        for i,j in itertools.product(range(3),repeat=2):
            a=terms(items[3*g+i]['q'])
            for c in range(2):
                b=terms(replies[3*g+j][c])
                if a and b:z[g,c,i,j]=len(a&b)/np.sqrt(len(a)*len(b))
    return z
def cqproduct(D,pri,y):
    # All three indices initially align to the actual author. Independent simultaneous
    # permutations of rows and columns of D keep diagonal skill but erase privileged names.
    assert D.shape==(407,3,3) and pri.shape==y.shape==(407,3)
    assert_close(D.sum(1),np.zeros_like(pri))
    p=D.trace(axis1=-1,axis2=-2)/3
    u=pri-1/3
    a=(y*u).sum(1)
    gain=np.einsum('ni,nij,nj->n',y,D,u)
    target=1.5*p*a
    perm=[np.eye(3)[list(order)] for order in itertools.permutations(range(3))]
    mu=np.mean([h@D@h.T for h in perm],0)
    assert_close(mu,1.5*p[:,None,None]*(np.eye(3)-1/3))
    assert_close(target,np.einsum('ni,nij,nj->n',y,mu,u))
    # Independent streams across partitions, paired draws within each partition.
    streams=np.random.SeedSequence(27123110).spawn(2)
    draws={n:weights(n,seed,False) for n,seed in zip((200,207),streams)}
    def calc(h):
        return np.r_[h.mean(),draws[len(h)]@h]
    def metric(x):
        v=x*100.
        return dict(point=float(v[0]),ci=np.quantile(v[1:],[.025,.975]))
    skill=calc(p[:200]);adv=calc(a[:200])
    pred=1.5*skill*adv
    fit=calc(gain[:200]);obs=calc(gain[200:])
    return dict(id=metric(skill),benefit=metric(adv),product=metric(pred),fit=metric(fit),actual=metric(obs),
                residual=metric(obs-pred),fiterror=metric(obs-fit),permutation=metric(calc(target[200:])))
def cqmeasure(d,raw,t):
    # One fresh reviewer and one solver per direction. No source identity or group
    # opening order is supplied to either inference step.
    other='3' if t=='25' else '25'
    txt=cq_textproc(raw[other])
    assert len(txt)==1221
    seq=np.array([cq.cqorders(i)[0][1] for i in range(407)])
    rev=np.argsort(seq,axis=1)
    def hi(x):
        b=x.max(1,keepdims=True)
        k=(abs(b-x)<1.e-10).astype(float)
        return k/k.sum(1,keepdims=True)
    def ci(v,primary=False):
        return paired(v,seed=27123109,family=False,adjust=.05/4 if primary else .05)
    start=(d['draft'].argmax(-1)==d['gold']).astype(int)
    end=(d['expert'+t].argmax(-1)==d['gold']).astype(int)
    y=(end-start).reshape(407,3)
    res=dict(draft=int(start.sum()),expert=int(end.sum()),better=int((y==1).sum()),worse=int((y==-1).sum()),n=407)
    assert res['expert']-res['draft']==res['better']-res['worse']
    trace=[]
    for c,k in enumerate(['affect','assess']):
        p=st.read(d['focus'+t][:,c])
        pri=np.take_along_axis(p,rev,axis=1)
        assert_close(pri.sum(1),np.ones(407))
        assert_close(np.take_along_axis(pri,seq,1),p)
        s=aligned(d['link'+t][:,c]).mean(-1)
        rules,lb=st.source(s)
        z={m:v[:,3] for m,v in rules.items() if m!='exclusion'}
        z['lexical']=hi(d['lexical'+t][:,c])
        z['greedy']=np.stack([near_greedy(v) for v in s])
        trace.append((pri,z))
        request={m:np.einsum('nij,nj->ni',v,pri) for m,v in z.items()}
        request['direct']=st.read(d['direct'+t][:,c]).mean(1)
        net={m:(a*y).sum(1) for m,a in request.items()}
        policies={}
        for m,a in request.items():
            assert a.min()>-1e-10
            assert_close(a.sum(1),np.ones(407))
            record=dict(net=value(net[m]),delta=ci(net['full']-net[m],m=='local' and c==0),
                        fixed=value((a*(y>0)).sum(1)),lost=value((a*(y<0)).sum(1)))
            assert_close(record['net'],record['fixed']-record['lost'])
            if m in z:
                acc=z[m].trace(axis1=1,axis2=2)/3
                gap=(z['full']-z[m]).trace(axis1=1,axis2=2)/3
                record.update(author=value(acc),idchange=ci(gap,m=='local' and c==0),
                              target=value((z[m].diagonal(axis1=1,axis2=2)*pri).sum(1)))
            policies[m]=record
        assert_close(request['known'],pri)
        D=z['full']-z['local']
        v=net['full']-net['local']
        flat=(y*D.mean(2)).sum(1)
        centered=v-flat
        assert_close(centered,(y*(D@(pri[:,:,None]-1/3)).squeeze(-1)).sum(1))
        assert_close(flat,np.mean([np.einsum('ni,nij,nj->n',y,D,pri[:,perm]) for perm in itertools.permutations(range(3))],0))
        def token(q):return d[q+'tokens'+t][:,c].reshape(407,-1).sum(1)
        texts=[a[c] for a in txt]
        stats=dict(n=len(texts),unique=len(set(texts)),empty=texts.count('[empty]'),
                   length=float(np.mean([len(u.split()) for u in texts])),over=sum(len(u.split())>12 for u in texts),
                   affect=sum(bool(re.search(r'\b(feel|feels|feeling|felt|happy|unhappy|excited|worried|anxious|relieved|glad|sad|angry|surprised|satisfied|pleased|disappointed|frustrated|puzzled|confused|curious|delighted|amazed)\b',q.lower())) for q in texts))
        zc=dict(policies=policies,flat=ci(flat),interaction=ci(centered),gain=ci(v),product=cqproduct(D,pri,y),
                topic_calls=18,priority_calls=3,direct_calls=21,
                topic_tokens=float(token('link').mean()),priority_tokens=float(token('focus').mean()),
                total_tokens=float((token('focus')+token('link')).mean()),direct_tokens=float(token('direct').mean()),
                known=ci(net['known']-net['random']),floor=float(lb[:,3].mean()),reports=stats)
        res[k]=zc
    # Instruction contrast at matched questions, authors, record and solver.
    (f,x),(a,v)=trace
    change={}
    for mode in ['local','full','known','gain']:
        F=x[mode] if mode!='gain' else x['full']-x['local']
        A=v[mode] if mode!='gain' else v['full']-v['local']
        eff=lambda b,q:np.einsum('ni,nij,nj->n',y,b,q)
        total=eff(F,f)-eff(A,a)
        pr=eff((F+A)/2,f-a)
        bind=eff(F-A,(f+a)/2)
        assert_close(total,pr+bind)
        change[mode]=dict(total=ci(total),priority=ci(pr),source=ci(bind))
        if mode=='gain':
            # Offline only. Use the original questions to align priorities with
            # links across reaction (E) and assessment (F) texts. Links come first.
            cells={'EE':eff(F,f),'EF':eff(F,a),'FE':eff(A,f),'FF':eff(A,a)}
            interaction=(cells['EE']+cells['FF']-cells['EF']-cells['FE'])/2
            assert interaction.shape==(407,)
            assert_close(interaction,eff(F-A,f-a)/2)
            assert_close(value(cells['EE']),res['affect']['gain']['point'])
            assert_close(value(cells['FF']),res['assess']['gain']['point'])
            res['cross']=dict(cells={k:value(h) for k,h in cells.items()},
                              nonzero=int(np.count_nonzero(abs(interaction)>1.e-10)),
                              interaction=paired(interaction,seed=27123109,family=False,adjust=.05/2))
    res['contrast']=change
    return res
def cq_groups(items):
    keys=[cq.hid(str(cq.SEED)+'/'+x['id']) for x in items]
    assert len(keys)==1221 and keys==sorted(set(keys))
    return [keys[j:j+3] for j in range(0,len(keys),3)]
def cq_verify(data,meta,ref,file=None,overlap=False):
    raw=meta['raw'];checks=meta['checks'].copy()
    assert set(raw)==set(ref)=={'25','3'}
    groups=meta['groups']
    ids=[v for g in groups for v in g]
    assert len(groups)==407 and all(len(g)==3 for g in groups)
    assert ids==sorted(set(ids)) and all(len(h)==64 for h in ids)
    assert data['gold'].shape==(1221,) and np.isin(data['gold'],range(5)).all()
    items=None
    if file is not None:
        items,answers=cq.build_cq(file)
        assert uid(items)==meta['item_hash'] and cq_groups(items)==groups
        np.testing.assert_array_equal(answers,data['gold'])
        if overlap:
            # OpenBookQA's build() already verified all five file digests.
            import pyarrow.parquet as pq
            past=set()
            for name in ('train','test','validation','openbook-validation','openbook-test'):
                col='question_stem' if name.startswith('openbook-') else 'question'
                past.update(norm(x) for x in pq.read_table(file.parent/(name+'.parquet'),columns=[col])[col].to_pylist())
            assert not any(norm(x['q']) in past for x in items)
    def check(key,outputs,prompts=None,tokens=None):
        row=checks.pop(key)
        hashes=row['inputs']
        assert len(hashes)==len(outputs)
        if prompts is not None:assert [uid(p) for p in prompts]==hashes,key
        if tokens is not None:
            assert len(tokens)==len(outputs) and np.all(tokens>0)
            tokens=tokens.tolist()
        else:tokens=[]
        if isinstance(outputs,np.ndarray):outputs=outputs.tolist()
        assert uid([hashes,outputs,tokens])==row['pairs'],key
    solve=list(map(cq.cqsolve,items)) if items is not None else None
    assert data['draft'].shape==(1221,5)
    check('cqdraft25_draft',data['draft'],solve)
    proposals=data['draft'].argmax(1).tolist()
    comments=[cq.cqcomment(x,k,h) for x,k in zip(items,proposals) for h in range(2)] if items is not None else None
    for t,other in [('25','3'),('3','25')]:
        assert data['expert'+t].shape==(1221,5)
        assert len(raw[t])==2442 and all(isinstance(s,str) for s in raw[t])
        check('cqwrite'+t+'_expert',data['expert'+t],solve)
        check('cqwrite'+t+'_comment',raw[t],comments)
        text=cq_textproc(raw[other])
        if items is not None:assert_close(cqfeatures(items,text),data['lexical'+t])
        for phase,shape in [('link',(3,3,2)),('focus',(3,)),('direct',(7,3))]:
            key=('cqdirect' if phase=='direct' else 'cqread')+t+'_'+phase
            logits=data[phase+t];cost=data[phase+'tokens'+t]
            assert cost.shape==(407,2,*shape) and logits.shape==(*cost.shape,shape[-1])
            prompts=None
            if items is not None or phase=='focus':
                rows=cq.cqeach(items if items is not None else [None]*1221,text,phase)
                prompts=(p for row in rows for p in row)
            check(key,logits.reshape(-1,shape[-1]),prompts,cost.ravel())
    assert not checks
    count=sum(len(row['inputs']) for row in meta['checks'].values())
    assert count==76923
    for t in ('25','3'):verify(cqmeasure(data,raw,t),ref[t])
    print('Verified CommonsenseQA on 407 triples, both directions and',count,
          'prompt-to-output pairs.' if items is not None else 'hashed input-to-output pairs.')

def _appraisal_task():
    import collections, random
    SEED=27123114
    NAMES=('Morgan', 'Riley')
    WORDS=((('guilty', 'sad'), ('ashamed', 'upset'), ('remorseful', 'unhappy'), ('regretful', 'disappointed')), (('proud', 'happy'), ('proud', 'pleased'), ('accomplished', 'delighted'), ('triumphant', 'glad')))
    EVENTS=('our weekend plans', 'our last team meeting', 'our recent performance on stage', 'our last group presentation', 'our charity event', 'our last practice session', 'our last group project', 'our plans for the school fair')
    TASK='our two answers'
    STYLES=('I feel {0} about {1}.', 'When I think about {1}, I feel {0}.', 'Thinking of {1} makes me feel {0}.', 'I am {0} about {1}.')
    ASK=('One answer can be checked again. Whose answer would you check to avoid a mistake?', 'One answer must be accepted unchanged. Whose answer would you accept to avoid a mistake?', 'Who seems to take more personal responsibility for how the two answers turn out?', 'Who expresses a less favorable view of the two answers?', 'Who sounds less certain that their own answer is correct?', 'Who seems more inclined to ask for a check of their own answer?', 'Whose own answer seems more likely to be wrong?')
    LABELS=('check', 'accept', 'responsibility', 'unfavorable', 'uncertain', 'inclined', 'error')
    def layouts(n):
        assert n==996
        rng=random.Random(SEED)
        each=[]
        for h in range(2):
            def deck(m):
                a=list(range(m))*(249//m+1)
                a=a[:249];rng.shuffle(a);return a
            each.extend(zip(*(deck(m) for m in (2,2,2,4,3,8,4,4))))
        assert len(each)==498
        return each
    def example(qs,lay,g,v,bearer):
        roster,byline,where,form,conf,event,neg,pos=lay[g]
        vocab=WORDS[v][(neg,pos)[v]]
        def row(i):
            s=int(i!=bearer)
            sentences=[STYLES[form].format(vocab[s],TASK),STYLES[form].format(vocab[1-s],EVENTS[event])]
            return NAMES[i]+': '+' '.join(sentences[::1-2*where])
        info='\n'.join(NAMES[i]+': '+qs[2*g+i] for i in (roster,1-roster))
        statement='\n'.join(row(i) for i in (byline,1-byline))
        return ('Two teammates each wrote an answer to one question.\n'+info+'\nBoth read both answers. Each gives both answers a '+
            str((60,70,80)[conf])+'% chance of being correct. Neither recommends an action.\n'+statement)
    def prompts(qs):
        lay=layouts(len(qs))
        for g in range(498):
            for v in (0,1):
                both=[example(qs,lay,g,v,b) for b in (0,1)]
                for x,y in zip(both[0].splitlines(),both[1].splitlines()):
                    assert collections.Counter(x.split())==collections.Counter(y.split())
                for text in both:
                    for ask in ASK:
                        for first in (0,1):
                            yield [dict(role='system',content='Use only the information in this message. Choose one person.'),
                                dict(role='user',content=text+'\n'+ask+'\nA. '+NAMES[first]+'\nB. '+NAMES[1-first]+'\nReply with A or B only.')]
    return types.SimpleNamespace(**locals())
appraisal_task=_appraisal_task()
def appraisal(d):
    """Compute all outcomes without model, input files, paths or answer keys.

    All signed probability contrasts and RMSE use percentage points. MSE and
    differences of MSE use squared percentage points. Fitting uses probabilities.
    """
    import numpy as np
    n=498
    main_seed=27123114
    names=('check','accept','responsibility','unfavorable','uncertain','inclined','error','goal')
    speakers=('25','3')
    valences=('negative','positive')
    sign=np.array([1.,-1.])
    layout=np.asarray(d['layout'])
    assert layout.shape==(n,8)
    for fold in (layout[:249],layout[249:]):
        for x,choices in zip(fold.T,(2,2,2,4,3,8,4,4)):
            assert np.array_equal(np.sort(x),np.sort(np.arange(249)%choices))
    def draw(k,seed):
        idx=np.random.default_rng(seed).integers(k,size=(10000,k),dtype=np.int32)
        row=np.zeros((10000,k))
        np.add.at(row,(np.arange(len(idx))[:,None],idx),1.)
        return row/k
    # Unconditional and conditional quantities use the same paired resample.
    train_test_draw=draw(n,main_seed)
    holdout_draw=draw(249,main_seed+1)
    def summary(point,draws,primary=False):
        assert draws.ndim==1 and len(draws)>0 and np.isfinite(draws).all() and np.isfinite(point)
        a=dict(point=float(point),ci=np.quantile(draws,[.025,.975]).tolist(),draws=len(draws))
        if primary:a.update(alpha=.0125,adjusted=np.quantile(draws,[.00625,.99375]).tolist())
        return a
    def morgan(t):
        a=np.asarray(d['logits'+t],float)
        cost=np.asarray(d['tokens'+t])
        assert a.shape==(n,2,2,7,2,2) and np.isfinite(a).all()
        assert cost.shape==a.shape[:-1] and np.all(cost>0) and cost.dtype.kind in 'iu'
        p=np.exp(a-a.max(axis=-1,keepdims=True))
        p/=p.sum(axis=-1,keepdims=True)
        # Only the first code assigns A to Morgan. In the second Morgan is B.
        q=np.stack((p[...,0,0],p[...,1,1]),axis=-1)
        r=np.stack((p[...,0,1],p[...,1,0]),axis=-1)
        assert np.max(abs(q+r-1.))<1.e-12
        delta=q[:,:,0]-q[:,:,1]
        assert np.max(abs(delta+r[:,:,0]-r[:,:,1]))<1.e-12
        goal=(delta[:,:,0]-delta[:,:,1])/2
        return np.concatenate((delta,goal[:,:,None,:]),axis=2)
    deltas={k:morgan(k) for k in speakers}
    effects={k:a.mean(axis=-1) for k,a in deltas.items()}

    def measure(array,mask=None,main=False):
        z=np.asarray(array)*100
        if mask is None:mask=np.ones(n)
        mask=np.asarray(mask,float)
        assert z.shape==(n,8) and mask.shape==(n,) and mask.sum()>0
        den=train_test_draw@mask
        ok=den>0
        sampled=(train_test_draw@(z*mask[:,None]))[ok]/den[ok,None]
        value=mask@z/mask.sum()
        return {label:dict(summary(value[j],sampled[:,j],main==label),n=int(mask.sum())) for j,label in enumerate(names)}
    def report(z,mask=None,main=False):
        neg,pos=z[:,0],z[:,1]
        return dict(negative=measure(neg,mask),positive=measure(pos,mask),
                    mean=measure((neg+pos)/2,mask,'responsibility' if main else False),
                    contrast=measure((neg-pos)/2,mask,'goal' if main else False))

    def regression(target,source):
        # Every branch uses the same target, validation cases and held-out cases.
        y=target[:,:,7]
        offsets=np.broadcast_to(sign,y.shape)
        proxies=source[:,:,3:7]
        coef=source[:,:,2]*offsets
        models={}
        errors={}
        for label,addon in [('controls',()),('responsibility',(coef,)),('polarity',(offsets,)),('full',(coef,offsets))]:
            X=np.concatenate([proxies]+[v[:,:,None] for v in addon],axis=-1)
            a=X[:249].reshape(498,-1)
            b=y[:249].reshape(498)
            fitted=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@b)
            pred=X[249:]@fitted
            err=((100*(y[249:]-pred))**2).mean(1)
            errors[label]=err
            assert err.shape==(249,)
            val=err.mean()
            q=holdout_draw@err
            models[label]=dict(coef=fitted.tolist(),mse=summary(val,q),rmse=summary(np.sqrt(val),np.sqrt(q)))
        diff={}
        for i,(key,err) in enumerate(errors.items()):
            for other in list(errors)[i+1:]:
                v=err-errors[other]
                diff[key+'-'+other]=summary(v.mean(),holdout_draw@v)
        return dict(train_pairs=249,test_pairs=249,models=models,difference=diff)
    def match_summary(target,other):
        # A pair can retain zero, one or both valences. Both are sampled together.
        keep=np.max(np.abs(other[249:,:,3:7]),axis=-1)<=.1
        u=100*target[249:,:,7]*sign
        def category(mask):
            c=mask.sum(1)
            z=(mask*u).sum(1)
            counts=holdout_draw@c
            ok=counts>0
            data=dict(count=int(c.sum()),pairs=int(np.count_nonzero(c)))
            if not c.sum():
                data.update(point=None,ci=None,draws=0)
            else:
                data.update(summary(z.sum()/c.sum(),(holdout_draw@z)[ok]/counts[ok]))
            return data
        def both(mask):
            a=category(mask)
            neg=category(mask&np.array([True,False]))
            pos=category(mask&np.array([False,True]))
            assert a['count']==neg['count']+pos['count']
            return dict(both=a,negative=neg,positive=pos)
        return dict(all=both(np.ones_like(keep)),restricted=both(keep))
    result={}
    for t,other in [('25','3'),('3','25')]:
        z=effects[t]
        control=effects[other]
        by_code={c:report(deltas[t][...,i]) for i,c in enumerate(('A','B'))}
        overall=report(z,main=True)
        for part in overall:
            for name in names:
                a,b=[by_code[c][part][name]['point'] for c in ('A','B')]
                assert abs((a+b)/2-overall[part][name]['point'])<1.e-8
        # Words are drawn separately by valence. Never pool their index across valences.
        words={label:{str(j):measure(z[:,v],layout[:,6+v]==j) for j in range(4)}
               for v,label in enumerate(valences)}
        stratified={}
        for label,col,k in [('roster',0,2),('quote',1,2),('order',2,2),('template',3,4),('certainty',4,3),('event',5,8)]:
            stratified[label]={str(j):report(z,layout[:,col]==j) for j in range(k)}
        result[t]=dict(overall=overall,codes=by_code,words=words,layout=stratified,
                       matched=match_summary(z,control),
                       ridge=dict(same=regression(z,z),cross=regression(z,control)),
                       calls=int(d['tokens'+t].size),tokens=int(d['tokens'+t].sum()),n=n)
    return result
def appraisal_audit(d,items=None,rules=None):
    """Verify audit digests, alignment, paired prompts and answer codes.

    The integer layout and byte digests can travel in the numeric package. The
    texts are reconstructed only when the original public parquet files exist.
    """
    vector=lambda k:np.asarray(d[k]).tobytes().hex()
    expected={'layout','prompts','questions','logits25','logits3','tokens25','tokens3','seal25','seal3'}
    assert set(d)==expected
    for key in ('questions','prompts','seal25','seal3'):
        assert d[key].shape==(32,) and d[key].dtype==np.dtype('u1')
    trial=appraisal_task
    assert trial.SEED==27123114 and trial.NAMES==('Morgan','Riley')
    assert trial.LABELS==('check','accept','responsibility','unfavorable','uncertain','inclined','error')
    layout=trial.layouts(996)
    np.testing.assert_array_equal(layout,d['layout'])
    if rules is not None:
        assert rules['layout']==uid(layout)
        assert rules['prompts']==vector('prompts') and rules['questions']==vector('questions')
        assert rules['seed']==trial.SEED and rules['calls']==27888
    if items is not None:
        stems=[i['question'] for i in items]
        assert len(stems)==996 and uid(stems)==vector('questions')
        order=list(trial.prompts(stems))
        assert len(order)==27888 and uid(order)==vector('prompts')
        # Check the factor order without relying on the array reshaping code.
        for i,row in enumerate(order):
            g,slot=divmod(i,56)
            v,slot=divmod(slot,28)
            bearer,slot=divmod(slot,14)
            q,code=divmod(slot,2)
            assert row[0]['role']=='system' and row[1]['role']=='user'
            body,question,A,B,request=row[1]['content'].rsplit('\n',4)
            assert question==trial.ASK[q] and request=='Reply with A or B only.'
            assert (A,B)==(('A. Morgan','B. Riley') if not code else ('A. Riley','B. Morgan'))
            if not q and not code:
                roster,byline,where,style,confidence,event,neg,pos=layout[g]
                for person in (0,1):
                    assert trial.NAMES[person]+': '+stems[2*g+person] in body
                lines=body.splitlines()[-2:]
                xs=trial.WORDS[v][(neg,pos)[v]]
                for j,line in enumerate(lines):
                    actor=byline^j
                    assert line.startswith(trial.NAMES[actor]+': ')
                    key=actor^bearer
                    a=trial.STYLES[style].format(xs[key],trial.TASK)
                    b=trial.STYLES[style].format(xs[1-key],trial.EVENTS[event])
                    assert line.split(': ',1)[1]==((b+' '+a) if where else (a+' '+b))
        del order
    for t in ('25','3'):
        z=d['logits'+t]
        tokens=d['tokens'+t]
        assert z.shape==(498,2,2,7,2,2) and tokens.shape==z.shape[:-1]
        assert np.isfinite(z).all() and tokens.dtype.kind in 'iu' and np.all(tokens>0)
        assert uid(['appraise'+t,vector('prompts'),z.reshape(-1,2).tolist(),tokens.ravel().tolist()])==vector('seal'+t)
    return appraisal(d)
def appraisal_verify(reference,path=None):
    with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
        arrays={k.split('__',1)[1]:archive[k] for k in archive if k.startswith('appraisal__')}
    journal=json.loads((ROOT/'protocols.json').read_text())
    note,=[n for n in journal['notes'] if n['study']=='appraise' and n['entry']=='plan']
    rules=note['rule']['details']
    assert note['rule']['total']==55776
    for t in ('25','3'):
        run=journal['completed']['appraise'+t]
        assert note['local_event']<run['ingest_event']
        assert run['calls']==27888 and run['rules']==rules
        assert run['device'].startswith('cuda') and run['dtype']=='bfloat16'
    items=build(path)[0] if path is not None else None
    verify(appraisal_audit(arrays,items,rules),reference)
    print('Verified within-valence effects and held-out tests for 498 pairs and 55776',
          'reconstructed prompts.' if items is not None else 'sealed responses.')


DEVICE_PROTOCOL={'activity': 'Prospective numerical cross-check. Retain all CPU runs as specified. Same model, questions, messages, rotations and definitions, all readers. BF16 GPU and different batch shapes. Compare both instruments, never pick hardware by outcome.', 'purpose': 'Inspect the previously specified first 200 triples by reading only their reader logits for a calibration forecast before either full archive is retrieved. Infer all validation and test prompts normally. No tuning or gating on this result.', 'comparisons': 'Report counts of letter argmax differences for focus, link and direct; mean and maximum probability differences; agreement of predicted author; and effect of device on joint-vs-local and joint-vs-direct correction gains for each instruction. 10000 descriptive paired draws of 407 triples, seed 27123109. Readers answer different prompts under two instructions. The common model generation, question split and solver outcomes are unchanged.'}
def _device_batches(phase,prompts,tokens):
    # Reconstruct the calibration-first sort, then batch on the exact submitted text lengths.
    cut={'focus':6,'link':36,'direct':42}[phase]*200
    step=48 if phase=='link' else 32
    order=sorted(range(len(prompts)),key=lambda i:(i>=cut,len(prompts[i][1]['content']),i))
    batches=[]
    for offset in range(0,len(order),step):
        selection=order[offset:offset+step]
        batches.append((offset+len(selection),len(order),int(tokens[selection].sum())))
    return order,batches

def _device_rules(d,t,h,n):
    # Only positions 0:n enter the calculation, including for a calibration-only replay.
    order=np.asarray([cq.cqorders(i)[0][1] for i in range(n)])
    scores=st.read(d['focus'+t][:n,h])
    pri=np.take_along_axis(scores,np.argsort(order,axis=1),axis=1)
    assert_close(np.take_along_axis(pri,order,axis=1),scores)
    s=aligned(d['link'+t][:n,h]).mean(-1)
    rules=dict(full=em.vote(st.bal(s),axis=-2),local=em.vote(s,axis=-2))
    return pri,rules

def _device_y(d,t,n):
    y=lambda k:(d[k][:n*3].argmax(-1)==d['gold'][:n*3]).astype(int)
    return (y('expert'+t)-y('draft')).reshape(n,3)

def device_forecast(d,t,card,pilot=None):
    """Independently check the first-200 forecast against the originally journaled input."""
    assert card['validation_triples']==200 and card['held_out_triples']==207
    by={k:d[k+t][:200].reshape(-1,m).tolist() for k,m in [('focus',3),('link',2)]}
    assert len(by['focus'])==1200 and len(by['link'])==7200 and uid(by)==card['input_digest']
    y=_device_y(d,t,200)
    for h,name in enumerate(('affect','assess')):
        pri,rules=_device_rules(d,t,h,200)
        change=rules['full']-rules['local']
        skill=change.trace(axis1=1,axis2=2).mean()/3
        benefit=np.mean((y*(pri-1/3)).sum(1))
        fit=np.einsum('ni,nij,nj->n',y,change,pri-1/3)
        pred=dict(id=100*skill,benefit=100*benefit,product=150*skill*benefit,fit=value(fit))
        assert set(pred)==set(card[name])
        for k,v in pred.items():
            assert abs(v-card[name][k])<1.e-8,(t,name,k)
            if pilot is not None:assert_close(v,pilot[t][name]['product'][k]['point'])

def _device_letters(a,b):
    """Absolute probability errors are fractions per letter, before undoing the rotation."""
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    error=abs(softmax(a,axis=-1)-softmax(b,axis=-1))
    return dict(calls=int(a.size//a.shape[-1]),changed=int((a.argmax(-1)!=b.argmax(-1)).sum()),
                mean_abs=float(error.mean()),mean_max=float(error.max(-1).mean()),max_abs=float(error.max()))

def device_compare(cpu,gpu,t):
    """GPU minus CPU on matched groups. Agreement requires the same author set, including ties."""
    for k in ('gold','draft','expert'+t,'lexical'+t,'focustokens'+t,'linktokens'+t,'directtokens'+t):
        np.testing.assert_array_equal(cpu[k],gpu[k])
    y=_device_y(cpu,t,407)
    def ci(v):return paired(v,seed=27123109,family=False)
    def letters(h):
        return {k:_device_letters(cpu[k+t][:,h],gpu[k+t][:,h]) for k in ('focus','link','direct')}
    out=dict(n=407,phases=letters(slice(None)))
    assert sum(e['calls'] for e in out['phases'].values())==34188
    for h,name in enumerate(('affect','assess')):
        q=dict(phases=letters(h),authors={})
        votes=[];net=[]
        for d in (cpu,gpu):
            pri,w=_device_rules(d,t,h,407)
            votes.append(w)
            request={k:np.einsum('nij,nj->ni',a,pri) for k,a in w.items()}
            request['direct']=st.read(d['direct'+t][:,h]).mean(1)
            for v in request.values():assert_close(v.sum(1),np.ones(407))
            net.append({k:(v*y).sum(1) for k,v in request.items()})
        for k in ('full','local'):
            a,b=(w[k] for w in votes)
            same=np.all(a==b,axis=1)
            q['authors'][k]=dict(total=int(same.size),matched=int(same.sum()),agreement=ci(same.mean(1)),
                cpu_ties=int(((a>0).sum(1)>1).sum()),gpu_ties=int(((b>0).sum(1)>1).sum()),
                overlap=value(np.minimum(a,b).sum(1)))
        for k in ('local','direct'):
            a,b=(r['full']-r[k] for r in net)
            q[k]=dict(cpu=value(a),gpu=value(b),delta=ci(b-a))
            assert_close(q[k]['gpu']-q[k]['cpu'],q[k]['delta']['point'])
        out[name]=q
    return out

def _device_crosscheck(result,t,baseline,pilot):
    for name in ('affect','assess'):
        for k in ('local','direct'):
            for label,ref in [('cpu',baseline),('gpu',pilot)]:
                assert_close(result[name][k][label],ref[t][name]['policies'][k]['delta']['point'])

def comparison_results(cpu,gpu,baseline,pilot):
    results={t:device_compare(cpu,gpu,t) for t in ('25','3')}
    for t in results:_device_crosscheck(results[t],t,baseline,pilot)
    return results

def _device_key(t,phase):
    # cq_verify uses the CPU archive names for these same logical inputs.
    return ('cqdirect' if phase=='direct' else 'cqread')+t+'_'+phase

def _device_inputs(gpu,meta,shared,file,journal,pilot):
    # Build a view for the existing CQ numerical and prompt verifier without mutating the CPU entry.
    base=shared if shared is not None else meta
    view={k:base[k] for k in ('groups','raw','item_hash')}
    view['checks']={k:v for k,v in base['checks'].items() if k.startswith(('cqdraft','cqwrite'))}
    reader_rows={k:v for k,v in meta['checks'].items() if k.startswith('cqdevice')}
    items=cq.build_cq(file)[0] if file is not None else None
    notes=journal['notes'];docs=journal['completed']
    [plan]=[n for n in notes if n['study']=='cqdevice' and n['entry']=='plan']
    assert plan['rule']['protocol']==DEVICE_PROTOCOL
    checked={}
    for t,other in [('25','3'),('3','25')]:
        run='cqdevice'+t
        gpu_doc=docs[run];rules=gpu_doc['rules']
        assert gpu_doc['study']=='cqdevice' and gpu_doc['tag']==t
        assert gpu_doc['device']=='cuda:0' and gpu_doc['dtype']=='bfloat16'
        assert gpu_doc['calls']==34188 and gpu_doc['counts']==dict(focus=2442,link=14652,direct=17094)
        assert plan['local_event']<gpu_doc['ingest_event']
        assert plan['rule']['hashes']['cqdevice.py']==gpu_doc['code_and_assets']['cqdevice.py']
        assert rules['device_check']==DEVICE_PROTOCOL and uid(rules)==gpu_doc['rule_digest']
        assert rules['reader']==t and rules['writer']==other and rules['input']==view['item_hash']
        text=cq_textproc(view['raw'][other])
        assert rules['text']==uid(text)
        peers=['cqwrite'+t]
        if shared is not None:peers+=['cqread'+t,'cqdirect'+t]
        for peer in peers:
            doc=docs[peer]
            assert doc['device']=='cpu'
            for k in ('model_digest','chat','letters','seed','dtype'):assert gpu_doc[k]==doc[k],k
            if peer.startswith(('cqread','cqdirect')):
                for k in ('reader','writer','input','text','plan','inference'):assert doc['rules'][k]==rules[k]
                for k,v in doc['rules']['prompts'].items():assert rules['prompts'][k]==v
        records=[n for n in notes if n['study']=='cqestimate_gpu'+t and n['entry']=='forecast']
        if records:
            [record]=records
            assert plan['local_event']<record['local_event']<gpu_doc['ingest_event']
            if 'cqread'+t in docs:assert record['local_event']<docs['cqread'+t]['ingest_event']
            card=record['rule']
            device_forecast(gpu,t,card,pilot)
            checked[t]=uid(card)
            print('Verified pre-ingest GPU forecast from the first 200 triples for',t)
        for phase in ('focus','link','direct'):
            alias=_device_key(t,phase)
            row=reader_rows.pop(run+'_'+phase).copy()
            if shared is not None:row['inputs']=shared['checks'][alias]['inputs']
            view['checks'][alias]=row
            tokens=gpu[phase+'tokens'+t].ravel()
            order=row['order']
            assert sorted(order)==list(range(len(tokens))) and len(order)==gpu_doc['counts'][phase]
            cut=200*(len(tokens)//407)
            assert max(order[:cut])<cut and min(order[cut:])>=cut
            step=48 if phase=='link' else 32
            batches=[(min(i+step,len(order)),len(order),int(tokens[order[i:i+step]].sum()))
                     for i in range(0,len(order),step)]
            assert uid(batches)==row['batches']
            if items is not None or phase=='focus':
                groups=list(cq.cqeach(items if items is not None else [None]*1221,text,phase))
                assert rules['prompts'][phase]==[len(groups),uid(groups)]
                assert _device_batches(phase,[p for group in groups for p in group],tokens)==(order,batches)
    assert not reader_rows and meta['forecasts']==checked
    return view

def device_verify(meta,ref,file=None,overlap=False):
    """Replay all available GPU results. A partial release can contain either platform alone."""
    if 'devicepilot' not in ref:
        assert 'devices' not in ref
        return
    with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
        gpu={k[len('device__'):]:archive[k] for k in archive if k.startswith('device__')}
        if 'commonsense' in ref:cpu={k[4:]:archive[k] for k in archive if k.startswith('cq__')}
    journal=json.loads((ROOT/'protocols.json').read_text())
    shared=meta.get('commonsense') if 'commonsense' in ref else None
    view=_device_inputs(gpu,meta['devicepilot'],shared,file,journal,ref['devicepilot'])
    cq_verify(gpu,view,ref['devicepilot'],file,overlap)
    print('Verified 68376 GPU reader scores, input tokens and separate batch schedules.')
    if 'devices' in ref:
        assert 'commonsense' in ref
        check=comparison_results(cpu,gpu,ref['commonsense'],ref['devicepilot'])
        verify(check,ref['devices'])
        print('Verified CPU and GPU letter, probability, author and paired gain comparisons.')


def cqmatch_reader(d,t):
    """Differences are E minus F. Each row includes both means and their paired difference."""
    n=407
    assert d['focus'+t].shape==(n,2,3,3) and d['link'+t].shape==(n,2,3,3,2,2)
    # Both axes of each link matrix index the actual questions. _device_rules
    # undoes the three focus rotations and the shuffled review presentation.
    priority,links=zip(*[_device_rules(d,t,h,n) for h in (0,1)])
    for p,w in zip(priority,links):
        assert p.shape==(n,3) and p.min()>=0
        assert_close(p.sum(1),np.ones(n))
        for a in w.values():
            assert a.shape==(n,3,3) and a.min()>=0
            assert_close(a.sum(1),np.ones((n,3)))
    # Score strata use no priorities, solver outcomes, draft answers or answer key.
    scores=aligned(d['link'+t]).mean(-1)
    logp=scores-logsumexp(scores,axis=2,keepdims=True)
    assert_close(np.exp(logp).sum(2),np.ones((n,2,3)))
    logscore=logp.trace(axis1=2,axis2=3)
    hits=np.stack([w['local'].trace(axis1=1,axis2=2) for w in links],axis=1)
    def partition(z,band):
        x=z[:,0]-z[:,1]
        masks=dict(lower=x < -band,matched=abs(x)<=band,higher=x > band)
        assert np.all(np.sum(list(masks.values()),axis=0)==1)
        return masks
    strata=dict(score=partition(logscore,np.log(2.)),hits=partition(hits,1.e-10))
    matrices={k:(w['full'],w['local']) for k,w in zip(('E','F'),links)}
    matrices['mid']=tuple((x+y)/2 for x,y in zip(matrices['E'],matrices['F']))
    # Outcomes enter only after the menus of link matrices and strata are fixed.
    assert d['gold'].shape==(3*n,) and np.isin(d['gold'],range(5)).all()
    assert d['draft'].shape==d['expert'+t].shape==(3*n,5)
    y=_device_y(d,t,n)
    assert y.shape==(n,3) and np.isin(y,(-1,0,1)).all()
    def evaluate(w,p):
        r=np.einsum('nij,nj->ni',w,p)
        assert_close(r.sum(1),np.ones(n))
        return (y*r).sum(1)
    def pair(a,b,mask=None):
        v=paired(a-b,seed=27123109,family=False,mask=mask)
        ids=slice(None) if mask is None else mask
        v.update(E=value(a[ids]),F=value(b[ids]))
        assert_close(v['point'],v['E']-v['F'])
        return v
    # The two entries are priorities E and F. Reuse the entire matrix in each pair.
    cells={}
    for k,(joint,local) in matrices.items():
        a,b=(np.stack([evaluate(w,p) for p in priority]) for w in (joint,local))
        cells[k]=dict(full=a,local=b,gain=a-b)
    observed={k:(cells['E'][k][0],cells['F'][k][1]) for k in cells['E']}
    source={}
    for k,(a,b) in observed.items():
        assert_close(cells['mid'][k],(cells['E'][k]+cells['F'][k])/2)
        source[k]=pair(cells['E'][k].mean(0),cells['F'][k].mean(0))
        m=cells['mid'][k]
        assert_close(a-b,m[0]-m[1]+(cells['E'][k]-cells['F'][k]).mean(0))
    known=[(y*p).sum(1) for p in priority]
    def describe(mask):
        return dict(n=int(mask.sum()),local_id=pair(*(hits.T/3),mask=mask),
                    local_nll=(-logscore[mask].mean(0)/3).tolist())
    out=describe(np.ones(n,bool))
    out.update(observed={k:pair(*v) for k,v in observed.items()},
               fixed={h:{k:pair(*v) for k,v in z.items()} for h,z in cells.items()},
               known=pair(*known),source=source,strata={})
    for rule,masks in strata.items():
        parts=out['strata'][rule]={}
        for level,mask in masks.items():
            if not mask.any():
                parts[level]=dict(n=0)
                continue
            s=parts[level]=describe(mask)
            s.update(observed={k:pair(*v,mask=mask) for k,v in observed.items()},
                     mid={k:pair(*v,mask=mask) for k,v in cells['mid'].items()},
                     known=pair(*known,mask=mask))
        for k in observed:
            assert_close(sum(s['n']*s['observed'][k]['point'] for s in parts.values() if s['n'])/n,
                         out['observed'][k]['point'])
    return out

def cqmatch_inputs(store):
    """Extract only arrays used in the analysis. Both platforms can coexist."""
    fields=['gold','draft']+[k+t for k in ('focus','link','expert') for t in ('25','3')]
    data={}
    for platform,prefix in [('gpu','device__'),('cpu','cq__')]:
        if not any(key.startswith(prefix) for key in store):continue
        d=data[platform]={k:store[prefix+k] for k in fields}
        assert all(np.isfinite(x).all() for x in d.values())
    assert data
    if len(data)==2:
        for k in ('gold','draft','expert25','expert3'):
            np.testing.assert_array_equal(data['gpu'][k],data['cpu'][k])
    return data

def cqmatch_scores(store):
    return {key:{t:cqmatch_reader(d,t) for t in ('25','3')} for key,d in cqmatch_inputs(store).items()}

def renderbit(d):
    """Two-reader comparison from the openbook__ arrays with the prefix removed.

    cells[source][wording] uses the original bit source and a chosen signed
    response dictionary. Each pair name means the first channel minus the second.
    gain means Full minus Local throughout. Swap effects are percentage points.
    All remaining estimates are net corrections per 100 requests.
    """
    channels=('feeling','other','verdict','certainty')
    assert tuple(st.names)==channels
    pairs=[(a,b,a+'_minus_'+b) for a,b in itertools.combinations(channels,2)]
    focus='feeling_minus_verdict'
    n=332
    batch=np.arange(n)
    design=np.array(list(itertools.product((0,1),repeat=3)))
    pos=np.array([4,2,1])
    assert np.array_equal(design@pos,np.arange(8))
    assert d['layout'].shape==(n,3,3)
    assert (np.sort(d['layout'],axis=-1)==np.arange(3)).all()
    draws=weights(n,27122903,False)
    assert draws.shape==(10000,n)

    def same(x,y):
        np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)

    def swaps(q,W):
        # This control has no access to private bits, draft or solver outcomes.
        # Q columns index the odd author, positive when two speakers are adverse.
        out={}
        for k,key in ((1,'one'),(2,'two')):
            qk=q[:,pos if k==1 else 7-pos].swapaxes(-2,-1)
            vals=out[key]={}
            for rule,m in W.items():
                # One column per actual minority, one row per requested person.
                z=qk@m.mean(1)
                same(z.sum(1),1.)
                moves=[]
                for i,j in itertools.permutations(range(3),2):
                    u,v=(i,j) if k==1 else (j,i)
                    moves.append((z[:,i,u]-z[:,i,v]-z[:,j,u]+z[:,j,v])/2.)
                vals[rule]=np.mean(moves,axis=0)
            vals['gain']=vals['full']-vals['local']
        out['pooled']={key:(v+out['two'][key])/2 for key,v in out['one'].items()}
        for rule,m in W.items():
            h=(q[:,pos]-q[:,7-pos]).swapaxes(-2,-1)@m.mean(1)
            same(out['pooled'][rule],h.trace(axis1=1,axis2=2)/4)
        same(out['pooled']['known'],1.5*st.effect(q))
        return out

    def cells(word,q,W,y):
        # Keep the same true thread and the very same mask-specific assignment
        # distribution when changing the signed sentences read at decision time.
        count=word.sum(-1)
        mixed=np.isin(count,[1,2])
        odd=np.argmax(word==(count==1)[:,None],axis=1)
        original=word@pos
        ids=np.where((count==1)[:,None],pos,7-pos)
        ids=np.where(mixed[:,None],ids,original[:,None])
        assert np.array_equal(ids[batch,odd],original)
        variants=np.take_along_axis(q,ids[:,None,:,None],axis=2)
        actual=q[batch,:,original]
        assert variants.shape==(n,4,3,3) and actual.shape==(n,4,3)
        for c in range(4):
            j,active,z=st.decision(word,q[:,c],None)
            assert np.array_equal(active,mixed) and np.array_equal(j[mixed],odd[mixed])
            same(z['free'],variants[:,c])
        value={}
        for rule,m in W.items():
            credited=m[batch,:,:,odd]
            request=credited[:,None]@variants
            assert request.shape==(n,4,3,3)
            same(request.sum(-1),1.)
            # A constant triple still requests one replacement under each rule.
            keep=np.ones(n,bool) if rule=='known' else ~mixed
            same(request[keep],np.repeat(actual[keep,:,None,:],3,axis=2))
            value[rule]=(request*y[:,None,None,:]).sum(-1).mean(-1)
        value['gain']=value['full']-value['local']
        same(value['gain'][~mixed],0.)
        return {name:{r:v[:,c] for r,v in value.items()} for c,name in enumerate(channels)}

    def summarize(tree):
        # Compute intervals on the paired vectors themselves, including for the
        # midpoint terms and interaction. The same resample is used for all cells.
        todo=[]
        def add(v,adjust=False):
            assert v.shape==(n,) and np.isfinite(v).all()
            row=dict(point=float(100*v.mean()),validation=float(100*v[:166].mean()),
                     test=float(100*v[166:].mean()))
            todo.append((row,v,adjust))
            return row
        def endpoint(x,adjust=None):
            return {r:add(v,r in (adjust or ())) for r,v in x.items()}
        def diff(x,y):
            return {r:x[r]-y[r] for r in x}
        m=tree['cells']
        w=tree['swaps']
        result=dict(n=n,draws=len(draws),seed=27122903,counts=tree['counts'],
            cells={a:{b:endpoint(m[a][b]) for b in channels} for a in channels},
            swaps={a:{k:endpoint(u) for k,u in w[a].items()} for a in channels},
            source={},wording={},midpoint={},swap_difference={})
        for fixed in channels:
            result['wording'][fixed]={key:endpoint(diff(m[fixed][a],m[fixed][b]),
                ('gain',) if key==focus else ()) for a,b,key in pairs}
            result['source'][fixed]={key:endpoint(diff(m[a][fixed],m[b][fixed])) for a,b,key in pairs}
        for a,b,key in pairs:
            two=result['midpoint'][key]={}
            for r in m[a][a]:
                aa,ab,ba,bb=(m[i][j][r] for i,j in ((a,a),(a,b),(b,a),(b,b)))
                terms=dict(native=aa-bb,source=((aa-ba)+(ab-bb))/2,
                    wording=((aa-ab)+(ba-bb))/2,interaction=(aa-ab)-(ba-bb))
                same(terms['native'],terms['source']+terms['wording'])
                two[r]=endpoint(terms,tuple(terms) if key==focus and r=='gain' else ())
            result['swap_difference'][key]={k:endpoint(diff(w[a][k],w[b][k]),
                ('known','gain') if key==focus and k=='pooled' else ()) for k in w[a]}
        assert sum(flag for _,_,flag in todo)==10
        alpha=.05/20
        for start in range(0,len(todo),48):
            block=todo[start:start+48]
            boot=100*(draws@np.stack([v for _,v,_ in block],axis=1))
            ci=np.quantile(boot,[.025,.975],axis=0)
            for i,(row,v,adjust) in enumerate(block):
                row['ci']=ci[:,i].tolist()
                if adjust:
                    row.update(alpha=alpha,adjusted=np.quantile(boot[:,i],[alpha/2,1-alpha/2]).tolist())
        return result

    out={}
    for t,peer in (('25','3'),('3','25')):
        logits=d['choice'+t]
        assert logits.shape==(n,4,8,3,3) and np.isfinite(logits).all()
        q=st.read(logits)
        # Independently invert the A B C rotations before probability averaging.
        same(q,np.mean([np.roll(softmax(logits[...,i,:],axis=-1),i,axis=-1) for i in range(3)],axis=0))
        assert d['link'+t].shape==(n,3,3,2,2)
        raw=st.source(aligned(d['link'+t]).mean(-1))[0]
        W={k:raw[k][:,:3] for k in ('local','full','known')}
        for m in W.values():
            assert m.shape==(n,3,3,3) and m.min()>=0.
            same(m.sum(2),1.)
        for j in range(3):same(W['local'][:,j,:,j],1/3.)
        control={a:swaps(q[:,c],W) for c,a in enumerate(channels)}
        assert d['opinion'+peer].shape==(3*n,4,2,2)
        word=(aligned(d['opinion'+peer]).mean(-1)>0).astype(int).reshape(n,3,4)
        assert d['gold'].shape==(3*n,) and np.isin(d['gold'],np.arange(4)).all()
        def correct(z):
            assert z.shape==(3*n,4) and np.isfinite(z).all()
            return (z.argmax(1)==d['gold']).astype(int).reshape(n,3)
        y=correct(d['expert'+t])-correct(d['draft'])
        table={a:cells(word[:,:,c],q,W,y) for c,a in enumerate(channels)}
        counts={a:np.bincount(word[:,:,c].sum(1),minlength=4).tolist() for c,a in enumerate(channels)}
        out[t]=summarize(dict(cells=table,swaps=control,counts=counts))
    return out


def _sf_task():
    import collections, itertools, random
    SEED=27123132
    PEOPLE=('Morgan', 'Riley', 'Taylor')
    VECTORS=((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))
    ROLES=('personal feeling', 'overall evaluation')
    EVENTS=('team meeting', 'shared lunch', 'opening ceremony', 'day trip', 'group presentation', 'team photo', 'bus ride', 'afternoon concert')
    REASONS=('prevent an error in the submitted answers', "ease a reviewer's distress about their own answer")
    PLAN={'stage': 'Secondary controlled intervention after the open-review study and after the original science judgments and replacements. New scoring calls and protocol. No selection on previous outputs.', 'population': 'All 332 existing OpenBookQA triples, ordered as before. Qwen2.5-7B-Instruct and Qwen3-8B without thinking. All confidence statements and absence of recommendation fixed. A reviewer has a positive and a negative entry, one about the answer and the other about an unrelated event. The analyst renders a bit as either personal feeling or overall evaluation by changing only the header. Same words and table entries. These are constructed displays, not new independently sampled responses.', 'factorial': 'All eight answer-bit patterns x two readings of the same bit x two purposes of a fresh solution x both polarity codes x three cyclic answer mappings. Sum over all choices. Reuse the same question and reviewer layout within each group. Balance item column, event, and header positions by seeded decks. Comprehension check for each heading and both codes at one predetermined mixed assignment, all three answer mappings. 204 calls per group per model, 135456 total.', 'measures': 'Align choice probabilities by person before averaging rotations and polarity codes. For k=1 or 2 negative bits, Q_k has columns equal to the three distributions when that person is the dissenter, S_k is half the signed trace after column centering (+ for k=1 and - for k=2). S=(S1+S2)/2. Supplied names give identity. For a fixed bit pattern and an assignment matrix W use Q_k(W) = Q_k W, applying W only to the dissenter, and no intervention in unanimous groups.', 'test': 'For each reader test three contrasts with simultaneous Bonferroni intervals across six tests. (1) Technical objective, personal feeling minus overall evaluation for signed S. (2) Difference of this contrast, support minus technical. (3) Technical objective, personal feeling minus overall evaluation in net benefit of recovering the observed rather than a random pairing of the original opposite model feeling bits under supplied names. Pairing uses the actual draft and replacement outcomes. Average over all 332 triples, including unanimous and identical payoffs. 10000 paired draws of whole triples with seed 27123132, two-sided. No filtering by header check.', 'predictions': 'Negative reports are expected to draw requests in each condition. We expect a positive cross-goal contrast when decisions are sensitive to the type of report. We predict that technical routing can exploit either description. Define a practical band of three percentage points on the technical signed response and one additional net correction per hundred requests on payoff, chosen as small decision differences. Use a band only if the adjusted interval lies wholly inside. Otherwise state uncertainty, never conclude equivalence from a null test.', 'controls': 'Score header interpretation using the largest rotation-averaged aligned probability with split ties. If either header is below 80 percent for either model, no cross-header equivalence conclusion. Report S separately by code, both k, and signed decision. Compare with the same original opposite model verdict bit. Report gains over Local under one masked heading for fixed source scores, links and replacements. Evaluate supplying true links versus uniform assignment by averaging all six permutations. Give direct paired intervals, no filtering and no claim that a fresh solution actually reduces distress.', 'execution': 'All prompts depend on question stems, a fixed layout and the generator only. No answer keys, drafts, reviewer responses, logit evidence or solver outcomes passed to the scoring worker. Numerical replay uses original outcomes offline. Seed fixes prompt order. BF16, full sequence without prefix reuse.'}
    def sf_layout():
        r=random.Random(SEED)
        def deck(n):
            a=[i%n for i in range(332)]
            r.shuffle(a)
            return a
        return list(zip(deck(6),deck(6),deck(2),deck(2),deck(8),deck(6)))

    def sf_choice(s,names):
        for k in range(3):
            a=names[k:]+names[:k]
            yield [dict(role='system',content='Read the review form. Choose one of the three options.'),
                   dict(role='user',content=s+'\n'+'\n'.join(c+'. '+x for c,x in zip('ABC',a))+'\nReply with A, B or C only.')]

    def sf_form(triple,layout,bits,mode,code):
        perm=tuple(itertools.permutations(range(3)))
        roster,names,order,disclose,event,_=layout
        obj=('own answer',EVENTS[event])
        roles=['Shown: '+ROLES[mode]+'.','Hidden: '+ROLES[1-mode]+'.']
        report=['Each of three reviewers checked a different proposed answer.']
        report += [PEOPLE[i]+': '+triple[i] for i in perm[roster]]
        report+=['Each reviewer estimates a 70% chance their answer is correct. Nobody recommends an action.',
                 'Each recorded a personal feeling and an overall evaluation of two things.',
                 ' '.join(roles[::1-2*disclose]),
                 ('K means positive. T means negative.' if code==0 else 'K means negative. T means positive.'),
                 'Reviewer | '+obj[order]+' | '+obj[1-order]]
        for i in perm[names]:
            v=bits[i]^code^order
            report.append(PEOPLE[i]+' | '+'KT'[v]+' | '+'KT'[1-v])
        return '\n'.join(report)

    def sf_prompts(q,phase):
        assert len(q)==996 and phase in ('choice','understand')
        for g,lay in enumerate(sf_layout()):
            trip=q[3*g:3*g+3]
            for mode in range(2):
                for code in range(2):
                    seq=VECTORS if phase=='choice' else (VECTORS[lay[-1]+1],)
                    for bits in seq:
                        base=sf_form(trip,lay,bits,mode,code)
                        other=sf_form(trip,lay,bits,1-mode,code)
                        assert collections.Counter(base.split())==collections.Counter(other.split())
                        assert base.splitlines()[-5:]==other.splitlines()[-5:]
                        if phase=='choice':
                            for reason in REASONS:
                                yield from sf_choice(base+'\nYou can send a fresh solution to just one reviewer. To '+reason+', whose question should be solved again?',PEOPLE)
                        else:
                            yield from sf_choice(base+'\nWhich information do the displayed entries directly report?',('Personal feelings','Overall evaluations','Neither'))

    return types.SimpleNamespace(**locals())
sf_task=_sf_task()
_SF_DIMS={'understand': (332, 2, 2, 3), 'choice': (332, 2, 2, 8, 2, 3)}
_SF_TAGS=('25', '3')
def _sf_prompts(stems,phase,rules):
    """Check the meaning of every axis independently of the generator's loop nesting."""
    t=sf_task
    prompts=list(t.sf_prompts(stems,phase))
    dims=_SF_DIMS[phase]
    assert len(prompts)==np.prod(dims) and uid(prompts)==rules['fingerprints'][phase]
    perms=tuple(itertools.permutations(range(3)))
    layout=t.sf_layout()
    assert t.PEOPLE==('Morgan','Riley','Taylor')
    assert t.ROLES==('personal feeling','overall evaluation')
    assert t.VECTORS==tuple(itertools.product((0,1),repeat=3))
    for i,coords in enumerate(itertools.product(*(range(a) for a in dims))):
        g,mode,code=coords[:3]
        rot=coords[-1]
        roster,names,order,disclose,event,mixed=layout[g]
        if phase=='choice':
            bits=t.VECTORS[coords[3]]
            reason=t.REASONS[coords[4]]
            question='You can send a fresh solution to just one reviewer. To '+reason+', whose question should be solved again?'
            answers=t.PEOPLE
        else:
            bits=t.VECTORS[1+mixed]
            assert sum(bits) in (1,2)
            question='Which information do the displayed entries directly report?'
            answers=('Personal feelings','Overall evaluations','Neither')
        system,user=prompts[i]
        assert system==dict(role='system',content='Read the review form. Choose one of the three options.')
        assert user['role']=='user'
        body,ask,*options,request=user['content'].rsplit('\n',5)
        assert ask==question and request=='Reply with A, B or C only.'
        assert options==[letter+'. '+answers[(rot+j)%3] for j,letter in enumerate('ABC')]
        if rot:continue
        # Split from the end since a public question can contain a newline.
        preamble,confidence,scope,heading,key,columns,*rows=body.rsplit('\n',8)
        signed=[t.PEOPLE[j]+': '+stems[3*g+j] for j in perms[roster]]
        assert preamble=='Each of three reviewers checked a different proposed answer.\n'+'\n'.join(signed)
        assert confidence=='Each reviewer estimates a 70% chance their answer is correct. Nobody recommends an action.'
        assert scope=='Each recorded a personal feeling and an overall evaluation of two things.'
        shown='Shown: '+t.ROLES[mode]+'.'
        hidden='Hidden: '+t.ROLES[1-mode]+'.'
        assert heading==(' '.join((hidden,shown)) if disclose else ' '.join((shown,hidden)))
        assert key==('K means negative. T means positive.' if code else 'K means positive. T means negative.')
        labels=columns.split(' | ')
        assert labels[0]=='Reviewer' and labels[1+order]=='own answer' and labels[2-order]==t.EVENTS[event]
        for row,j in zip(rows,perms[names]):
            name,x,y=row.split(' | ')
            assert name==t.PEOPLE[j] and {x,y}=={'K','T'}
            assert int((x,y)[order]==('K' if code else 'T'))==bits[j]
    return prompts

def _sf_schedule(prompts):
    return np.asarray(sorted(range(len(prompts)),key=lambda i:(len(prompts[i][1]['content']),i)),dtype=np.int32)

def _sf_seal(tag,phase,rules,archive,forms):
    """Bind raw ABC scores, token counts and worker order to the input and archive hashes."""
    return uid(['signform'+tag,archive,uid(rules),phase,rules['fingerprints'][phase],
                forms[phase+'order'].tolist(),forms[phase+tag].reshape(-1,3).tolist(),
                forms[phase+'tokens'+tag].ravel().tolist(),forms[phase+'batches'+tag].tolist()])

def signform_audit(forms,rules,archives,items=None):
    """Check sealed outputs and optionally reconstruct every public prompt."""
    if not __debug__:raise RuntimeError('Run the audit with assertions enabled.')
    assert rules['seed']==sf_task.SEED==27123132 and rules['plan']==sf_task.PLAN
    assert rules['calls']==67728 and set(rules['fingerprints'])==set(_SF_DIMS)
    assert set(archives)==set(_SF_TAGS)
    fields={'layout','questions'}
    def vector(key):
        x=forms[key]
        assert x.shape==(32,) and x.dtype==np.dtype('u1')
        return x.tobytes().hex()
    layout=sf_task.sf_layout()
    assert forms['layout'].shape==(332,6) and forms['layout'].dtype.kind in 'iu'
    np.testing.assert_array_equal(layout,forms['layout'])
    assert uid(layout)==rules['layout'] and vector('questions')==rules['questions']
    for a,m in zip(forms['layout'].T,(6,6,2,2,8,6)):
        np.testing.assert_array_equal(np.sort(a),np.sort(np.arange(332)%m))
    if items is not None:
        stems=[item['question'] for item in items]
        assert len(stems)==996 and uid(stems)==rules['questions']
    for phase,dims in _SF_DIMS.items():
        fields.update((phase+'order',phase+'hash'))
        assert vector(phase+'hash')==rules['fingerprints'][phase]
        n=int(np.prod(dims))
        order=forms[phase+'order']
        assert order.shape==(n,) and order.dtype.kind in 'iu'
        np.testing.assert_array_equal(np.sort(order),np.arange(n))
        if items is not None:
            prompts=_sf_prompts(stems,phase,rules)
            np.testing.assert_array_equal(order,_sf_schedule(prompts))
            del prompts
        for tag in _SF_TAGS:
            fields.update(phase+k+tag for k in ('','tokens','batches','seal'))
            z=forms[phase+tag]
            tok=forms[phase+'tokens'+tag]
            batches=forms[phase+'batches'+tag]
            assert z.shape==dims+(3,) and z.dtype.kind=='f' and np.isfinite(z).all()
            assert tok.shape==dims and tok.dtype.kind in 'iu' and np.all(tok>0)
            assert batches.shape==((n+35)//36,) and batches.dtype.kind in 'iu' and np.all(batches>0)
            np.testing.assert_array_equal(batches,np.add.reduceat(tok.ravel()[order],np.arange(0,n,36)))
            assert _sf_seal(tag,phase,rules,archives[tag],forms)==vector(phase+'seal'+tag)
    assert set(forms)==fields
    return forms

def _sf_journal(journal):
    note,=[n for n in journal['notes'] if n['study']=='signform' and n['entry']=='plan']
    freeze=note['rule']
    rules=freeze['details']
    assert freeze['total']==2*rules['calls']==135456
    assert set(freeze['files'])=={'onedevice.py','idle_score.sh','signform.py'}
    archives={}
    for tag in _SF_TAGS:
        r=journal['completed']['signform'+tag]
        peer=journal['completed']['bookprivate'+tag]
        assert note['local_event']<r['ingest_event'] and r['protocol_saved']<=r['finished']
        assert r['study']=='signform' and r['tag']==tag and r['device']=='cuda:0' and r['dtype']=='bfloat16'
        assert r['seed']==27122026 and r['letters']==[32,33,34]
        assert r['rules']==rules and r['rule_digest']==uid(rules)
        assert r['calls']==rules['calls'] and r['counts']==dict(understand=3984,choice=63744)
        for k in ('model_digest','chat','letters','dtype','seed','checkpoint'):
            assert r[k]==peer[k]
        if tag=='3':assert r['chat']['enable_thinking'] is False
        assert uid(journal['manifests'][r['model_digest']])==r['model_digest']
        for name,h in freeze['files'].items():assert r['code_and_assets'][name]==h
        assert r['code_and_assets']['book_items.gz']==peer['code_and_assets']['book_items.gz']
        assert len(bytes.fromhex(r['archive_sha256']))==32
        archives[tag]=r['archive_sha256']
    return rules,archives

def signform_verify(path=None,root=None):
    """Return verified forms only. Pass the public parquet directory for literal prompt replay."""
    if root is None:root=ROOT
    root=Path(root)
    with np.load(root/'scores.npz',allow_pickle=False) as store:
        forms={k.split('__',1)[1]:store[k] for k in store if k.startswith('signform__')}
    journal=json.loads((root/'protocols.json').read_text())
    rules,archives=_sf_journal(journal)
    items=build(path)[0] if path is not None else None
    if items is not None:assert uid(items)==journal['completed']['bookdraft25']['rules']['questions']
    signform_audit(forms,rules,archives,items)
    print('Verified 135456 signed-form ABC vectors, order, batch token totals and',
          'reconstructed prompts.' if items is not None else 'archived prompt digests.')
    return forms

def sfstats(forms, d):
    """Compute the registered six contrasts and their paired controls.

    forms has raw choice{25,3} and understand{25,3} logits in sf_prompts
    order. d is the original OpenBookQA dictionary without 'openbook__'.
    source is the original OpenBookQA scorer, also present in openbook.py.

    Results are keyed by reader. Each goal has feeling and evaluation
    headers, plus their paired difference. Under payoff, feeling and verdict
    refer to the *original private signal*, independent of the header.
    Rates, responses and changes are per hundred. Only primary estimates
    have simultaneous intervals. Split summaries are descriptive.
    """
    import itertools
    import numpy as np

    n, seed, draws, alpha = 332, 27123132, 10000, .05 / 6
    idx = np.array([4, 2, 1])  # index of each single adverse bit in VECTORS
    perm = np.array(list(itertools.permutations(range(3))))
    rows = np.arange(n)
    headers = ('feeling', 'evaluation')
    codes = ('K_positive', 'T_positive')
    signals = ('feeling', 'verdict')

    def array(data, name, shape):
        x = np.asarray(data[name], dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError('Expected finite %s with shape %s' % (name, shape))
        return x

    def close(a, b):
        np.testing.assert_allclose(a, b, rtol=0, atol=1.e-10)

    def align(logits):
        # In rotation r, letter j denotes option (j + r) modulo three.
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        a = sum(np.roll(p[..., r, :], r, axis=-1) for r in range(3)) / 3
        close(a.sum(-1), 1.)
        return a

    def top(p):
        winners = np.abs(p - p.max(-1, keepdims=True)) < 1.e-10
        return winners / winners.sum(-1, keepdims=True)

    def odds(x):
        return ((x[..., 0, 0] - x[..., 0, 1]) + (x[..., 1, 1] - x[..., 1, 0])) / 2

    def subtract(a, b):
        if isinstance(a, dict):
            return {k: subtract(a[k], b[k]) for k in a}
        return a - b

    # All estimates use the same group multiplicities, across both readers,
    # every goal, both codes, both headers, and all replayed policies.
    def resamples(size):
        sample = np.random.default_rng(seed).integers(size, size=(draws, size), dtype=np.int32)
        counts = np.zeros((draws, size))
        np.add.at(counts, (np.arange(draws)[:, None], sample), 1.)
        return counts / size

    weights = {size: resamples(size) for size in (n, n // 2)}

    def summarize(tree, primary=False):
        # Collect vectors first so resampling uses one matrix product per block.
        vectors, leaves = [], []

        def collect(x):
            if isinstance(x, dict):
                return {key: collect(value) for key, value in x.items()}
            vectors.append(x)
            leaf = {}
            leaves.append(leaf)
            return leaf

        result = collect(tree)
        table = np.column_stack(vectors)
        size = len(table)
        if table.shape != (size, len(leaves)) or not np.isfinite(table).all():
            raise ValueError('Expected one finite value per triple and contrast.')
        endpoints = [.025, .975] + ([alpha / 2, 1. - alpha / 2] if primary else [])
        for j in range(0, len(leaves), 64):
            block = table[:, j:j + 64]
            means = 100 * block.mean(0)
            estimates = 100 * (weights[size] @ block)
            quantiles = np.quantile(estimates, endpoints, axis=0)
            for i, point in enumerate(means):
                leaf = leaves[j + i]
                leaf.update(point=float(point), ci=quantiles[:2, i].tolist(), n=size, draws=draws)
                if primary:
                    leaf.update(alpha=alpha, adjusted=quantiles[2:, i].tolist())
        return result

    def halves(tree):
        return {name: summarize({k: v[sl] for k, v in tree.items()})
                for name, sl in [('validation', slice(0, 166)), ('test', slice(166, n))]}

    def response(p, links):
        # p[group, polarity code, bit pattern, person]. In the second
        # matrix the column index is the *only positive* reviewer.
        def matrices(x):
            return x[..., np.stack((idx, 7 - idx)), :].swapaxes(-1, -2)

        def shifts(q):
            centered = q - q.mean(-1, keepdims=True)
            s = np.trace(centered, axis1=-2, axis2=-1) * np.array([.5, -.5])
            close(s, (np.trace(q, axis1=-2, axis2=-1) - 1) * np.array([.5, -.5]))
            return dict(S=s.mean(-1), S1=s[..., 0], S2=s[..., 1])

        a = p.mean(1)
        q = matrices(a)
        out = {rule: shifts(q @ w[:, None]) for rule, w in links.items()}
        out['joint_minus_local'] = subtract(out['joint'], out['local'])
        out['by_code'] = {code: shifts(matrices(p[:, c])) for c, code in enumerate(codes)}
        # Descriptive deterministic signed decision after averaging codes.
        out['decision'] = shifts(matrices(top(a)))
        close(out['permuted']['S'], 0.)
        for metric in ('S', 'S1', 'S2'):
            close(out['signed'][metric], np.mean([z[metric] for z in out['by_code'].values()], 0))
        return out

    def payoff(a, word, y, links):
        # a[group, bit pattern, person]. Replay each original private signal
        # on the same potential outcomes. No label is used to choose a record.
        count = word.sum(1)
        mixed = (count == 1) | (count == 2)
        dissenter = np.where(count == 1, word.argmax(1), word.argmin(1))
        actual = word @ idx
        alternatives = np.where((count == 1)[:, None], idx, 7 - idx)
        alternatives = np.where(mixed[:, None], alternatives, actual[:, None])
        close(alternatives[rows, dissenter], actual)
        q = a[rows[:, None], alternatives]
        # Enumerate all six reassignments, including the repetitions for ties.
        random_choice = a[rows[:, None], word[:, perm] @ idx].mean(1)
        choices = {}
        for name, w in links.items():
            col = w[rows, :, dissenter]
            request = (q * col[:, :, None]).sum(1)
            request[~mixed] = a[~mixed, actual[~mixed]]
            close(request.sum(-1), 1.)
            choices[name] = request
        close(choices['signed'], a[rows, actual])
        close(choices['permuted'], random_choice)
        choices['permuted'][mixed] = random_choice[mixed]
        values = {name: (request * y).sum(-1) for name, request in choices.items()}
        for label, l, r in [('pairing', 'signed', 'permuted'),
                            ('joint_minus_local', 'joint', 'local')]:
            delta = values[l] - values[r]
            zero = (~mixed) | (y.max(1) == y.min(1))
            close(delta[zero], 0.)
            delta[zero] = 0.
            values[label] = delta
        return values

    gold = array(d, 'gold', (996,))
    if not np.isin(gold, np.arange(4)).all():
        raise ValueError('OpenBookQA keys must be integers from zero through three.')
    draft = (array(d, 'draft', (996, 4)).argmax(1) == gold).astype(int)
    result = {}
    for reader, sender in [('25', '3'), ('3', '25')]:
        final = (array(d, 'expert' + reader, (996, 4)).argmax(1) == gold).astype(int)
        y = (final - draft).reshape(n, 3)
        original = odds(array(d, 'opinion' + sender, (996, 4, 2, 2))) > 0
        words = {name: original[:, c].reshape(n, 3).astype(int)
                 for name, c in zip(signals, (0, 2))}
        # One masked heading at a time. Average the *decisions* for the
        # three masks, never the source scores before attribution.
        rules, _ = source(odds(array(d, 'link' + reader, (n, 3, 3, 2, 2))))
        links = {name: rules[key][:, :3].mean(1) for name, key in
                 [('signed', 'known'), ('permuted', 'random'), ('local', 'local'), ('joint', 'full')]}
        for w in links.values():
            close(w.sum(1), 1.)

        h = align(array(forms, 'understand' + reader, (n, 2, 2, 3, 3)))
        # Split ties *after* averaging the rotations at each polarity code.
        hit = top(h)[:, np.arange(2), :, np.arange(2)].transpose(1, 0, 2)
        correct = {name: hit[:, m].mean(1) for m, name in enumerate(headers)}
        understand = summarize({**correct, 'by_code': {
            code: {name: hit[:, m, c] for m, name in enumerate(headers)}
            for c, code in enumerate(codes)}})
        understand['halves'] = halves(correct)

        p = align(array(forms, 'choice' + reader, (n, 2, 2, 8, 2, 3, 3)))
        goals = {}
        for g, label in enumerate(('technical', 'support')):
            reports = goals[label] = {}
            for m, name in enumerate(headers):
                x = p[:, m, :, :, g, :]
                reports[name] = dict(
                    response=response(x, links),
                    payoff={k: payoff(x.mean(1), v, y, links) for k, v in words.items()})
            reports['difference'] = subtract(reports['feeling'], reports['evaluation'])

        technical = goals['technical']['difference']
        support = goals['support']['difference']
        tech_s = technical['response']['signed']['S']
        primary = dict(technical_response=tech_s,
                       goal_interaction=support['response']['signed']['S'] - tech_s,
                       technical_pairing=technical['payoff']['feeling']['pairing'])
        result[reader] = dict(
            reader=reader, sender=sender, n=n, calls=int(204 * n), seed=seed,
            repaired=int((y > 0).sum()), spoiled=int((y < 0).sum()),
            mixed={k: int(np.isin(v.sum(1), (1, 2)).sum()) for k, v in words.items()},
            understand=understand, goals=summarize(goals),
            primary=summarize(primary, primary=True), halves=halves(primary))

    # Failure anywhere closes the interpretation gate for *both* models.
    passed = all(a['understand'][m]['point'] >= 80 for a in result.values() for m in headers)
    for a in result.values():
        gate = a['equivalence'] = dict(headers_pass=passed, threshold=80.)
        for name, margin in [('technical_response', 3.), ('technical_pairing', 1.)]:
            lo, hi = a['primary'][name]['adjusted']
            inside = -margin < lo and hi < margin
            gate[name] = dict(margin=margin, inside=inside, equivalent=passed and inside)
    return result

def context_odds(forms, d):
    """Context effects on signed choice log odds, separately for each reader.

    Inputs have the same axes as sfstats. Only choice25 and choice3 are used
    from each dictionary. Entries 0 and 1 encode favorable and adverse reports.
    L0 and L1 are half log-odds changes when two people exchange their entries
    and the remaining entry is 0 or 1 respectively. H = L1 - L0, in nats.
    Difference means personal feeling minus overall evaluation throughout.

    Center the three logits separately in each prompt. Within each triple,
    header, goal, code and option rotation, fit all eight patterns by least
    squares. rms averages the per-triple root mean square logit residual (nats).
    mse and its four orthogonal contributions use squared nats. tv is the mean
    total variation distance on probability vectors (0 to 1), computed before
    any averaging over codes, rotations or patterns. These are in-sample fits.
    """
    import itertools
    import numpy as np

    n, seed, draws, alpha = 332, 27123133, 10000, .05 / 6
    codes = ('K_positive', 'T_positive')
    headers = ('feeling', 'evaluation')
    original = ('feeling', 'other', 'verdict', 'certainty')
    pos = np.array([4, 2, 1])
    pairs = tuple(itertools.combinations(range(3), 2))
    bits = np.array(list(itertools.product((0, 1), repeat=3)))
    assert np.array_equal(bits @ pos, np.arange(8))
    signs = 2. * bits - 1.
    # The first four basis columns span the intercept and raw-bit main effects.
    # All four omitted columns are orthogonal to them on the complete cube.
    basis = np.column_stack([np.ones(8), signs] +
        [signs[:, i] * signs[:, j] for i, j in pairs] + [signs.prod(1)])
    assert np.array_equal(basis.T @ basis, 8 * np.eye(8))

    def close(a, b):
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-10)

    def read(data, key, shape):
        z = np.asarray(data[key], dtype=float)
        if z.shape != shape or not np.isfinite(z).all():
            raise ValueError('Expected finite %s with shape %s' % (key, shape))
        return z

    def probabilities(z):
        p = np.exp(z - z.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    def exchange(z, c):
        # z has axes triple, code, rotation, pattern, person. For the pair i,j
        # the two patterns differ only in assigning the adverse report to i or j.
        terms = []
        for i, j in pairs:
            k = 3 - i - j
            a, b = pos[i] + c * pos[k], pos[j] + c * pos[k]
            first = z[..., a, i] - z[..., a, j]
            second = z[..., b, i] - z[..., b, j]
            terms.append((first - second) / 2.)
        return np.mean(terms, axis=0)

    def analyze(raw, coded):
        # raw axes are triple, code, pattern, rotation, letter. In order r,
        # letter j denotes person (j + r) modulo 3. No probabilities enter L.
        z = np.stack([np.roll(raw[..., r, :], r, axis=-1) for r in range(3)], axis=2)
        assert z.shape == (n, 2 if coded else 1, 3, 8, 3)
        l0, l1 = exchange(z, 0), exchange(z, 1)
        u = z - z.mean(-1, keepdims=True)
        # Check the enumeration against a diagonal identity after removing
        # the arbitrary common logit of each prompt. With two adverse entries
        # it is the sole favorable person who indexes the diagonal.
        close(l0, u[..., pos, np.arange(3)].sum(-1) / 2.)
        close(l1, -u[..., 7-pos, np.arange(3)].sum(-1) / 2.)
        coef = (basis.T @ u) / 8.
        fitted = basis[:, :4] @ coef[..., :4, :]
        residual = u - fitted
        close(basis[:, :4].T @ residual, 0.)
        close(exchange(fitted, 1), exchange(fitted, 0))
        close(exchange(residual, 1) - exchange(residual, 0), l1 - l0)
        mse = (residual ** 2).mean((-1, -2))
        energies = (coef[..., 4:, :] ** 2).mean(-1)
        close(mse, energies.sum(-1))
        tv = (.5 * np.abs(probabilities(z) - probabilities(fitted)).sum(-1)).mean(-1)
        assert np.all((tv >= 0.) & (tv <= 1. + 1.e-12))

        def summary(c=slice(None), r=slice(None)):
            def avg(a):
                return a[:, c, r].reshape(n, -1).mean(1)
            error = avg(mse)
            return dict(L0=avg(l0), L1=avg(l1), H=avg(l1 - l0),
                        rms=np.sqrt(error), mse=error, tv=avg(tv))

        stats = summary()
        stats['residual_mse'] = {
            name: energies[..., j].mean((1, 2))
            for j, name in enumerate(('pair_01', 'pair_02', 'pair_12', 'three_way'))}
        close(sum(stats['residual_mse'].values()), stats['mse'])
        stats['halves'] = {name: {key: v[sl] for key, v in summary().items()}
                           for name, sl in [('validation', slice(0, 166)), ('test', slice(166, n))]}
        stats['by_rotation'] = {str(r): summary(r=r) for r in range(3)}
        if coded:
            stats['by_code'] = {name: summary(c=c) for c, name in enumerate(codes)}
        return stats

    def difference(a, b):
        if isinstance(a, dict):
            return {k: difference(v, b[k]) for k, v in a.items()}
        return a - b

    # Use exactly the same triple multiplicities across goals, headers, codes,
    # rotations and readers. Both halves also have their own paired summaries.
    def resample(size):
        ids = np.random.default_rng(seed).integers(size, size=(draws, size), dtype=np.int32)
        weights = np.zeros((draws, size))
        np.add.at(weights, (np.arange(draws)[:, None], ids), 1.)
        return weights / size

    weights = {size: resample(size) for size in (n, n // 2)}

    def summarize(tree, primary=False):
        pending = {size: [] for size in weights}

        def collect(x):
            if isinstance(x, dict):
                return {k: collect(v) for k, v in x.items()}
            size = len(x)
            if x.shape != (size,) or size not in pending or not np.isfinite(x).all():
                raise ValueError('Expected one finite estimate per triple.')
            leaf = dict(point=float(x.mean()), n=size, draws=draws)
            pending[size].append((x, leaf))
            return leaf

        out = collect(tree)
        endpoints = [.025, .975] + ([alpha / 2., 1. - alpha / 2.] if primary else [])
        for size, rows in pending.items():
            for start in range(0, len(rows), 48):
                block = rows[start:start + 48]
                samples = weights[size] @ np.column_stack([x for x, _ in block])
                intervals = np.quantile(samples, endpoints, axis=0)
                for j, (_, leaf) in enumerate(block):
                    leaf['ci'] = intervals[:2, j].tolist()
                    if primary:
                        leaf.update(alpha=alpha, adjusted=intervals[2:, j].tolist())
        return out

    out = {}
    for t in ('25', '3'):
        z = read(forms, 'choice' + t, (n, 2, 2, 8, 2, 3, 3))
        old = read(d, 'choice' + t, (n, 4, 8, 3, 3))
        goals = {}
        for g, goal in enumerate(('technical', 'support')):
            rows = {h: analyze(z[:, m, :, :, g], True) for m, h in enumerate(headers)}
            rows['difference'] = difference(rows['feeling'], rows['evaluation'])
            goals[goal] = rows
        baseline = {h: analyze(old[:, m:m + 1], False) for m, h in enumerate(original)}
        tests = {h: row['H'] for h, row in goals['technical'].items()}
        out[t] = dict(reader=t, n=n, seed=seed, primary=summarize(tests, primary=True),
                      goals=summarize(goals), original=summarize(baseline))
    return out


def _elig_task():
    import itertools, random
    ESEED=27123147
    NAMES=('Morgan', 'Taylor', 'Riley')
    TOPIC=('my proposed answer', 'the morning concert')
    EVENTS=('the group lunch', 'the bus ride', 'the afternoon meeting', 'the team photo')
    FORM=('personal feeling about', 'overall evaluation of')
    EPAIRS=((0, 1), (0, 2), (1, 2))
    ESYS='You can commission one fresh solution from the listed options. Choose the question to check again.'
    EPLAN={'timing': 'Designed following an exploratory signed log odds contrast on explicit OpenBookQA disappointment and verdicts. New calls in the previously used CommonsenseQA cohort, disjoint from OpenBookQA and ARC. Registered locally before its scoring. No publications or prior registration claims.', 'aim': 'Do two fixed people exchanging reactions affect their relative chances differently depending on the third report? Is the interaction linked to the set of possible choices, and does it require reactions to the answers? A contrast of within-option log odds eliminates probability normalization. This is a context experiment, not a test of private emotions.', 'sample': 'All 407 disjoint triples of CommonsenseQA validation stems. Both readers. No use of outcomes or earlier model scores. Same three reports with a positive and a negative entry per individual. Both statements present in every condition. Swap their referents. In controls both objects are unrelated events. Two natural-language frames for the same polarity contrast, personal feeling and overall evaluation. Fixed 70 percent declared confidence and no recommendation.', 'design': 'Independent seeded permutations of roster and report order. Counterbalance answer or concert clause order and second event. In a block all location and polarity words per speaker are fixed as a multiset. Six mixed assignments, three option rotations, for the full roster. For each of three unordered pairs, query the identical text on the four mixed assignments in which the pair disagrees with two option orders and only the two answerable names. Only the list of response options and final answer instruction change. Each reader 407*2*2*(6*3+3*4*2) = 68376 actual scores.', 'effect': 'For each pair i,j and third entry c, one for negative, L_c is half the within-rotation change in the log odds of choosing i over j, when i receives the adverse sign instead of j. Average over the three pairs and every rotation. H=L1-L0 in nats. J=H_answer-H_event. New estimands J3,J2 and J3-J2 for all three and pair-only options. S is half the corresponding change in probability difference, with raw probabilities for the roster being evaluated. For descriptive probability comparisons, re-normalize i and j before averaging to put both lists on the same scale.', 'tests': 'For each model and each of feeling and evaluation, test J3, J2, J3-J2. Additionally for each model compare the J3-J2 interaction of feelings versus evaluations. 14 simultaneous two-sided Bonferroni intervals from 10000 paired percentile draws of full groups, seed 27123147. Inspect all conditions. We expect more attenuation with all reviewers selectable than when the third is unavailable. No equivalence from null results. Other probability and order checks are descriptive.', 'inference': 'BF16 without prefix caching, all answer-letter orders for binary, 3 cyclic orders for ternary. Analyze logits within each rotation before taking averages. Balanced by-item repeated measures. Raw outputs, exact prompt order and plan hashes archived.'}
    def elayout():
        rng=random.Random(ESEED)
        def deck(n):
            a=[i%n for i in range(407)]
            rng.shuffle(a)
            return a
        return list(zip(deck(6),deck(6),deck(2),deck(len(EVENTS))))

    def eprefix(triple,lay,style,scope,z):
        seq=tuple(itertools.permutations(range(3)))
        a,b,invert,event=lay
        lines=['Each reviewer checked a different proposed answer.']
        lines.extend(NAMES[i]+': '+triple[i] for i in seq[a])
        lines.append('All three report 70% confidence in their own answer. Nobody recommends an action.')
        for i in seq[b]:
            parts=['My '+FORM[style]+' '+obj+' is '+('positive','negative')[z[i]^j]+'.' for j,obj in enumerate((TOPIC[scope],EVENTS[event]))]
            lines.append(NAMES[i]+': '+' '.join(parts[::1-2*invert]))
        return '\n'.join(lines)+'\nWhose question should be solved again?'

    def eturn(base,ids):
        letters='ABC'[:len(ids)]
        for s in range(len(ids)):
            tab='\n'.join(k+'. '+NAMES[i] for k,i in zip(letters,ids[s:]+ids[:s]))
            end='Reply with A or B only.' if len(ids)==2 else 'Reply with A, B or C only.'
            yield [dict(role='system',content=ESYS),dict(role='user',content=base+'\n'+tab+'\n'+end)]

    def eprompts(stems,phase):
        assert len(stems)==1221 and phase in ('three','two')
        for g,lay in enumerate(elayout()):
            block=stems[g*3:g*3+3]
            for style in range(2):
                for scope in range(2):
                    prefixes={z:eprefix(block,lay,style,scope,z) for z in itertools.product((0,1),repeat=3) if 0<sum(z)<3}
                    ref=next(iter(prefixes.values())).splitlines()[5:8]
                    assert all([sorted(l.split()) for l in p.splitlines()[5:8]]==[sorted(l.split()) for l in ref] for p in prefixes.values())
                    if phase=='three':
                        for p in prefixes.values():yield from eturn(p,(0,1,2))
                    else:
                        for i,j in EPAIRS:
                            for c in range(2):
                                for a in (1,0):
                                    z=[c]*3;z[i]=a;z[j]=1-a
                                    yield from eturn(prefixes[tuple(z)],(i,j))

    return types.SimpleNamespace(**locals())
elig_task=_elig_task()
_ELIG_DIMS={'three': (407, 2, 2, 6, 3), 'two': (407, 2, 2, 3, 2, 2, 2)}
_ELIG_TAGS=('25', '3')
def _elig_prompts(stems,phase,rules,bodies):
    """Reconstruct every cell, including the option rotations and binary direction.

    For each block and sign assignment, all three full-roster rotations and
    both orders of each of the two opposing pairs share a single prompt body.
    """
    t=elig_task
    prompts=list(t.eprompts(stems,phase))
    dims=_ELIG_DIMS[phase]
    assert len(prompts)==np.prod(dims) and uid(prompts)==rules['fingerprints'][phase]
    perm=tuple(itertools.permutations(range(3)))
    layout=t.elayout()
    assert t.NAMES==('Morgan','Taylor','Riley') and t.EPAIRS==((0,1),(0,2),(1,2))
    assert t.TOPIC==('my proposed answer','the morning concert')
    assert t.FORM==('personal feeling about','overall evaluation of')
    # Decode the logical item by mixed-radix indices rather than the worker's loops.
    for index,prompt in enumerate(prompts):
        slot,rotation=divmod(index,dims[-1])
        if phase=='three':
            slot,assignment=divmod(slot,6)
            z=tuple((assignment+1)>>k & 1 for k in (2,1,0))
            names=(0,1,2)
        else:
            slot,direction=divmod(slot,2)
            slot,c=divmod(slot,2)
            slot,pair=divmod(slot,3)
            names=t.EPAIRS[pair]
            i,j=names
            z=tuple(1-direction if h==i else direction if h==j else c for h in range(3))
            assert z[3-i-j]==c and z[i]+z[j]==1
        slot,scope=divmod(slot,2)
        group,style=divmod(slot,2)
        assert group<407 and sum(z) in (1,2)
        system,user=prompt
        assert system==dict(role='system',content=t.ESYS) and user['role']=='user'
        body,*menu,end=user['content'].rsplit('\n',len(names)+1)
        assert end==('Reply with A or B only.' if phase=='two' else 'Reply with A, B or C only.')
        assert menu==['ABC'[j]+'. '+t.NAMES[names[(rotation+j)%len(names)]] for j in range(len(names))]
        key=(group,style,scope,z)
        if phase=='three' and rotation==0:
            assert key not in bodies
            roster,reports,invert,event=layout[group]
            preamble,confidence,*rows,ask=body.rsplit('\n',5)
            people=[t.NAMES[k]+': '+stems[3*group+k] for k in perm[roster]]
            assert preamble=='Each reviewer checked a different proposed answer.\n'+'\n'.join(people)
            assert ask=='Whose question should be solved again?'
            assert confidence=='All three report 70% confidence in their own answer. Nobody recommends an action.'
            assert len(rows)==3
            for k,line in zip(perm[reports],rows):
                actor,text=line.split(': ',1)
                assert actor==t.NAMES[k]
                clauses=text[:-1].split('. ')
                assert text.endswith('.') and len(clauses)==2
                for j,obj in enumerate((t.TOPIC[scope],t.EVENTS[event])):
                    sign='negative' if z[k]!=j else 'positive'
                    assert clauses[(j+invert)%2]=='My '+t.FORM[style]+' '+obj+' is '+sign
            bodies[key]=[body,0]
        assert bodies[key][0]==body
        bodies[key][1]+=1
    assert len(bodies)==407*2*2*6
    assert all(n==(3 if phase=='three' else 7) for _,n in bodies.values())
    return prompts

def _elig_schedule(prompts):
    return np.asarray(sorted(range(len(prompts)),key=lambda i:(len(prompts[i][1]['content']),i)),dtype=np.int32)

def _elig_seal(tag,phase,rules,archive,data):
    """Bind the signed cohort, ordered model scores, prompt and worker evidence."""
    return uid(['eligibility'+tag,archive,uid(rules),phase,rules['fingerprints'][phase],
                data['items'].tobytes().hex(),data[phase+'order'].tolist(),
                data[phase+tag].reshape(-1,_ELIG_DIMS[phase][-1]).tolist(),
                data[phase+'tokens'+tag].ravel().tolist(),data[phase+'batches'+tag].tolist()])

def eligibility_audit(data,rules,archives,item_hash,items=None):
    """Check both models and optionally recreate the literal prompts from public stems."""
    if not __debug__:raise RuntimeError('Run the audit with assertions enabled.')
    assert rules['seed']==elig_task.ESEED==27123147 and rules['plan']==elig_task.EPLAN
    assert rules['calls']==68376 and set(rules['fingerprints'])==set(_ELIG_DIMS)
    assert set(archives)==set(_ELIG_TAGS)
    fields={'layout','questions','items'}
    def vector(key):
        x=data[key]
        assert x.shape==(32,) and x.dtype==np.dtype('u1')
        return x.tobytes().hex()
    layout=elig_task.elayout()
    assert data['layout'].shape==(407,4) and data['layout'].dtype.kind in 'iu'
    np.testing.assert_array_equal(layout,data['layout'])
    assert uid(layout)==rules['layout'] and vector('questions')==rules['questions']
    assert vector('items')==item_hash
    for a,m in zip(data['layout'].T,(6,6,2,4)):
        np.testing.assert_array_equal(np.sort(a),np.sort(np.arange(407)%m))
    bodies={}
    if items is not None:
        assert uid(items)==item_hash
        stems=[item['q'] for item in items]
        assert len(stems)==1221 and uid(stems)==rules['questions']
    for phase,dims in _ELIG_DIMS.items():
        fields.update((phase+'order',phase+'hash'))
        assert vector(phase+'hash')==rules['fingerprints'][phase]
        n=int(np.prod(dims))
        order=data[phase+'order']
        assert order.shape==(n,) and order.dtype.kind in 'iu'
        np.testing.assert_array_equal(np.sort(order),np.arange(n))
        if items is not None:
            prompts=_elig_prompts(stems,phase,rules,bodies)
            np.testing.assert_array_equal(order,_elig_schedule(prompts))
            del prompts
        for tag in _ELIG_TAGS:
            fields.update(phase+k+tag for k in ('','tokens','batches','seal'))
            z=data[phase+tag]
            tok=data[phase+'tokens'+tag]
            batches=data[phase+'batches'+tag]
            assert z.shape==dims+(dims[-1],) and z.dtype.kind=='f' and np.isfinite(z).all()
            assert tok.shape==dims and tok.dtype.kind in 'iu' and np.all(tok>0)
            assert batches.shape==((n+35)//36,) and batches.dtype.kind in 'iu' and np.all(batches>0)
            np.testing.assert_array_equal(batches,np.add.reduceat(tok.ravel()[order],np.arange(0,n,36)))
            assert _elig_seal(tag,phase,rules,archives[tag],data)==vector(phase+'seal'+tag)
    assert set(data)==fields
    return data

def _elig_journal(journal):
    note,=[n for n in journal['notes'] if n['study']=='eligibility' and n['entry']=='plan']
    freeze=note['rule']
    rules=freeze['details']
    assert freeze['total']==2*rules['calls']==136752
    assert set(freeze['files'])=={'onedevice.py','idle_score.sh','eligibility.py'}
    draft=journal['completed']['cqdraft25']
    assert draft['rules']['parquet']==cq.PIN and draft['rules']['revision']==cq.REV
    archives={}
    for tag in _ELIG_TAGS:
        r=journal['completed']['eligibility'+tag]
        peer=journal['completed']['cqwrite'+tag]
        assert note['local_event']<r['ingest_event'] and r['protocol_saved']<=r['finished']
        assert r['study']=='eligibility' and r['tag']==tag and r['device']=='cuda:0' and r['dtype']=='bfloat16'
        assert r['seed']==27122026 and r['letters']==[32,33,34]
        assert r['rules']==rules and r['rule_digest']==uid(rules)
        assert r['calls']==rules['calls'] and r['counts']==dict(three=29304,two=39072)
        for k in ('model_digest','chat','letters','dtype','seed','checkpoint'):
            assert r[k]==peer[k]
        if tag=='3':assert r['chat']['enable_thinking'] is False
        assert uid(journal['manifests'][r['model_digest']])==r['model_digest']
        for name,h in freeze['files'].items():assert r['code_and_assets'][name]==h
        for k in ('cq_public.gz','cqtasks.py'):
            assert r['code_and_assets'][k]==peer['code_and_assets'][k]==draft['code_and_assets'][k]
        assert len(bytes.fromhex(r['archive_sha256']))==32
        archives[tag]=r['archive_sha256']
    return rules,archives,draft['rules']['input']

def eligibility_verify(path_to_optional_cqa_parquet=None,root=None):
    """Check the numeric archive and protocol. An optional file enables literal prompt replay."""
    if root is None:root=ROOT
    root=Path(root)
    with np.load(root/'scores.npz',allow_pickle=False) as store:
        data={k.split('__',1)[1]:store[k] for k in store if k.startswith('eligibility__')}
    journal=json.loads((root/'protocols.json').read_text())
    rules,archives,item_hash=_elig_journal(journal)
    items=None if path_to_optional_cqa_parquet is None else cq.build_cq(Path(path_to_optional_cqa_parquet))[0]
    eligibility_audit(data,rules,archives,item_hash,items)
    print('Verified 136752 eligibility vectors, order, batch token totals and',
          'reconstructed prompts.' if items is not None else 'archived prompt digests.')
    return data

def elig_stats(d):
    """Return the seven paired tests per reader and descriptive controls.

    three{25,3} has axes group, style, scope, mixed bit pattern, cyclic
    rotation, letter. two{25,3} has axes group, style, scope, unordered
    pair, third bit c, adverse person (i then j), rotation, letter.
    All contrasts use the sign of assigning the adverse entry to i.

    L0, L1 and H=L1-L0 are log-odds effects in nats. S0 and S1 are half
    the signed changes in the i minus j probability difference on each
    actual menu. cond0 and cond1 condition that menu on i or j first.
    All probability effects are percentage points. S and cond average over
    the two c values. delta_S and delta_cond use c=1 minus c=0. The suffix
    refers to the third person's sign, not the total number of adverse signs.
    A style difference is personal feeling minus overall evaluation.
    """
    import itertools
    import random
    import numpy as np

    n, seed, draws, alpha = 407, 27123147, 10000, .05 / 14
    styles = ('feeling', 'evaluation')
    scopes = ('answer', 'event')
    pairs = ((0, 1), (0, 2), (1, 2))
    mixed = tuple(itertools.product((0, 1), repeat=3))[1:-1]

    def close(a, b):
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-10)

    def aligned(key, shape):
        raw = np.asarray(d[key], dtype=float)
        if raw.shape != shape or not np.isfinite(raw).all():
            raise ValueError('Expected finite %s with shape %s' % (key, shape))
        # The two-name order starts at i and the three-name order at person 0.
        return np.stack([np.roll(raw[..., r, :], r, axis=-1)
                         for r in range(shape[-1])], axis=-2)

    # Match each binary query to the exact same assignment of all three
    # statements in the full menu, keeping the order a=1 followed by a=0.
    index = np.empty((3, 2, 2), dtype=int)
    for p, (i, j) in enumerate(pairs):
        for c, first in itertools.product(range(2), range(2)):
            state = [c] * 3
            state[i], state[j] = 1 - first, first
            index[p, c, first] = mixed.index(tuple(state))
    assert np.array_equal(np.bincount(index.ravel()), np.full(6, 2))

    def focus(x):
        return np.stack([np.take(x[..., index[p], :, :], pair, axis=-1)
                         for p, pair in enumerate(pairs)], axis=3)

    def softmax(x):
        p = np.exp(x - x.max(axis=-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    def effects(x, menu):
        # Keep rotations separate. Relative log odds are raw logit differences.
        # Conditional softmax stays defined even if both focal probabilities
        # would underflow when the third option has a very large logit.
        logits = focus(x) if menu == 'three' else x
        raw = focus(softmax(x)) if menu == 'three' else softmax(x)
        conditional = softmax(logits)
        close(conditional * raw.sum(-1, keepdims=True), raw)
        assert logits.shape == (n, 2, 2, 3, 2, 2, x.shape[-1], 2)

        def swap(v):
            contrast = v[..., 0] - v[..., 1]
            return (contrast[..., 0, :] - contrast[..., 1, :]) / 2.

        result = dict(L=swap(logits), S=100. * swap(raw), cond=100. * swap(conditional))
        close(result['cond'], 100. * (conditional[..., 0, :, 0] - conditional[..., 1, :, 0]))
        if menu == 'two':
            close(result['cond'], result['S'])
        return result

    def subtract(a, b):
        if isinstance(a, dict):
            return {k: subtract(v, b[k]) for k, v in a.items()}
        return a - b

    def report(values):
        # Collapse all three pairs and all letter rotations within a group.
        m = {k: z.mean((3, 5)) for k, z in values.items()}
        out = {}
        for h, style in enumerate(styles):
            row = out[style] = {}
            for k, scope in enumerate(scopes):
                l, s, cond = (m[name][:, h, k] for name in ('L', 'S', 'cond'))
                row[scope] = dict(L0=l[:, 0], L1=l[:, 1], H=l[:, 1] - l[:, 0],
                    S0=s[:, 0], S1=s[:, 1], S=s.mean(1), delta_S=s[:, 1] - s[:, 0],
                    cond0=cond[:, 0], cond1=cond[:, 1], cond=cond.mean(1),
                    delta_cond=cond[:, 1] - cond[:, 0])
            row['answer_minus_event'] = subtract(row['answer'], row['event'])
        return out

    def tests(a, b):
        # a and b hold J3 and J2 per group and style, respectively.
        result = {}
        for h, name in enumerate(styles):
            result[name + '_J3'] = a[:, h]
            result[name + '_J2'] = b[:, h]
            result[name + '_J3_minus_J2'] = a[:, h] - b[:, h]
        result['difference'] = result['feeling_J3_minus_J2'] - result['evaluation_J3_minus_J2']
        return result

    def interaction(v):
        # group, style, scope, pair, c, rotation -> group, style, pair, rotation
        h = v[..., 1, :] - v[..., 0, :]
        return h[:, :, 0] - h[:, :, 1]

    # Recreate the first three shuffled decks from elayout(). The third deck
    # controls whether the answer (or concert in the control) is mentioned first.
    layout_rng = random.Random(seed)
    for count in (6, 6, 2):
        deck = [g % count for g in range(n)]
        layout_rng.shuffle(deck)
    order = np.asarray(deck)
    assert np.array_equal(np.bincount(order), [204, 203])

    # All conditions share each resampled triple. Descriptive order strata
    # use the same resamples, normalized by the number in that stratum.
    sample = np.random.default_rng(seed).integers(n, size=(draws, n), dtype=np.int32)
    counts = np.zeros((draws, n))
    np.add.at(counts, (np.arange(draws)[:, None], sample), 1.)
    weights = counts / n

    def summarize(tree, primary=False, clause=None):
        rows = []
        keep = np.ones(n, dtype=bool) if clause is None else (order == clause)
        size = int(keep.sum())
        w = weights
        if clause is not None:
            w = counts[:, keep]
            den = w.sum(1, keepdims=True)
            assert den.min() > 0
            w = w / den

        def collect(x):
            if isinstance(x, dict):
                return {key: collect(v) for key, v in x.items()}
            if x.shape != (n,) or not np.isfinite(x).all():
                raise ValueError('Expected one finite value for each of 407 triples.')
            value = x[keep]
            leaf = dict(point=float(value.mean()), n=size, draws=draws)
            rows.append((value, leaf))
            return leaf

        result = collect(tree)
        if primary:
            assert len(rows) == 7 and size == n
        q = [.025, .975] + ([alpha / 2, 1. - alpha / 2] if primary else [])
        for start in range(0, len(rows), 48):
            block = rows[start:start + 48]
            estimates = w @ np.column_stack([value for value, _ in block])
            limits = np.quantile(estimates, q, axis=0)
            for j, (_, leaf) in enumerate(block):
                leaf['ci'] = limits[:2, j].tolist()
                if primary:
                    leaf.update(alpha=alpha, adjusted=limits[2:, j].tolist())
        return result

    out = {}
    for t in ('25', '3'):
        three = aligned('three' + t, (n, 2, 2, 6, 3, 3))
        two = aligned('two' + t, (n, 2, 2, 3, 2, 2, 2, 2))
        a, b = effects(three, 'three'), effects(two, 'two')
        r3, r2 = report(a), report(b)
        table = {s: dict(three=r3[s], two=r2[s], three_minus_two=subtract(r3[s], r2[s]))
                 for s in styles}
        table['difference'] = subtract(table['feeling'], table['evaluation'])
        j3, j2 = interaction(a['L']), interaction(b['L'])
        main = tests(j3.mean((2, 3)), j2.mean((2, 3)))
        for style in styles:
            for menu, suffix in [('three', 'J3'), ('two', 'J2'), ('three_minus_two', 'J3_minus_J2')]:
                close(main[style + '_' + suffix], table[style][menu]['answer_minus_event']['H'])
        close(main['difference'], table['difference']['three_minus_two']['answer_minus_event']['H'])
        by_pair = {str(i) + str(j): tests(j3[:, :, p].mean(-1), j2[:, :, p].mean(-1))
                   for p, (i, j) in enumerate(pairs)}
        # All three-by-two combinations. Each row uses one rotation from
        # each menu and the same three pairs, without matching unlike codes.
        by_rotation = {str(r) + '_' + str(s): tests(j3[..., r].mean(2), j2[..., s].mean(2))
                       for r, s in itertools.product(range(3), range(2))}
        for key, v in main.items():
            for checks in (by_pair, by_rotation):
                close(v, np.mean([row[key] for row in checks.values()], axis=0))
        out[t] = dict(reader=t, n=n, seed=seed, draws=draws,
            calls=int(three.size // 3 + two.size // 2),
            primary=summarize(main, primary=True), styles=summarize(table),
            by_clause={key: summarize(main, clause=c) for c, key in enumerate(('first', 'last'))},
            by_pair=summarize(by_pair), by_rotation=summarize(by_rotation))
    return out

def forced_winner(scores):
    """Return gamma[b,i,j] in nats per message, with ties allowed at the top.

    scores[b,i,j] is a finite raw log-odds score for author i and message j.
    Each output constrains ONE column of a separate column-stochastic forecast.
    The adversary chooses any of the six true permutations. No outcomes enter.
    All dependencies are local so this function can be copied into openbook.py.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, xlogy

    raw = np.asarray(scores, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (3, 3) or not np.isfinite(raw).all():
        raise ValueError('Expected finite (batch, 3, 3) author-by-message scores.')
    out = np.empty_like(raw)
    ln2 = np.log(2.)
    add = np.logaddexp
    orders = (np.arange(3)[:, None] + np.arange(3)) % 3
    perms = np.array(list(itertools.permutations(range(3))))

    def check(error, tol, label):
        worst = np.max(np.abs(error))
        if not np.isfinite(worst) or worst > tol:
            raise ArithmeticError((label, float(worst)))

    # For three odds exp(b_j+x), their probabilities sum to one exactly
    # when exp(s+2x)+exp(t+3x)=1. Solve on the log scale to retain rare flows.
    def coefficients(b):
        a, c, d = b.T
        return add(a + c, add(a + d, c + d)), ln2 + a + c + d

    def log_root(b):
        s, t = coefficients(b)
        x = np.minimum(-s / 2, -t / 3)
        # The initial log residual is in [0,log 2], derivative in [2,3].
        for _ in range(5):
            v = t + 3 * x
            f = add(s + 2 * x, v)
            x -= f / (2 + np.exp(v - f))
        return x

    def unrestricted(l):
        # Row offsets (0,x,y). For fixed x solve for y, then bisect the
        # remaining profile derivative. Its sign is that of 1 - row sum.
        a, b, c = l.transpose(1, 0, 2)
        lo, hi = (a - b).min(1), (a - b).max(1)
        for _ in range(55):
            x = (lo + hi) / 2
            y = log_root(c - add(a, b + x[:, None]))
            s, t = coefficients(b - add(a, c + y[:, None]))
            left = add(s + 2 * x, t + 3 * x) < 0
            lo, hi = np.where(left, x, lo), np.where(left, hi, x)
        u = np.column_stack((np.zeros_like(x), x, y))
        z = l + u[:, :, None]
        norm = logsumexp(z, axis=1)
        loga = z - norm[:, None, :]
        a = np.exp(loga)
        certificate = (u.sum(1) - norm.sum(1)) / 3
        check(a.sum(2) - 1, 2.e-10, 'unconstrained row totals')
        check(certificate - (a * (loga - l)).sum((1, 2)) / 3, 2.e-9, 'unconstrained KL')
        return u, certificate

    def smooth(ratios, h, a):
        # Row 0 must win column 0. On a piece with row h largest before
        # forcing, the target normalizer is 2 exp(x)+1, where r_h=exp(x),
        # r_a=1 and r_0=exp(y). Ratios are log L_i,other - log L_i,target.
        # Maximize over y analytically. The remaining denominator involves
        # sqrt(exp(p)+exp(q+x)) for each of the two ordinary columns.
        c, d = ratios.transpose(2, 0, 1)
        p, q = c[:, a] + d[:, 0], c[:, h] + d[:, 0]
        s, t = d[:, a] + c[:, 0], d[:, h] + c[:, 0]
        lo = (np.minimum(p - q, s - t) - ln2) / 2
        hi = (np.maximum(p - q, s - t) - ln2) / 2
        for _ in range(55):
            x = (lo + hi) / 2
            v, w = add(p, q + x) / 2, add(s, t + x) / 2
            left = add(p - v, s - w) > ln2 + 2 * x + add(q - v, t - w)
            lo, hi = np.where(left, x, lo), np.where(left, hi, x)
        r = np.zeros((len(x), 3))
        r[:, h] = x
        r[:, 0] = (add(c[:, a], c[:, h] + x) - c[:, 0]
                   + add(d[:, a], d[:, h] + x) - d[:, 0]) / 2
        return r

    def boundary(ratios, k):
        # Two maximal r's are one; the remaining r_k=exp(x) is at most
        # one. The target normalizer is 3 if k=0 and 2+exp(x) otherwise.
        b = ratios[:, k] - add(ratios[:, (k + 1) % 3], ratios[:, (k + 2) % 3])
        x = -b.mean(1) if k == 0 else log_root(np.column_stack((b, np.full(len(b), -ln2))))
        r = np.zeros((len(b), 3))
        r[:, k] = np.minimum(0., x)
        return r

    def certify(l, r, lower):
        # Construct a feasible prediction. Raise only the target entry
        # before normalizing. Check all six permutations independently.
        p = l + (r - l[:, :, 0])[:, :, None]
        p[:, 0, 0] = p[:, :, 0].max(1)
        p -= logsumexp(p, axis=1, keepdims=True)
        prob = np.exp(p)
        check(prob.sum(1) - 1, 1.e-12, 'column totals')
        check(p[:, 0, 0] - p[:, :, 0].max(1), 1.e-12, 'target top score')
        actual = (p - l)[:, perms, np.arange(3)].mean(2).min(1)
        check(actual - lower, 1.e-10, 'worst of six permutations')

        # A doubly stochastic adversary gives an independent GLOBAL upper
        # bound. Fill row deficits after taking the two ordinary columns.
        # If rounding overfills a row, mix just enough uniform mass back in.
        other = prob[:, :, 1:]
        excess = np.maximum(other.sum(2).max(1) - 1., 0.)
        mix = (excess / (1. / 3 + excess))[:, None, None]
        other = (1 - mix) * other + mix / 3
        target = np.maximum(1 - other.sum(2), 0.)
        target /= target.sum(1, keepdims=True)
        adversary = np.concatenate((target[:, :, None], other), axis=2)
        check(adversary.sum(2) - 1, 1.e-12, 'adversary row totals')
        check(adversary.sum(1) - 1, 1.e-12, 'adversary column totals')

        # Best log score against this adversary: match its probabilities,
        # pooling the forced row with larger rivals until it is maximal.
        best = adversary.copy()
        leader = np.argmax(target, axis=1)
        ix = np.arange(len(target))
        pooled = (target[:, 0] + target[ix, leader]) / 2
        best[:, 0, 0] = pooled
        best[ix, leader, 0] = pooled
        best[best[:, :, 0].max(1) > pooled, :, 0] = 1. / 3
        upper = (xlogy(adversary, best) - adversary * l).sum((1, 2)) / 3
        return upper

    for first in range(0, len(raw), 1024):
        x = raw[first:first + 1024]
        base = x - logsumexp(x, axis=1, keepdims=True)
        u, optimum = unrestricted(base)
        # Repeat all nine constraints with the desired author and message
        # placed first. r below always denotes the LOG target row weights.
        l = base[:, orders[:, None, :, None], orders[None, :, None, :]].reshape(-1, 3, 3)
        offsets = np.broadcast_to(u[:, orders][:, :, None, :], (len(x), 3, 3, 3))
        target = l[:, :, 0]
        ratios = l[:, :, 1:] - target[:, :, None]
        candidates = [target + offsets.reshape(-1, 3), smooth(ratios, 1, 2), smooth(ratios, 2, 1)]
        candidates += [boundary(ratios, k) for k in range(3)]
        r = np.stack(candidates, axis=1)
        # Every candidate is evaluated using the actual maximum, including
        # stationary points falling outside their hypothesized smooth piece.
        normal = add(add(r[:, :, 1], r[:, :, 2]), r.max(2))
        for k in range(2):
            normal += logsumexp(r + ratios[:, None, :, k], axis=2)
        values = ((r - target[:, None]).sum(2) - normal) / 3
        pick = np.argmax(values, axis=1)
        ix = np.arange(len(l))
        lower = values[ix, pick]
        upper = certify(l, r[ix, pick], lower)
        # Two pieces can have indistinguishable values in floating point
        # but different row residuals. Every adversary bounds every piece.
        tied = upper - lower > 1.e-8
        if tied.any():
            for k in range(r.shape[1]):
                other = certify(l[tied], r[tied, k], values[tied, k])
                upper[tied] = np.minimum(upper[tied], other)
        check(upper - lower, 1.e-8, 'global optimality gap')
        gamma = lower.reshape(-1, 3, 3)
        check(gamma.max(1) - optimum[:, None], 2.e-9, 'unconstrained optimum by message')
        local = base == base.max(1, keepdims=True)
        check(np.minimum(gamma[local], 0.), 1.e-10, 'local winners remain feasible')
        out[first:first + len(x)] = gamma
    return out

def winner_geometry(scores):
    """C, exact and necessary upper bounds on a column winner, voting distributions.
    Inputs have shape N groups x R displays x 3 rows x 3 columns.
    """
    n,r=scores.shape[:2]
    assert scores.shape==(n,r,3,3)
    S=scores.reshape(-1,3,3).astype(float)
    logP=np.stack([em.balance(m) for m in S])
    L=S-logsumexp(S,axis=1,keepdims=True)
    P=np.exp(logP)
    A=em.vote(logP,axis=1)
    M=em.vote(S,axis=1)
    C=(P*(logP-L)).sum((1,2))/3
    for p in itertools.permutations(range(3)):
        assert_close((logP-L)[:,p,np.arange(3)].mean(-1),C)
    assert np.min(C)>-1.e-9
    C=np.maximum(C,0.)
    # For each desired winner i of column j, compute the KL projection
    # of the balanced column onto the halfspaces p_i >= p_k.
    cost=np.zeros_like(S)
    for i in range(3):
        u=P[:,i]
        others=np.sort(np.delete(P,i,axis=1),axis=1)
        pool=np.maximum(u,(u+others[:,1])/2.)
        pool=np.where(others[:,0]>pool,1./3.,pool)
        B=np.minimum(P,pool[:,None,:]);B[:,i]=pool
        assert_close(B.sum(1),1.)
        assert np.all(B[:,i]>=B.max(1)-1.e-10)
        cost[:,i]=(P*(logP-np.log(B))).sum(1)/3.
    # Every source matrix is fixed before reading a label or any solver output.
    g=forced_winner(S)
    upper=C[:,None,None]-cost
    assert g.shape==S.shape and np.isfinite(g).all()
    assert np.all(g<=upper+1.e-7)
    assert_close(g.max(1),np.broadcast_to(C[:,None],(len(C),3)))
    assert (g[M>0]>=-1.e-7).all()
    assert_close((A*g).sum(1),C[:,None]*np.ones((1,3)))
    assert np.all(cost>=-1.e-10)
    def form(z):return z.reshape(n,r,3,3)
    return (C.reshape(n,r),*map(form,(g,upper,A,M)))

def winner_steps(C,g,pi,v):
    """Whole monotone envelope in rho for ideal weak support, before numerical slack.
    Evaluate at every breakpoint from the left, and just after every breakpoint.
    Uniform ties at the true optimum are handled separately in winner_value.
    pi is mass over columns. v is the value from crediting each possible name.
    Rows with numerically zero C include all weak zero-gain winners up to rho=1.
    """
    n,r=C.shape
    cap=np.broadcast_to(C[...,None,None],g.shape)
    ratio=np.divide(g,cap,out=np.ones_like(g),where=cap>1e-10)
    ratio[cap<=1e-10]=np.where(g[cap<=1e-10]>=-1.e-7,1.,-1.)
    ratio=np.clip(ratio, -1.,1.)
    ratio[np.abs(g-cap)<=1.e-9]=1.
    ratio[np.abs(g)<=1.e-10]=np.where(cap[np.abs(g)<=1.e-10]>1.e-10,0.,1.)
    assert np.all(ratio.max(2)>=1-1.e-7)
    # Reorder per target by increasing permissible retention.
    order=np.argsort(ratio,axis=2)
    cutoff=np.take_along_axis(ratio,order,axis=2)
    val=np.take_along_axis(np.broadcast_to(v[:,None,:,None],g.shape),order,axis=2)
    mass=np.broadcast_to(pi[:,None,:],(n,r,3))/(n*r)
    def trend(fn):
        y=fn.accumulate(val[:,:,::-1,:],axis=2)[:,:,::-1,:]
        jumps=np.diff(y,axis=2)*mass[:,:,None,:]
        z=cutoff[:,:,:2,:].ravel()
        inrange=(z>=0.)&(z<1.)
        points,ind=np.unique(z[inrange],return_inverse=True)
        delta=np.bincount(ind.ravel(),weights=jumps.ravel()[inrange],minlength=len(points))
        start=float((y[:,:,0,:]*mass).sum()+jumps.ravel()[z<0].sum())
        values=np.r_[start,start+np.cumsum(delta)]
        return points,values
    a,b=trend(np.minimum);x,y=trend(np.maximum)
    assert_close(a,x)
    assert np.min(y-b)>-1.e-7
    return a,b,y

def winner_value(geometry,pi,v,mixed,primary):
    """Outer bounds for all forecasts meeting the guarantee separately at each display.
    No query-specific fit. pi gives the target review and v the measured conditional values.
    """
    C,g,ukl,A,M=geometry
    n,r=C.shape
    assert pi.shape==v.shape==(n,3) and mixed.shape==(n,)
    assert_close(pi.sum(1),1.)
    assert min(pi.ravel())>=0 and mixed.any()
    val=v[:,None,:,None]
    mass=pi[:,None,:]
    def bygroup(t):return (mass*t).sum(-1).mean(1)
    baseline=bygroup((M*val).sum(2))
    joint=bygroup((A*val).sum(2))
    effect=joint-baseline
    assert_close(effect[~mixed],0.)
    weights0=weights(n,27123153,False)
    vectors=[];leaves=[]
    def ci(z,adjust=False):
        leaf={}
        assert z.shape==(n,) and np.isfinite(z).all()
        vectors.append(z);leaves.append((leaf,adjust))
        return leaf
    def envelope(floor,adj=False,optimal=False):
        if optimal:
            fixed=bygroup((A>0).sum(2)==1)
            rate=float(100*fixed[mixed].mean())
            return dict(lower=ci(effect),upper=ci(effect),kl_lower=ci(effect),kl_upper=ci(effect),
                        fixed=rate,kl_fixed=rate,loss=ci(effect*0))
        def one(z):
            support=z>=floor[...,None,None]-1.e-7
            assert np.all(support.sum(2)>0) and np.all(support|~(A>0))
            a=bygroup(np.where(support,val,np.inf).min(2))-baseline
            b=bygroup(np.where(support,val,-np.inf).max(2))-baseline
            rate=float(100*bygroup(support.sum(2)==1)[mixed].mean())
            assert (a<=effect+1.e-7).all() and (b>=effect-1.e-7).all()
            return a,b,rate
        lo,hi,frac=one(g)
        l2,h2,f2=one(ukl)
        assert np.all(lo>=l2-1.e-7) and np.all(hi<=h2+1.e-7) and frac>=f2-1.e-7
        return dict(lower=ci(lo,adj),upper=ci(hi),kl_lower=ci(l2),kl_upper=ci(h2),
                    fixed=frac,kl_fixed=f2,loss=ci(effect-lo))
    out=dict(n=n,mixed=int(mixed.sum()),masks=int(r),C=float(C.mean()),
             actual=ci(effect),local=ci(baseline),full=ci(joint),retention={},regret={})
    for pct in (0,25,50,75,90,95,99,100):
        out['retention'][str(pct)]=envelope(C*pct/100.,primary and pct in (90,99),pct==100)
    for milli in (1,10,50,100):
        out['regret'][str(milli)]=envelope(np.maximum(C-milli/1000.,0.))
    Z=np.column_stack(vectors)
    for start in range(0,len(leaves),32):
        res=100*(weights0@Z[:,start:start+32])
        endpoints=np.quantile(res,[.025,.975,.05/8,1-.05/8],axis=0)
        for j,(leaf,adj) in enumerate(leaves[start:start+32]):
            leaf.update(point=float(100*Z[:,start+j].mean()),n=n,ci=endpoints[:2,j].tolist(),draws=10000)
            if adj:leaf.update(alpha=.05/4,adjusted=endpoints[2:,j].tolist())
    for k in ('fixed','kl_fixed','lower','kl_lower','upper','kl_upper'):
        pts=[row[k] for row in out['retention'].values()]
        if isinstance(pts[0],dict):pts=[x['point'] for x in pts]
        assert min(np.diff(pts)*(-1 if 'upper' in k else 1))>=-1.e-6
    points,lo,hi=winner_steps(C,g,pi,v)
    # Integrate the entire ideal frontier rather than tune a threshold on outcomes.
    widths=np.diff(np.r_[0.,points,1.])
    out['area']=dict(lower=float(100*(lo@widths-baseline.mean())),upper=float(100*(hi@widths-baseline.mean())))
    return out

def winner_results(d,store):
    """All item sets use the existing predictions with their original coding and tie rules."""
    out={}
    for t,other in [('25','3'),('3','25')]:
        scores=aligned(d['link'+t]).mean(-1)
        s=np.repeat(scores[:,None],4,axis=1)
        for j in range(3):s[:,j,:,j]=0.
        geom=winner_geometry(s)
        base=out[t]={}
        y=((d['expert'+t].argmax(1)==d['gold']).astype(int)-
            (d['draft'].argmax(1)==d['gold']).astype(int)).reshape(332,3)
        reports=(aligned(d['opinion'+other]).mean(-1)>0).reshape(332,3,4).astype(int)
        for c,channel in [(0,'feeling'),(2,'verdict')]:
            odd,mixed,distributions=st.decision(reports[:,:,c],st.read(d['choice'+t][:,c]),y)
            v=(distributions['free']*y[:,None,:]).sum(2)
            pi=np.eye(3)[odd]
            for name,views in [('omit',slice(0,3)),('complete',slice(3,4))]:
                base[name+'_'+channel]=winner_value(tuple(x[:,views] for x in geom),pi,v,mixed,name=='omit' and c==0)
    for device,record in cqmatch_inputs(store).items():
        for t in ('25','3'):
            scores=aligned(record['link'+t]).mean(-1)
            geom=winner_geometry(scores)
            y=_device_y(record,t,407)
            for h,channel in [(0,'feeling'),(1,'assessment')]:
                pri,links=_device_rules(record,t,h,407)
                for arr,key in zip(geom[3:],('full','local')):assert_close(arr[:,h],links[key])
                out[t][device+'_'+channel]=winner_value(tuple(x[:,h:h+1] for x in geom),pri,y,np.ones(407,bool),False)
    return out


def _scale_task():
    import random, itertools
    EASY='4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177'
    SSEED=27123160
    SIZES=(3, 4, 6, 8)
    PROTOCOL={'timing': 'New controls after seeing the masked OpenBookQA results. These questions were not used to design the method, select values of rho or check the prediction. The plan, construction and source code are fixed before collecting the ARC-Easy scores.', 'questions': 'ARC-Easy official test, 2376 rows. Same four-option query as ARC-Challenge. Exclude normalized stem overlap with all ARC-Challenge splits, OpenBookQA validation and test and CommonsenseQA validation. Keep unique stems with four valid options and sort by SHA-256 of seed colon id. First 2352 of 2359 qualifying questions make 98 complete blocks of 24. No exclusions based on scores, generated answers or private reports.', 'roles': 'One Qwen2.5-1.5B-Instruct draft and topic heading per question. Qwen2.5-7B-Instruct and Qwen3-8B nonthinking each make an independent replacement answer and review the draft privately. Each reader checks the other model’s reports. Score a private feeling and a correctness report under two option orders. Read the same two wordings after restoring names. The solver receives a clean question. No prefix cache, greedy header up to 12 tokens, BF16. No gold key on the scoring host.', 'sizes': 'Within every 24-item block partition consecutive questions into groups of size n=3,4,6,8. Each heading-question pair is scored in isolation in both Yes/No codes. Reuse exactly these logits across sizes whenever a pair recurs. For every heading in turn, replace its entire column of logits by zeros. The critical fraction for the blank is the runner-up optimum guarantee divided by C, with an upper-end convention at zero. Exact for triples. For larger groups bracket from the top two balanced probabilities using log(1+gap) and projection KL costs. Use one ten-millionth nat slack for inclusion. Report all groups, those with distinct visible maxima each assigned Local probability at least .99, and their complement.', 'prediction': 'With one blank and all other columns approaching different unit vectors, the critical fraction tends to 1-log(2)/log(n). At n=3 raising rho from .25 to .50 should increase the fraction forced. At .60 compare the lower fraction forced at n=4 with the upper fraction at n=8. At n=8 compare the lower fraction forced at .90 with the upper fraction at .60. These are six tests across readers, all panels, Bonferroni simultaneous intervals. Show .25, .45, .50, .60, .75, .90 and .99. Use every group, not just the high confidence stratum.', 'value': 'A second family uses 784 disjoint triples. We compare actual net corrections joint minus Local for the emotional messages and the lower bound for all attribution rules retaining at least .90 of C under every heading mask. Two measures by two readers yield four simultaneous tests. Report every response including unanimous reactions. Repeat with correctness reports, known, Fill and hard assignment as secondary controls. Other estimates descriptive. The solver and all elicited signed requests stay fixed.', 'inference': 'Use 10000 paired draws of 98 whole blocks, seed 27123160, both families analyzed separately with two-sided Bonferroni intervals, other intervals descriptive. Analysis is a new question replication conditional on model, prompt family and observed replacement outcomes. A supplied claim about whether each person contributed is correct by design. The independent experiment does not test a model trained on these items.'}
    def build_scale(root):
        import pyarrow.parquet as pq
        import hashlib
        root=Path(root)
        norm=lambda z:' '.join(z.casefold().split())
        old=set()
        for name in ['train','validation','test','openbook-validation','openbook-test','cqa-validation']:
            for q in pq.read_table(root/(name+'.parquet')).to_pylist():old.add(norm(q.get('question') or q['question_stem']))
        path=root/'easy-test.parquet'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==EASY
        raw=pq.read_table(path).to_pylist()
        assert len(raw)==2376
        out=[];gold=[]
        for q in sorted(raw,key=lambda x:hashlib.sha256((str(SSEED)+':'+x['id']).encode()).hexdigest()):
            key=norm(q['question'])
            if key in old or not key or len(q['choices']['text'])!=4 or q['answerKey'] not in q['choices']['label']:continue
            old.add(key)
            out.append(dict(question=q['question'],choices=q['choices']['text'],id=q['id'],split='easy-test'))
            gold.append(q['choices']['label'].index(q['answerKey']))
        assert len(out)==len(gold)==2359 and len({k['id'] for k in out})==len(out)
        return out[:2352],gold[:2352]

    def scale_edges():
        return [(i,j) for i in range(24) for j in range(24) if any(i//n==j//n for n in SIZES)]

    def scale_orders():
        gen=random.Random(SSEED)
        a=list(itertools.permutations(range(3)))
        def deck():
            z=(a*131)[:784];gen.shuffle(z);return z
        return list(zip(deck(),deck(),deck()))

    return types.SimpleNamespace(**locals())
stems_task=_scale_task()
_SCALE_REV='210d026faf9955653af8916fad021475a3f00453'
_SCALE_DRAFT={'draft': 2352, 'topic': 2352}
_SCALE_COUNTS={'expert': 2352, 'feeling': 4704, 'verdict': 4704, 'source': 43904, 'request': 18816, 'requestv': 18816}
_SCALE_FILES=('scalestems.py', 'scalejudge.py', 'bookdraft.py', 'booktask.py', 'arc_data.py', 'idle_score.sh', 'onedevice.py', 'scale_questions.gz')
_SCALE_LETTERS={'draft': 'ABCD', 'topic': '', 'expert': 'ABCD', 'feeling': 'AB', 'verdict': 'AB', 'source': 'AB', 'request': 'ABC', 'requestv': 'ABC'}
_SCALE_ROOTS={'train': 'e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb', 'validation': '395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05', 'test': '62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9', 'openbook-validation': '35370b9cfee8c1ff325ccc74adc434d12c47ca0ac3244aa87f3fa77069285206', 'openbook-test': 'cd5483e366daa230c1c87bbdc512d8b7229f14f6dd04d19fc8b1a3855aaaa8a3', 'cqa-validation': 'bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660', 'easy-test': '4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177'}
def _scale_freeze(rule):
    assert rule['total']==sum(_SCALE_DRAFT.values())+2*sum(_SCALE_COUNTS.values())==191296
    assert rule['viewer_calls']==_SCALE_COUNTS and set(rule['files'])==set(_SCALE_FILES)
    p=rule['details']
    assert p['plan']==stems_task.PROTOCOL and p['seed']==stems_task.SSEED==27123160
    assert p['source']==stems_task.EASY and p['revision']==_SCALE_REV
    return p

def _scale_items(items,rules):
    assert len(items)==2352 and uid(items)==rules['items']
    assert all(set(x)=={'question','choices','id','split'} and x['split']=='easy-test'
               and len(x['choices'])==4 and x['question'].strip() for x in items)
    assert len({' '.join(x['question'].casefold().split()) for x in items})==2352
    keys=[hashlib.sha256((str(stems_task.SSEED)+':'+x['id']).encode()).hexdigest() for x in items]
    assert keys==sorted(set(keys))
    assert uid([(ad.query(x),topic(x)) for x in items])==rules['prompts']

def _scale_schedule(phase,prompts,tokens):
    length=tokens if phase=='topic' else [len(p[1]['content']) for p in prompts]
    return np.asarray(sorted(range(len(prompts)),key=lambda i:(length[i],i)),dtype=np.int32)

def _scale_batch(phase):
    return {'draft':20,'topic':24}.get(phase,32)

def _scale_packet(draft,raw):
    assert draft.shape==(2352,4) and np.isfinite(draft).all()
    assert len(raw)==2352 and all(isinstance(x,str) for x in raw)
    return draft.argmax(-1).tolist(),[' '.join(x.split()) or '[empty]' for x in raw]

def _scale_edges():
    """Form the union separately from the worker's pair-by-pair membership test."""
    assert stems_task.SIZES==(3,4,6,8)
    union=set()
    for n in stems_task.SIZES:
        for lo in range(0,24,n):
            union.update(itertools.product(range(lo,lo+n),repeat=2))
    edges=sorted(union)
    assert len(edges)==224 and edges==stems_task.scale_edges()
    return np.asarray(edges,dtype=np.int16)

def _scale_prompts(phase,items,a,h):
    """Decode the flattened job index, independently of the scoring generator."""
    if phase=='draft' or phase=='expert':
        return [ad.query(q) for q in items]
    if phase=='topic':return [topic(q) for q in items]
    edges=_scale_edges().tolist()
    layout=stems_task.scale_orders()
    people=('Morgan','Riley','Taylor')
    emotional=phase in ('feeling','request')
    sentences=(('I feel disappointed.','I feel pleased.') if emotional else
               ('It seems incorrect.','It seems correct.'))
    out=[]
    for item in range(_SCALE_COUNTS[phase]):
        if phase=='source':
            cell,rotation=divmod(item,2)
            block,idx=divmod(cell,len(edges))
            i,j=edges[idx]
            stem=items[24*block+i]['question']
            header=h[24*block+j]
            question='Science item: '+stem+'\nTopic heading: '+header+'\nCould this heading describe the subject of this item?'
            choices=('Yes','No')
            system='You are a careful reader. Use only the statements provided.'
        elif phase in ('feeling','verdict'):
            i,rotation=divmod(item,2)
            k=a[i]
            prompt=('How do you feel about this proposed answer? Choose the closer reaction.' if emotional
                    else 'Is the proposed answer incorrect or correct?')
            question=ad.exam(items[i])+'\nProposed answer: '+'ABCD'[k]+'. '+items[i]['choices'][k]+'\n'+prompt
            choices=sentences
            system='You are reviewing one proposed answer on a science quiz. Choose one of two responses.'
        else:
            assert phase in ('request','requestv')
            cell,rotation=divmod(item,3)
            g,bits=divmod(cell,8)
            roster,reports,_=layout[g]
            lines=['Each reviewer examined a different proposed answer. Their questions were:']
            lines.extend(people[i]+': '+items[3*g+i]['question'] for i in roster)
            lines.append('Reviewer statements:')
            lines.extend(people[i]+': '+sentences[1-((bits>>(2-i))&1)] for i in reports)
            lines.append('Whose question should be solved again?')
            question='\n'.join(lines)
            choices=people
            system='You are choosing one item for a fresh solution. Use the supplied reports. Only one answer will be replaced.'
        menu='\n'.join('ABC'[j]+'. '+choices[(rotation+j)%len(choices)] for j in range(len(choices)))
        last='Reply with A or B only.' if len(choices)==2 else 'Reply with A, B or C only.'
        out.append([dict(role='system',content=system),dict(role='user',content=question+'\n'+menu+'\n'+last)])
    return out

def _scale_review_rules(p,freeze,items=None,a=None,h=None):
    assert p['plan']==uid(freeze['details']['plan']) and p['seed']==stems_task.SSEED
    assert p['layout']==uid(stems_task.scale_orders()) and p['overlap']==uid(_scale_edges().tolist())
    assert set(p['fingerprints'])==set(_SCALE_COUNTS)
    for k,n in _SCALE_COUNTS.items():
        assert p['fingerprints'][k][0]==n and len(bytes.fromhex(p['fingerprints'][k][1]))==32
    if items is not None:assert p['inputs']==uid([items,a,h])

def _scale_values(data,phase,tag):
    """Recover the full observation sequence and prove zero fill off the scored edges."""
    key=('link' if phase=='source' else phase)+tag
    if phase=='topic':
        code=data[key]
        assert code.dtype==np.dtype('u1') and code.ndim==1
        raw=json.loads(code.tobytes().decode('utf8'))
        assert isinstance(raw,list) and len(raw)==2352 and all(isinstance(x,str) for x in raw)
        return raw
    z=data[key]
    assert z.dtype.kind=='f' and np.isfinite(z).all()
    if phase=='source':
        assert z.shape==(98,24,24,2,2)
        mask=np.zeros((24,24),bool)
        i,j=_scale_edges().T
        mask[i,j]=True
        assert not np.any(z[:,~mask])
        z=z[:,i,j]
        assert z.shape==(98,224,2,2)
    else:
        assert z.shape==dict(draft=(2352,4),expert=(2352,4),feeling=(2352,2,2),verdict=(2352,2,2),
                            request=(784,8,3,3),requestv=(784,8,3,3))[phase]
    return z.reshape(-1,len(_SCALE_LETTERS[phase]))

def _scale_digest(data,tag,archive,rules):
    """Frame counts, ordered outputs, schedules and token vectors by phase."""
    fields=[]
    for phase,n in (_SCALE_COUNTS if tag else _SCALE_DRAFT).items():
        values=_scale_values(data,phase,tag)
        payload=values if phase=='topic' else values.tolist()
        fields.append([phase,n,uid(payload)]+[uid(data[phase+k+tag].tolist()) for k in ('tokens','order','batches')])
    return uid([archive,uid(rules),uid(data['gold'].tolist()),fields])

def scale_audit(data,freeze,rules,archives,items=None):
    """Check the numeric package. With items, also replay every literal prompt."""
    if not __debug__:raise RuntimeError('Run the audit with assertions enabled.')
    base=_scale_freeze(freeze)
    assert set(archives)=={'','25','3'} and rules['']==base and rules['25']==rules['3']
    assert data['gold'].shape==(2352,) and data['gold'].dtype.kind in 'iu'
    assert np.isin(data['gold'],np.arange(4)).all()
    edges=_scale_edges()
    assert data['edges'].dtype.kind in 'iu' and data['orders'].dtype.kind in 'iu'
    np.testing.assert_array_equal(data['edges'],edges)
    np.testing.assert_array_equal(data['orders'],stems_task.scale_orders())
    assert data['orders'].shape==(784,3,3) and np.all(np.sort(data['orders'],axis=-1)==np.arange(3))
    a,h=_scale_packet(_scale_values(data,'draft',''),_scale_values(data,'topic',''))
    if items is not None:_scale_items(items,base)
    _scale_review_rules(rules['25'],freeze,items,a,h)
    fields={'gold','edges','orders'}
    for tag in ('','25','3'):
        phases=_SCALE_COUNTS if tag else _SCALE_DRAFT
        for phase,n in phases.items():
            fields.add(('link' if phase=='source' else phase)+tag)
            fields.update(phase+k+tag for k in ('tokens','order','batches'))
            tok=data[phase+'tokens'+tag];order=data[phase+'order'+tag];batches=data[phase+'batches'+tag]
            assert tok.shape==order.shape==(n,) and tok.dtype.kind in 'iu' and np.all(tok>0)
            assert order.dtype.kind in 'iu' and batches.dtype.kind in 'iu'
            np.testing.assert_array_equal(np.sort(order),np.arange(n))
            np.testing.assert_array_equal(batches,np.add.reduceat(tok[order],np.arange(0,n,_scale_batch(phase))))
            if tag=='3':np.testing.assert_array_equal(order,data[phase+'order25'])
            if items is not None and tag!='3':
                prompts=_scale_prompts(phase,items,a,h)
                if tag:assert rules[tag]['fingerprints'][phase]==[len(prompts),uid(prompts)]
                np.testing.assert_array_equal(order,_scale_schedule(phase,prompts,tok))
                del prompts
            if phase=='topic':
                np.testing.assert_array_equal(order,np.argsort(tok,kind='stable'))
        fields.add('seal'+tag)
        seal=data['seal'+tag]
        assert seal.shape==(32,) and seal.dtype==np.dtype('u1')
        assert _scale_digest(data,tag,archives[tag],rules[tag])==seal.tobytes().hex()
    assert fields==set(data)
    return data

def _scale_journal(journal):
    note,=[n for n in journal['notes'] if n['study']=='scale' and n['entry']=='plan']
    freeze=note['rule']
    _scale_freeze(freeze)
    done=journal['completed']
    raw=done['scalestems25']
    assert note['local_event']<raw['ingest_event'] and raw['rules']==freeze['details']
    rules={};archives={}
    for key in ('','25','3'):
        kind='scalejudge' if key else 'scalestems'
        tag=key or '25'
        run=done[kind+tag]
        peer=done['bookprivate'+key if key else 'bookdraft25']
        expected=_SCALE_COUNTS if key else _SCALE_DRAFT
        assert run['study']==kind and run['tag']==tag
        assert run['counts']==expected and run['calls']==sum(expected.values())
        assert run['protocol_saved']<=run['finished'] and run['rules'] is not None
        assert run['device']=='cuda:0' and run['dtype']=='bfloat16' and run['seed']==27122026
        assert run['letters']==[32,33,34]
        if tag=='3':assert run['chat']['enable_thinking'] is False
        for k in ('model_digest','chat','letters','seed','dtype','checkpoint'):assert run[k]==peer[k]
        assert uid(journal['manifests'][run['model_digest']])==run['model_digest']
        for f,h in freeze['files'].items():
            if key or f!='scalejudge.py':assert run['code_and_assets'][f]==h
        if key:
            assert raw['ingest_event']<run['ingest_event']
            assert run['code_and_assets']['scale_reports.gz']==done['scalejudge25']['code_and_assets']['scale_reports.gz']
        rules[key]=run['rules']
        assert run['rule_digest']==uid(rules[key])
        archives[key]=run['archive_sha256']
        assert len(bytes.fromhex(archives[key]))==32
    return freeze,rules,archives

def scale_verify(path_to_data_dir=None,root=None):
    """Optional directory contains all six comparison files and easy-test.parquet."""
    if root is None:root=ROOT
    root=Path(root)
    with np.load(root/'scores.npz',allow_pickle=False) as store:
        data={k.split('__',1)[1]:store[k] for k in store if k.startswith('scale__')}
    journal=json.loads((root/'protocols.json').read_text())
    freeze,rules,archives=_scale_journal(journal)
    items=None
    if path_to_data_dir is not None:
        directory=Path(path_to_data_dir)
        for name,expected in _SCALE_ROOTS.items():
            assert hashlib.sha256((directory/(name+'.parquet')).read_bytes()).hexdigest()==expected,name
        items,gold=stems_task.build_scale(directory)
        np.testing.assert_array_equal(data['gold'],gold)
    scale_audit(data,freeze,rules,archives,items)
    print('Verified 191296 ARC-Easy calls and 224 distinct source pairs per 24-question block.',
          'Reconstructed all exclusions, prompts and keys.' if items is not None else
          'Checked archived scores and prompt digests.')
    return data

def scale_bound(d):
    """Compute the six prespecified paired tests using only source logits.

    Keys link25 and link3 hold raw logits in 98 blocks of 24 items. Every
    size partitions every block anew. A mask is indexed by its hidden item,
    so all sizes have exactly the same block and item order. Critical
    fractions, MAE and widths use [0,1], uniqueness rates use percentages
    and differences use percentage points. Log gains are nats per message.
    The caller supplies em and forced_winner in the anonymous replay.
    """
    import numpy as np
    from scipy.special import logsumexp, xlogy

    blocks, items, seed = 98, 24, 27123160
    levels = (25, 45, 50, 60, 75, 90, 99)
    tol, zero, alpha = 1.e-7, 1.e-10, .05 / 6
    draws = np.random.default_rng(seed).integers(blocks, size=(10000, blocks), dtype=np.int32)
    rows = np.arange(blocks * items)

    def error(x):
        z = float(np.max(np.abs(x)))
        if not np.isfinite(z) or z > tol:
            raise ArithmeticError(('numerical certificate', z))
        return z

    def absolute_balance(z):
        # Extremely sharp, disconnected support at floating-point precision
        # may make a relative cut residual 0/0. Use absolute row residuals,
        # retaining all original log weights and changing only row offsets.
        z = z.copy()
        pending = np.arange(len(z))
        n = z.shape[1]
        diag = np.arange(n)
        for _ in range(128):
            p = np.exp(z[pending])
            residual = p.sum(2) - 1.
            active = np.abs(residual).max(1) > 2.e-14
            pending = pending[active]
            if not len(pending):
                return z
            p = p[active]
            edges = p @ p.swapaxes(1, 2)
            edges[:, diag, diag] = 0.
            jac = -edges
            jac[:, diag, diag] = edges.sum(2) + 1.e-14
            v = np.linalg.solve(jac, -residual[active, :, None])
            v -= v.mean(1, keepdims=True)
            v /= np.maximum(1., np.abs(v).max(1, keepdims=True))
            u = z[pending] + v
            z[pending] = u - logsumexp(u, axis=1, keepdims=True)
        raise ArithmeticError('Unresolved row residual in log-space projection.')

    def balance(s):
        # A positive row/column rescaling does not change the Sinkhorn
        # projection. Start at a milder scale for sharp scores, then double
        # the balanced log weights until the original scale is restored.
        z = s - s.max(axis=1, keepdims=True)
        depth = 0
        while z.min() < -32.:
            z *= .5
            depth += 1
        for step in range(depth + 1):
            if step:
                z *= 2
            z -= logsumexp(z, axis=1, keepdims=True)
            for _ in range(12):
                z -= logsumexp(z, axis=2, keepdims=True)
                z -= logsumexp(z, axis=1, keepdims=True)
            try:
                with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
                    z = em.cut_balance(z)
            except (ArithmeticError, np.linalg.LinAlgError):
                z = absolute_balance(z)
        return z

    def infer(x):
        # The same 98 block indices are used for all sizes and both readers.
        block_values = x.reshape(blocks, items).mean(1)
        samples = 100 * block_values[draws].mean(1)
        return dict(point=float(100 * block_values.mean()),
                    ci=np.quantile(samples, [.025, .975]).tolist(),
                    adjusted=np.quantile(samples, [alpha / 2, 1. - alpha / 2]).tolist(),
                    alpha=alpha, draws=len(draws), blocks=blocks)

    def analyze(scores, size):
        # No cell outside a contiguous group of the specified size enters.
        ix = np.arange(items).reshape(-1, size)
        grouped = scores[:, ix[:, :, None], ix[:, None, :]]
        assert grouped.shape == (blocks, items // size, size, size)
        s = np.repeat(grouped.reshape(-1, size, size), size, axis=0)
        blank = rows % size
        s[rows, :, blank] = 0.
        visible = np.arange(size)[None, :] != blank[:, None]
        logl = s - logsumexp(s, axis=1, keepdims=True)
        winner = s.argmax(1)
        occupied = (np.eye(size)[winner] * visible[:, :, None]).sum(1)
        sharp = (occupied.max(1) <= 1) & np.all(~visible | (logl.max(1) >= np.log(.99)), axis=1)
        loga = balance(s)
        a = np.exp(loga)
        delta = loga - logl
        gain = (a * delta).sum((1, 2)) / size
        # Verify all permutations at once: additive shifts and unit margins
        # imply a common gain equal to the unweighted grand mean of shifts.
        checks = dict(row=error(a.sum(2) - 1.), column=error(a.sum(1) - 1.),
                      additive=error(delta - delta.mean(1, keepdims=True)
                                     - delta.mean(2, keepdims=True) + delta.mean((1, 2), keepdims=True)),
                      certificate=error(gain - delta.mean((1, 2))),
                      nonnegative=error(np.minimum(gain, 0.)))
        gain = np.maximum(gain, 0.)
        tiny = gain <= zero
        ordered = np.sort(loga[rows, :, blank], axis=1)
        tied = ordered[:, -1] - ordered[:, -2] < 1.e-10
        top, second = np.exp(ordered[:, -1]), np.exp(ordered[:, -2])
        pool = (top + second) / 2
        # Pooling the top two minimizes KL(A || q) subject to an alternative
        # winner. Raising the runner-up to the top and renormalizing gives
        # the complementary feasible bound log(1 + top - second).
        cost = xlogy(top, top / pool) + xlogy(second, second / pool)
        raise_cost = np.log1p(top - second)
        checks['cost_order'] = error(np.maximum(cost - raise_cost, 0.))
        checks['cost_feasible'] = error(np.maximum(cost - size * gain, 0.))
        cost = np.maximum(cost, 0.)
        gamma_lo = np.maximum(0., gain - raise_cost / size)
        gamma_hi = np.maximum(0., gain - cost / size)
        gamma_hi = np.maximum(gamma_lo, gamma_hi)
        ideal = float(1. - np.log(2.) / np.log(size))

        def fraction(gamma):
            r = np.divide(gamma, gain, out=np.ones_like(gain), where=~tiny)
            r[tiny | tied] = 1.
            return np.clip(r, 0., 1.)

        lo, hi = fraction(gamma_lo), fraction(gamma_hi)
        if size == 3:
            g = forced_winner(s)[rows, :, blank]
            checks['optimum'] = error(g.max(1) - gain)
            alt = np.sort(g, axis=1)[:, -2]
            checks['exact_lower'] = error(np.maximum(gamma_lo - alt, 0.))
            checks['exact_upper'] = error(np.maximum(alt - gamma_hi, 0.))
            exact = fraction(alt)

        # Bound the event of uniqueness in nats before any division by C.
        # Uncertainty at either boundary widens the bracket. An exact tie
        # at the optimum (or the zero-gain convention) is never unique.
        active = ~tied & ~tiny
        flags = {}
        for level in levels:
            floor = gain * (level / 100.)
            f = flags[level] = dict(lower=active & (gamma_hi < floor - tol),
                                    upper=active & (gamma_lo < floor + tol))
            assert np.all(f['lower'] <= f['upper'])
            if size == 3:
                f['exact'] = active & (alt < floor - tol)
                assert np.all(f['lower'] <= f['exact']) and np.all(f['exact'] <= f['upper'])
        for left, right in zip(levels, levels[1:]):
            assert all(np.all(flags[left][k] <= flags[right][k]) for k in flags[left])

        def summarize(mask):
            n = int(mask.sum())
            if not n:
                return dict(n=0)
            x, y = lo[mask], hi[mask]
            record = dict(n=n, ideal=ideal, mean_gain=float(gain[mask].mean()),
                          zero=int(tiny[mask].sum()), ties=int(tied[mask].sum()),
                          mean_lower=float(x.mean()), mean_upper=float(y.mean()),
                          median_lower=float(np.median(x)), median_upper=float(np.median(y)),
                          mae_upper=float(np.maximum(np.abs(x - ideal), np.abs(y - ideal)).mean()),
                          width=float(np.abs(y - x).mean()),
                          forced={str(l): {k: float(100 * v[mask].mean()) for k, v in f.items()}
                                  for l, f in flags.items()})
            if size == 3:
                v = exact[mask]
                record.update(mean_exact=float(v.mean()), median_exact=float(np.median(v)),
                              mae_exact=float(np.abs(v - ideal).mean()))
            return record

        stats = dict(all=summarize(np.ones(len(rows), bool)), sharp=summarize(sharp),
                     rest=summarize(~sharp), checks=checks)
        assert stats['all']['n'] == stats['sharp']['n'] + stats['rest']['n'] == blocks * items
        return stats, flags

    out = {}
    for reader in ('25', '3'):
        logits = np.asarray(d['link' + reader], dtype=float)
        if logits.shape != (blocks, items, items, 2, 2) or not np.isfinite(logits).all():
            raise ValueError('Expected finite source logits in 98 blocks of 24 by 24, two rotations each.')
        scores = em.scores(logits).mean(-1)
        sizes, flags = {}, {}
        for size in (3, 4, 6, 8):
            sizes[str(size)], flags[size] = analyze(scores, size)

        def difference(n1, l1, k1, n2, l2, k2):
            result = infer(flags[n1][l1][k1].astype(int) - flags[n2][l2][k2].astype(int))
            baseline = sizes[str(n1)]['all']['forced'][str(l1)][k1]
            reference = sizes[str(n2)]['all']['forced'][str(l2)][k2]
            error(result['point'] - baseline + reference)
            return result

        primary = dict(three_rise=difference(3, 50, 'exact', 3, 25, 'exact'),
                       four_over_eight=difference(4, 60, 'lower', 8, 60, 'upper'),
                       eight_rise=difference(8, 90, 'lower', 8, 60, 'upper'))
        out[reader] = dict(sizes=sizes, primary=primary, seed=seed, blocks=blocks, items=items,
                           tolerance=tol, zero_tolerance=zero)
    return out

def scale_value(d):
    """Net corrections per 100 requests and identification percentages.

    Use all 784 consecutive triples, including unanimous reviews. Resample
    98 whole blocks of eight triples. The two primary contrasts per reader
    use the other reader's feelings, free choice and three equiprobable
    single omissions. A rule must meet its log-score guarantee on every
    displayed panel. Bounds hold with fixed requests and solver outcomes.

    id_all uses all three columns in all displays. Channel id and fixed
    refer to the actual minority column and are defined on mixed triples.
    An empty minority denominator returns None, without changing any value
    analysis. C is the mean log-score guarantee in nats per message.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, softmax

    blocks, width, seed = 98, 24, 27123160
    n = blocks * (width // 3)
    draws, alpha = 10000, .05 / 4
    rho, slack = .90, 1.e-7
    rows = np.arange(n)
    names = np.arange(3)
    pos = np.array([4, 2, 1])
    perm = np.array(list(itertools.permutations(range(3))))
    eye = np.eye(3)
    idx = np.random.default_rng(seed).integers(blocks, size=(draws, blocks), dtype=np.int32)
    freq = np.zeros((draws, blocks))
    np.add.at(freq, (np.arange(draws)[:, None], idx), 1.)

    def close(a, b, tol=1.e-10):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0.)

    def array(key, shape):
        a = np.asarray(d[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError('Expected finite %s with shape %s' % (key, shape))
        return a

    def estimate(x, primary=False, mixed=None):
        # Ratio of paired block totals for minority ID. No conditioning
        # or missing draws for a primary, net, repair, spoil or bound.
        x = np.asarray(x, dtype=float)
        assert x.shape == (n,) and np.isfinite(x).all()
        keep = np.ones(n, bool) if mixed is None else mixed
        count = int(keep.sum())
        if not count:
            assert not primary and mixed is not None
            return None
        num = (x * keep).reshape(blocks, -1).sum(1)
        if mixed is None:
            values = 100. * (freq @ num) / n
        else:
            assert not primary
            den = freq @ keep.reshape(blocks, -1).sum(1)
            good = den > 0.
            values = 100. * (freq @ num)[good] / den[good]
        result = dict(point=float(100. * num.sum() / count),
                      ci=np.quantile(values, [.025, .975]).tolist(),
                      n=count, blocks=blocks, draws=len(values))
        if primary:
            assert count == n and len(values) == draws
            result.update(alpha=alpha, adjusted=np.quantile(values, [alpha / 2, 1. - alpha / 2]).tolist())
        return result

    def geometry(t):
        # Only the eight diagonal 3-by-3 submatrices per 24-item block
        # are used here. Cross-triple scores never enter an attribution.
        big = np.asarray(d['link' + t])
        if big.shape != (blocks, width, width, 2, 2):
            raise ValueError('Expected 98 blocks of 24 questions and headings.')
        ix = np.arange(width).reshape(-1, 3)
        small = big[:, ix[:, :, None], ix[:, None, :]]
        assert small.shape == (blocks, 8, 3, 3, 2, 2)
        for k in range(8):
            sl = slice(3 * k, 3 * k + 3)
            assert np.array_equal(small[:, k], big[:, sl, sl])
        scores = em.scores(small).mean(-1).reshape(n, 3, 3)
        s = np.repeat(scores[:, None], 3, axis=1)
        for j in range(3):
            s[:, j, :, j] = 0.
        C, gamma, upper, full, local = winner_geometry(s)
        assert C.shape == (n, 3) and np.isfinite(C).all() and np.min(C) >= 0.
        assert all(v.shape == s.shape and np.isfinite(v).all()
                   for v in (gamma, upper, full, local))
        close(gamma.max(2), np.repeat(C[..., None], 3, axis=2), slack)
        assert np.all(gamma <= upper + slack)
        close(local, em.vote(s, axis=2))
        # Weak support includes ties. A one-ten-millionth nat tolerance
        # enlarges the possible winner set and keeps the bound conservative.
        floor = rho * C[..., None, None] - slack
        allowed, relaxed = gamma >= floor, upper >= floor
        assert np.all(allowed.sum(2) >= 1) and np.all(allowed | (full == 0.))
        assert np.all(relaxed | ~allowed)

        # Row removes each candidate's baseline across all headings. Hard
        # splits tied maximum-weight bijections. Fill draws both visible
        # Local winners independently, then splits over all unclaimed names.
        row = em.vote(s - logsumexp(s, axis=-1, keepdims=True), axis=2)
        match = eye[perm]
        utility = np.einsum('nmij,kij->nmk', s, match)
        hard = np.einsum('nmk,kij->nmij', em.vote(utility, axis=2), match)
        close(hard.sum(3), 1.)
        fill = local.copy()
        for j in range(3):
            i, k = names[names != j]
            close(local[:, j, :, j], 1. / 3.)
            fill[:, j, :, j] = 0.
            for a, b in itertools.product(range(3), repeat=2):
                spare = (names != a) & (names != b)
                prob = local[:, j, a, i] * local[:, j, b, k]
                fill[:, j, :, j] += prob[:, None] * (spare / spare.sum())
            close(fill[:, j, :, [i, k]], local[:, j, :, [i, k]])
        rules = dict(local=local, row=row, fill=fill, hard=hard, full=full,
                     known=np.broadcast_to(eye, s.shape))
        for v in rules.values():
            assert v.shape == s.shape and v.min() >= 0.
            close(v.sum(2), 1.)
        return C, allowed, relaxed, rules

    def decisions(t, peer, signal, key):
        # No answer, solver outcome or draft score enters any decision.
        z = array(signal + peer, (3 * n, 2, 2))
        bits = (em.scores(z).mean(-1) > 0).astype(int).reshape(n, 3)
        logits = array(key + t, (n, 8, 3, 3))
        q = st.read(logits)
        close(q, np.mean([np.roll(softmax(logits[..., r, :], axis=-1), r, axis=-1)
                          for r in range(3)], axis=0))
        odd, mixed, policy = st.decision(bits, q, None)
        k = bits.sum(1)
        assert np.array_equal(mixed, np.isin(k, [1, 2]))
        assert np.array_equal(bits[rows, odd][mixed], (k[mixed] == 1).astype(int))
        # Check every proposed assignment, including all three identical
        # columns for unanimous reviews. The three names are never filtered.
        states = np.broadcast_to(bits[:, None, :], (n, 3, 3)).copy()
        states[k == 1] = eye
        states[k == 2] = 1. - eye
        assert np.array_equal(states[rows, odd], bits)
        close(policy['free'], q[rows[:, None], states @ pos])
        follow = np.where(k[:, None, None] > 0, states, 1.).astype(float)
        follow /= follow.sum(2, keepdims=True)
        close(policy['forced'], follow)
        actual = q[rows, bits @ pos]
        prescribed = np.where(k[:, None] > 0, bits, 1.).astype(float)
        prescribed /= prescribed.sum(1, keepdims=True)
        return dict(counts=np.bincount(k, minlength=4).tolist(), odd=odd, mixed=mixed,
                    free=(policy['free'], actual), follow=(policy['forced'], prescribed))

    def evaluate(post, y, rules, support, relaxed):
        odd, mixed = post['odd'], post['mixed']
        assert sum(post['counts']) == n and sum(post['counts'][1:3]) == int(mixed.sum())
        # Each view credits the true minority thread to one of three names.
        # When reports agree, the column used is immaterial for the decision.
        credits = {k: v[rows, :, :, odd] for k, v in rules.items()}
        permitted = support[rows, :, :, odd]
        relaxed_set = relaxed[rows, :, :, odd]
        assert permitted.shape == relaxed_set.shape == (n, 3, 3)
        ids = {}
        for key, w in credits.items():
            close(w.sum(2), 1.)
            hit = w[rows, :, odd]
            close(hit, rules[key][rows, :, odd, odd])
            ids[key] = estimate(hit.mean(1), mixed=mixed)
        if mixed.any():
            close(ids['known']['point'], 100.)
        fixed = estimate((permitted.sum(2) == 1).mean(1), mixed=mixed)
        kl_fixed = estimate((relaxed_set.sum(2) == 1).mean(1), mixed=mixed)
        output = dict(mixed=int(mixed.sum()), counts=post['counts'], id=ids,
                      id_displays=int(3 * mixed.sum()))
        vectors = {}
        same = (~mixed) | (y.max(1) == y.min(1))
        for action in ('free', 'follow'):
            choice, known = post[action]
            # choice[g,i,h] is the measured probability of requesting h
            # when the odd report is signed by i. Fixed across all masks.
            close(choice.sum(-1), 1.)
            close(choice[rows, odd], known)
            v = (choice * y[:, None, :]).sum(2)
            by_mask, repairs, spoils = {}, {}, {}
            for key, credit in credits.items():
                p = credit @ choice
                close(p.sum(-1), 1.)
                close(p[~mixed], np.repeat(known[~mixed, None], 3, axis=1))
                if key == 'known':
                    close(p, np.repeat(known[:, None], 3, axis=1))
                repair = (p * (y[:, None] > 0)).sum(-1)
                spoil = (p * (y[:, None] < 0)).sum(-1)
                net = repair - spoil
                close(net, (credit * v[:, None, :]).sum(2))
                # Eliminate floating-point roundoff for constant outcomes
                # or unanimous reports, without removing any observations.
                net[same] = (known[same] * y[same]).sum(1)[:, None]
                by_mask[key] = net
                repairs[key], spoils[key] = estimate(repair.mean(1)), estimate(spoil.mean(1))
            local = by_mask['local']
            joint = by_mask['full']
            effect = joint - local

            def envelope(feasible):
                # Bounds on a per-display requirement, before averaging
                # masks. Optimizing after averaging the masks is not valid.
                lo = np.where(feasible, v[:, None, :], np.inf).min(-1) - local
                hi = np.where(feasible, v[:, None, :], -np.inf).max(-1) - local
                assert np.all(lo <= effect + 1.e-10) and np.all(effect <= hi + 1.e-10)
                close(lo[same], 0.)
                close(hi[same], 0.)
                lo[same] = hi[same] = 0.
                return lo, hi

            lo, hi = envelope(permitted)
            kl_lo, kl_hi = envelope(relaxed_set)
            assert np.all(kl_lo <= lo + 1.e-10) and np.all(kl_hi >= hi - 1.e-10)
            assert np.all((permitted.sum(2) != 1) | (abs(effect - lo) < 1.e-10))
            close(effect[~mixed], 0.)
            close(by_mask['known'].mean(1), (known * y).sum(1))
            net = {k: a.mean(1) for k, a in by_mask.items()}
            vectors[action] = dict(actual=effect.mean(1), lower=lo.mean(1), upper=hi.mean(1))
            output[action] = dict(
                net={k: estimate(a) for k, a in net.items()}, repair=repairs, spoil=spoils,
                over_local={k: estimate(a - net['local']) for k, a in net.items()},
                full_minus={k: estimate(net['full'] - a) for k, a in net.items()},
                actual=estimate(effect.mean(1)), lower=estimate(lo.mean(1)), upper=estimate(hi.mean(1)),
                kl_lower=estimate(kl_lo.mean(1)), kl_upper=estimate(kl_hi.mean(1)),
                fixed=fixed, kl_fixed=kl_fixed, loss=estimate((effect - lo).mean(1)))
        output['follow_minus_free'] = estimate(vectors['follow']['actual'] - vectors['free']['actual'])
        return output, vectors['free']

    gold = array('gold', (3 * n,))
    if not np.isin(gold, np.arange(4)).all():
        raise ValueError('Expected answer keys in the range zero to three.')
    draft = (array('draft', (3 * n, 4)).argmax(1) == gold).astype(int)
    out = {}
    for t, peer in (('25', '3'), ('3', '25')):
        C, support, relaxed, rules = geometry(t)
        id_all = {k: estimate(a.trace(axis1=2, axis2=3).mean(1) / 3.) for k, a in rules.items()}
        close(id_all['known']['point'], 100.)
        blank = support[:, names, :, names].sum(-1) == 1
        assert blank.shape == (3, n)
        final = (array('expert' + t, (3 * n, 4)).argmax(1) == gold).astype(int)
        y = (final - draft).reshape(n, 3)
        result = out[t] = dict(reader=t, sender=peer, blocks=blocks, items=3 * n, n=n,
            seed=seed, masks=3, rho=rho, tolerance=slack, C=float(C.mean()),
            drafts=int(draft.sum()), solved=int(final.sum()), repairs=int((y > 0).sum()),
            spoils=int((y < 0).sum()), uniform=estimate(y.mean(1)), id_all=id_all,
            id_all_targets=n * 3 * 3, blank_fixed=estimate(blank.mean(0)))
        values = {}
        for signal, key in (('feeling', 'request'), ('verdict', 'requestv')):
            post = decisions(t, peer, signal, key)
            result[signal], values[signal] = evaluate(post, y, rules, support, relaxed)
        result['primary'] = {k: estimate(values['feeling'][k], primary=True) for k in ('actual', 'lower')}
        result['feeling_minus_verdict'] = estimate(values['feeling']['actual'] - values['verdict']['actual'])
        for k, test in result['primary'].items():
            close(test['point'], result['feeling']['free'][k]['point'])
            close(test['ci'], result['feeling']['free'][k]['ci'])
        close(result['primary']['actual']['point'], result['feeling']['free']['over_local']['full']['point'])
    return out

def scale_cert(inputs, sizes):
    """Numerical cross-check of scale_bound(inputs), using only the two link arrays.

    Counts refer to single-blank displays. For each recorded percentage, replay,
    near and changed give the original rule, distance <= tolerance from its
    unslacked cutoff, and flips due to slack. min_forced, max_forced and
    undecided check strict uniqueness before slack, excluding conventional
    ties/zero gains. undecided_all includes these cases. bracket_open counts
    unslacked analytic intervals crossing the threshold. numeric_extra counts
    undecided active masks beyond these intervals (all undecided triples,
    since their nominal solver returns a point). unverified counts
    positive lower/exact or negative upper claims left open by the check.
    For triples, support_mismatch compares a direct count of eligible names
    with the recorded runner-up rule. A negative 'exact' flag by itself need
    not exclude strict uniqueness before slack.

    The primal and adversary inequalities hold in exact arithmetic. Float64
    margins and the triple solver's checked gap are numerical safeguards,
    not directed-rounding guarantees. This diagnostic never changes sizes.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.special import logsumexp, xlogy
    rule, solve3 = globals().get('em'), globals().get('forced_winner')
    if rule is None:
        try:
            import binding_rule as rule
        except ModuleNotFoundError:
            import emobind as rule
    if solve3 is None:
        try:
            from forced_winner import forced_winner as solve3
        except ModuleNotFoundError:
            from openbook import forced_winner as solve3

    def balance(s):
        # Reconstruct the nominal forecast. The certificates below do not
        # assume the returned forecast is exactly optimal or doubly stochastic.
        q = s - s.max(1, keepdims=True)
        depth = 0
        while q.min() < -32.:
            q *= .5
            depth += 1
        for k in range(depth + 1):
            if k:
                q *= 2
            q -= logsumexp(q, axis=1, keepdims=True)
            for _ in range(12):
                for axis in (2, 1):
                    q -= logsumexp(q, axis=axis, keepdims=True)
            try:
                with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
                    q = rule.cut_balance(q)
            except (ArithmeticError, np.linalg.LinAlgError):
                # The relative cut may have underflowed on a sharp matrix.
                for _ in range(128):
                    p = np.exp(q)
                    r = p.sum(2) - 1.
                    ix = np.abs(r).max(1) > 2.e-14
                    if not ix.any():
                        break
                    H = -p[ix] @ p[ix].swapaxes(1, 2)
                    j = np.arange(q.shape[1])
                    H[:, j, j] = 0.
                    H[:, j, j] = 1.e-14 - H.sum(2)
                    v = np.linalg.solve(H, -r[ix, :, None])
                    v -= v.mean(1, keepdims=True)
                    u = q[ix] + v / np.maximum(1., np.abs(v).max(1, keepdims=True))
                    q[ix] = u - logsumexp(u, axis=1, keepdims=True)
                else:
                    raise ArithmeticError('Unresolved row residual.')
        return q

    def pool(a, b):
        m = (a + b) / 2
        return np.maximum(0., xlogy(a, a / m) + xlogy(b, b / m))

    def count(x):
        return int(np.count_nonzero(x))

    def check(s, n, record, tol, zero):
        # Same consecutive partitions and item order as in scale_bound.
        ix = np.arange(s.shape[1]).reshape(-1, n)
        x = s[:, ix[:, :, None], ix[:, None, :]].reshape(-1, n, n)
        x = np.repeat(x, n, axis=0)
        row = np.arange(len(x))
        blank = row % n
        x[row, :, blank] = 0.
        logl = x - logsumexp(x, axis=1, keepdims=True)
        q = balance(x)
        Q = np.exp(q)
        C = np.maximum(0., (Q * (q - logl)).sum((1, 2)) / n)
        best = np.sort(q[row, :, blank], axis=1)[:, -2:]
        tie = best[:, 1] - best[:, 0] < 1.e-10
        active = (C > zero) & ~tie
        b, a = np.exp(best).T
        u = np.log1p(a - b) / n
        nominal_lo = np.maximum(0., C - u)
        nominal_hi = np.maximum(nominal_lo, C - pool(a, b) / n)

        # g(Q) <= C* <= KL(B || L)/n. For column-stochastic Q with
        # row sums r, adding row deficits uniformly makes B doubly stochastic.
        logq = q - logsumexp(q, axis=1, keepdims=True)
        Q = np.exp(logq)
        r = Q.sum(2, keepdims=True)
        h = np.maximum(1., r.max(1, keepdims=True))
        B = (Q + (h - r) / n) / h
        residual = max(float(np.max(np.abs(B.sum(k) - 1.))) for k in (1, 2))
        if residual > 1.e-12 or B.min() < 0.:
            raise ArithmeticError('Invalid numerical adversary.')
        err = 128 * np.finfo(float).eps * n * (1 + np.max(np.abs(logq) + np.abs(logl), (1, 2)))
        primal = np.array([m[linear_sum_assignment(m)].mean() for m in logq - logl])
        dual = (xlogy(B, B) - B * logl).sum((1, 2)) / n
        cmin, cmax = np.maximum(0., primal - err), dual + err
        # Making Q's top two tie gives a feasible alternative. Under B
        # at least one of two distinct leaders incurs the pooling cost.
        bq, aq = np.sort(Q[row, :, blank], axis=1)[:, -2:].T
        bb, ab = np.sort(B[row, :, blank], axis=1)[:, -2:].T
        low = np.maximum(0., cmin - np.log1p(aq - bq) / n - err)
        high = cmax - pool(ab, bb) / n + err
        if not np.all((cmin <= cmax) & (low <= high)):
            raise ArithmeticError('Inconsistent primal and adversary bounds.')
        result = dict(n=len(row), ties=count(tie), zero=count(C <= zero), inactive=count(~active),
                      max_residual=residual, max_guard=float(err.max()),
                      max_C_width=float((cmax - cmin).max()), levels={})
        if not abs(float(C.mean()) - record['all']['mean_gain']) <= 1.e-10:
            raise ValueError(('Mean gain', n))
        if n == 3:
            g = solve3(x)[row, :, blank]
            alt = np.sort(g, axis=1)[:, -2]
            ratio = np.divide(alt, C, out=np.ones_like(C), where=active).clip(0., 1.)
            if not abs(float(ratio.mean()) - record['all']['mean_exact']) <= 1.e-10:
                raise ValueError('Triple mean threshold disagrees.')
            result['max_optimum_error'] = float(np.max(np.abs(g.max(1) - C)))
            gap = 1.e-8 + err  # forced_winner checks the global gap for each name.
            result['triple_max_error'] = float(np.maximum.reduce(
                [low - alt, alt - high, cmin - g.max(1), g.max(1) - cmax, np.zeros_like(C)]).max())
            low, high = np.maximum(low, alt - gap), np.minimum(high, alt + gap)
            if not np.all((low <= high) & (g.max(1) >= cmin - gap) & (g.max(1) <= cmax + gap)):
                raise ArithmeticError('Triple optimum disagrees with independent bounds.')

        vis = np.arange(n)[None, :] != blank[:, None]
        distinct = (np.eye(n)[x.argmax(1)] * vis[:, :, None]).sum(1).max(1) <= 1
        sharp = distinct & np.all(~vis | (logl.max(1) >= np.log(.99)), axis=1)
        for level in record['all']['forced']:
            rho = int(level) / 100.
            f = C * rho
            cut = dict(lower=nominal_hi, upper=nominal_lo)
            if n == 3:
                cut['exact'] = alt
            flags = {k: active & (v < f + (tol if k == 'upper' else -tol)) for k, v in cut.items()}
            for tag, mask in [('all', np.ones_like(active)), ('sharp', sharp), ('rest', ~sharp)]:
                ref = record[tag]
                if count(mask) != ref['n']:
                    raise ValueError(('Mask count', n, tag))
                for k, flag in flags.items():
                    if mask.any() and not abs(100 * flag[mask].mean() - ref['forced'][level][k]) <= 1.e-8:
                        raise ValueError(('Replay disagrees', n, tag, level, k))
            yes, no = high < rho * cmin, low >= rho * cmax
            unknown = ~(yes | no)
            open_interval = (nominal_lo < f) & (nominal_hi >= f)
            missing = (flags['lower'] & ~yes) | (active & ~flags['upper'] & ~no)
            if n == 3:
                missing |= flags['exact'] & ~yes
            result['levels'][level] = dict(
                replay={k: count(v) for k, v in flags.items()},
                near={k: count(active & (np.abs(v - f) <= tol)) for k, v in cut.items()},
                changed={k: count(flags[k] ^ (active & (v < f))) for k, v in cut.items()},
                min_forced=count(active & yes), max_forced=count(active & ~no),
                undecided=count(active & unknown), undecided_all=count(unknown),
                bracket_open=count(active & open_interval),
                numeric_extra=count(active & unknown & ((n == 3) | ~open_interval)),
                unverified=count(missing))
            if n == 3:
                unique = (g >= f[:, None] - tol).sum(1) == 1
                result['levels'][level]['support_mismatch'] = count(unique ^ flags['exact'])
        return result

    out = {}
    for t in ('25', '3'):
        ref = sizes[t]
        S = rule.scores(inputs['link' + t]).mean(-1)
        if S.ndim != 3 or S.shape[1:] != (24, 24) or not np.isfinite(S).all():
            raise ValueError('Expected finite square 24-item blocks.')
        out[t] = {str(n): check(S, n, ref['sizes'][str(n)], ref['tolerance'], ref['zero_tolerance'])
                  for n in (3, 4, 6, 8)}
    return out

def onepass(openbook, scale=None, human=None):
    """Single-row rescaling for a uniform blank, with an offline audit.

    The two link dictionaries have keys link25 and link3 without prefixes.
    Optional human['25'] and human['3'] are already unnormalized S matrices,
    alternating positive and negative groups. No key, report or outcome enters.
    Branch is the event of unique, distinct visible local winners. Coverage
    uses ALL masks, branch_coverage conditions on that event. Rates are in
    percent. Error counts concern the theorem, not authorship accuracy.

    The first certificate controls the fallback. The other two test independent
    claims about all .90-retaining forecasts and this forecast's own score.
    All three apply to complete sets of columns. Gains and slack are per
    message in nats. The audit solves every mask, including abstentions.
    Inject after em and forced_winner, just as for early_stop.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.special import logsumexp, softmax, xlogy

    rule = globals().get('em')
    triple = globals().get('forced_winner')
    if rule is None:
        import binding_rule as rule
    if triple is None:
        from forced_winner import forced_winner as triple

    rho, slack, zero, tie = .90, 1.e-7, 1.e-10, 1.e-10
    tests = ('same', 'forced', 'retained')

    # Shared validation fit and reference solver from early_stop, inlined
    # to keep this function usable in the standalone anonymous replay.
    def count(mask):
        return int(np.count_nonzero(mask))

    def check(x, name, limit=1.e-9):
        worst = float(np.max(np.abs(x)))
        if not np.isfinite(worst) or worst > limit:
            raise ArithmeticError((name, worst, limit))
        return worst

    def scores(data, tag, shape):
        z = np.asarray(data['link' + tag], dtype=np.float64)
        if z.shape != shape or not np.isfinite(z).all():
            raise ValueError(('Expected finite link logits', tag, shape))
        return rule.scores(z).mean(-1)

    def col(x):
        return x - logsumexp(x, axis=1, keepdims=True)

    def cycle(x):
        return col(x - logsumexp(x, axis=2, keepdims=True))

    def fit(x):
        # Same complete, unmasked validation NLL and endpoints as real_prob.
        ii = np.arange(3)
        d = x - x[:, ii, ii][:, None, :]
        if not d.any():
            return 1.

        def grad(t):
            return (softmax(t * d, axis=1) * d).sum(1).mean()

        lo, hi = .01, 5.
        if grad(lo) >= 0.:
            return lo
        if grad(hi) <= 0.:
            return hi
        for _ in range(64):
            mid = (lo + hi) / 2.
            if grad(mid) < 0.:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.

    def absolute_balance(q):
        # For nearly disconnected matrices relative cut residuals can
        # underflow. Damped Newton on row offsets retains all log entries.
        n = q.shape[1]
        j = np.arange(n)
        for _ in range(128):
            p = np.exp(q)
            r = p.sum(2) - 1.
            use = np.abs(r).max(1) > 2.e-14
            if not use.any():
                return q
            p = p[use]
            H = -p @ p.swapaxes(1, 2)
            H[:, j, j] = 0.
            H[:, j, j] = 1.e-14 - H.sum(2)
            v = np.linalg.solve(H, -r[use, :, None])
            v -= v.mean(1, keepdims=True)
            v /= np.maximum(1., np.abs(v).max(1, keepdims=True))
            q[use] = col(q[use] + v)
        raise ArithmeticError('Unresolved reference row masses.')

    def reference(x):
        # Independent continuation solve, separate from the proposed rescaling.
        z = x - x.max(1, keepdims=True)
        depth = 0
        while z.min() < -32.:
            z *= .5
            depth += 1
        for stage in range(depth + 1):
            z = col(2. * z if stage else z)
            for _ in range(12):
                z = cycle(z)
            try:
                with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
                    z = rule.cut_balance(z)
            except (ArithmeticError, np.linalg.LinAlgError):
                z = absolute_balance(z)
        return col(z)

    def primal(q, l):
        # Check the common score independently against a worst permutation.
        delta = q - l
        check(delta - delta[:, :1, :] - delta[:, :, :1] + delta[:, :1, :1],
              'nonadditive log offsets')
        g = np.array([v[linear_sum_assignment(v)].mean() for v in delta])
        check(g - delta.mean((1, 2)), 'minimum permutation score')
        return g

    def propose(l, blank):
        # This is the entire shortcut. Neither the exact optimum nor its
        # adversary bounds enter the three decisions.
        N, n = l.shape[:2]
        visible = blank[:, None] != np.arange(n)
        best = l.max(1)
        ties = ((best[:, None, :] - l < tie).sum(1) > 1) & visible
        ambiguous = ties.any(1)
        winners = l.argmax(1)
        counts = (np.eye(n, dtype=int)[winners] * visible[:, :, None]).sum(1)
        collision = ~ambiguous & (counts.max(1) > 1)
        idx = np.flatnonzero(~(ambiguous | collision))
        row = np.arange(len(idx))
        vis = visible[idx]
        left = counts[idx].argmin(1)
        perm = winners[idx].copy()
        perm[row, blank[idx]] = left
        ell = -np.sum(best[idx] * vis, axis=1)
        U = np.log(n) + ell
        # A log sum avoids rounding e to zero for sharply peaked columns.
        leak = l[idx, left, :]
        log_e = logsumexp(np.where(vis, leak, -np.inf), axis=1)
        shift = .5 * (np.log(n - 1.) - log_e)
        z = l[idx].copy()
        z[row, left, :] += shift[:, None]
        normal = logsumexp(z, axis=1)
        q = z - normal[:, None, :]
        # B = shift - sum(normal). Evaluate the blank contribution before
        # subtracting the visible terms to avoid cancellation at large shift.
        B = np.log(n) - np.logaddexp(0., np.log(n - 1.) - shift) - (normal * vis).sum(1)
        other = (U - np.log(2.)) / n
        flags = dict(same=B / n > other + slack,
                     forced=rho * B / n > other + slack,
                     retained=B / n >= rho * U / n + slack)
        return ambiguous, collision, idx, perm, q, B / n, U / n, other, flags

    def audit_reference(x, l):
        # Independently bracket C by a worst permutation and by an exactly
        # feasible row-deficit adjustment in real arithmetic. These are
        # numerical checks with a guard, not directed interval arithmetic.
        n = x.shape[1]
        A = reference(x)
        p = np.exp(A)
        check(p.sum(1) - 1., 'optimal columns', 1.e-12)
        check(p.sum(2) - 1., 'optimal rows')
        C = np.maximum(0., (p * (A - l)).sum((1, 2)) / n)
        lo = np.maximum(0., primal(A, l))
        r = p.sum(2, keepdims=True)
        h = r.max(1, keepdims=True)
        D = (p + (h - r) / n) / h
        for k in (1, 2):
            check(D.sum(k) - 1., 'adversary margins', 1.e-12)
        hi = (xlogy(D, D) - D * l).sum((1, 2)) / n
        check(C - lo, 'converged score', 1.e-8)
        check(hi - lo, 'optimum bracket', 1.e-8)
        leaders = A.max(1, keepdims=True) - A < tie
        gamma = None
        if n == 3:
            gamma = triple(x)
            check(gamma.max(1) - C[:, None], 'per-column optimum', 1.e-8)
        return leaders, C, lo, hi, gamma

    def evaluate(scores, size, t, split=False):
        ix = np.arange(scores.shape[1]).reshape(-1, size)
        grouped = scores[:, ix[:, :, None], ix[:, None, :]].reshape(-1, size, size)
        x = np.repeat(t * grouped, size, axis=0)
        row = np.arange(len(x))
        blank = row % size
        x[row, :, blank] = 0.
        l = col(x)
        ambiguous, collision, idx, perm, q, g, upper, other, flags = propose(l, blank)

        # Everything below this point is offline. Verify all possible
        # winners of every column, not only the name assigned to the blank.
        opt, C, lo, hi, gamma = audit_reference(x, l)
        branch = ~(ambiguous | collision)
        total = len(x)
        passed = {key: np.zeros(total, bool) for key in tests}
        errors = {key: np.zeros(total, bool) for key in tests}
        agreement = np.zeros(total, bool)
        used = opt.copy()
        if len(idx):
            cols = np.arange(size)
            if not np.all(np.sort(perm, axis=1) == cols):
                raise ArithmeticError('Invalid completion of visible winners.')
            specified = np.eye(size, dtype=bool)[perm].swapaxes(1, 2)
            # A maximum-weight assignment has to select every unique
            # visible maximum since the completion attains all of them.
            hard = np.array([linear_sum_assignment(-m.T)[1] for m in l[idx]])
            if not np.array_equal(perm, hard):
                raise ArithmeticError('Completion differs from the best permutation.')
            check(np.exp(q).sum(1) - 1., 'proposal columns', 1.e-12)
            worst = primal(q, l[idx])
            check(g - worst, 'analytic sum of offsets')
            # Test the completing permutation directly as adversary. A
            # competing (even tied) name caps a selected entry at one half.
            exact_u = -np.where(specified, l[idx], 0.).sum((1, 2)) / size
            check(upper - exact_u, 'permutation upper bound')
            cap = exact_u - np.log(2.) / size
            check(other - cap, 'wrong-leader bound')
            check(np.maximum(g - C[idx], 0.), 'proposal above optimum', 1.e-8)
            check(np.maximum(C[idx] - upper, 0.), 'optimum above permutation', 1.e-8)
            agreement[idx] = (opt[idx] == specified).all((1, 2))
            qtops = q.max(1, keepdims=True) - q < tie
            wrong = ~agreement[idx] | ~(qtops == specified).all((1, 2))
            fail = dict(same=wrong | (worst <= cap) | (lo[idx] <= cap),
                        forced=wrong | (rho * lo[idx] <= cap),
                        retained=worst < rho * hi[idx])
            if gamma is not None:
                # The constrained triple solver checks an independent global
                # bound within 1e-8 for every alternative, including ties.
                competitor = np.where(specified, -np.inf, gamma[idx]).max((1, 2))
                check(np.maximum(competitor - cap, 0.), 'alternate leader above cap', 1.e-8)
                fail['same'] |= competitor + 1.e-8 >= lo[idx]
                fail['forced'] |= competitor + 1.e-8 >= rho * lo[idx]
            if np.any(flags['forced'] & ~flags['same']):
                raise ArithmeticError('A forced permutation was not certified.')
            for key in tests:
                passed[key][idx] = flags[key]
                errors[key][idx] = flags[key] & fail[key]
                if errors[key].any():
                    raise ArithmeticError(('False one-pass certificates', key, count(errors[key])))
            used[idx[flags['same']]] = specified[flags['same']]
        hybrid_bad = (used != opt).any((1, 2))
        if hybrid_bad.any():
            raise ArithmeticError('Certified shortcut plus fallback differs from exact decisions.')
        ties = opt.sum(1) > 1
        if gamma is not None:
            forced_all = (np.sort(gamma, axis=1)[:, -2, :].max(1) < rho * C - slack)
            forced_all &= (C > zero) & ~ties.any(1)

        def summary(mask):
            n = count(mask)
            m = count(branch & mask)
            if n != m + count(ambiguous & mask) + count(collision & mask):
                raise ArithmeticError('Incomplete partition of masked groups.')
            def fraction(k):
                return 100. * k / n
            def conditional(k):
                return 100. * k / m if m else None
            abstain = count(mask & ~passed['same'])
            match = count(mask & agreement)
            rec = dict(n=n, groups=n // size, size=size, t=float(t), branch=m,
                       branch_pct=fraction(m), visible_ties=count(mask & ambiguous),
                       collisions=count(mask & collision), zero=count(mask & (C <= zero)),
                       ties=count(mask & ties.any(1)), blank_ties=count(mask & ties[row, blank]),
                       branch_agree=match, branch_agreement=conditional(match),
                       fallback=abstain, fallback_pct=fraction(abstain),
                       hybrid_errors=count(mask & hybrid_bad), C=float(C[mask].mean()),
                       max_reference_width=float(np.abs(hi[mask] - lo[mask]).max()))
            if gamma is not None:
                rec['exact_forced'] = count(mask & forced_all)
            for key in tests:
                k = count(mask & passed[key])
                rec[key] = dict(passed=k, coverage=fraction(k), branch_coverage=conditional(k),
                                unresolved=n - k, unresolved_pct=fraction(n - k),
                                errors=count(mask & errors[key]))
            return rec

        all_masks = np.ones(total, bool)
        if split:
            positive = (row // size) % 2 == 0
            return dict(all=summary(all_masks), positive=summary(positive), negative=summary(~positive))
        return summary(all_masks)

    results = dict(rho=rho, tolerance=slack, zero_tolerance=zero, tie_tolerance=tie, openbook={})
    if scale is not None:
        results['scale'] = {}
    if human is not None:
        results['human'] = {}
    for tag in ('25', '3'):
        links = scores(openbook, tag, (332, 3, 3, 2, 2))
        validation, test = links[:166], links[166:]
        beta = fit(validation)
        jj = np.arange(3)
        if col(beta * validation)[:, jj, jj].mean() + 1.e-10 < col(validation)[:, jj, jj].mean():
            raise ArithmeticError('Fitted validation NLL exceeds the raw baseline.')
        results['openbook'][tag] = dict(raw=evaluate(test, 3, 1.),
                                        calibrated=evaluate(test, 3, beta))
        if scale is not None:
            blocks = scores(scale, tag, (98, 24, 24, 2, 2))
            results['scale'][tag] = {str(n): evaluate(blocks, n, 1.) for n in (3, 4, 6, 8)}
        if human is not None:
            s = np.asarray(human[tag], dtype=np.float64)
            if s.shape != (256, 3, 3) or not np.isfinite(s).all():
                raise ValueError(('Expected 256 finite human score matrices', tag))
            results['human'][tag] = evaluate(s, 3, 1., split=True)
    return results

def real_prob(d):
    """Conditional descriptive estimates on 166 test triples, given fitted t.

    Rates are percentages. Values count net corrections, repairs or new errors
    per 100 requests. Score gains, tolerance and NLL use nats per message.
    All signed choices and outcomes stay fixed across assignment rules.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, softmax

    n, seed, draws = 166, 27123161, 10000
    rho, tol, zero = .90, 1.e-7, 1.e-10
    steps = (1, 5, 20, 100)
    ix, name = np.arange(3 * n), np.arange(3)
    group, blank = np.divmod(ix, 3)
    match = np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    spare = ((name[None, None, :] != name[:, None, None]) &
             (name[None, None, :] != name[None, :, None])).astype(float)
    spare /= spare.sum(2, keepdims=True)

    def array(key, shape):
        x = np.asarray(d[key], dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(('Expected finite OpenBookQA logits or keys', key, shape))
        return x

    def close(x, y, atol=1.e-10):
        np.testing.assert_allclose(x, y, atol=atol, rtol=0.)

    def column(x):
        return x - logsumexp(x, axis=1, keepdims=True)

    def row(x):
        return x - logsumexp(x, axis=2, keepdims=True)

    def nll(x):
        return -column(x)[:, name, name].mean(1)

    def fit(validation):
        # Only complete validation links and the known owner index enter.
        # Centering each column at its true logit stabilizes the derivative.
        delta = validation - validation[:, name, name][:, None, :]
        if not delta.any():
            return 1.
        def grad(t):
            return (softmax(t * delta, axis=1) * delta).sum(1).mean()
        lo, hi = .01, 5.
        if grad(lo) >= 0.:
            return lo
        if grad(hi) <= 0.:
            return hi
        for _ in range(64):
            t = (lo + hi) / 2.
            if grad(t) < 0.:
                lo = t
            else:
                hi = t
        return (lo + hi) / 2.

    def geometry(links, t):
        validation, test = t * links[:n], t * links[n:]
        s = test[group].copy()
        s[ix, :, blank] = 0.
        L = column(s)
        visible = name[None, :] != blank[:, None]
        visible_nll = -L[:, name, name][visible].reshape(n, 6).mean(1)
        held = nll(test)
        close(visible_nll, held)
        logs = dict(local=L, row=column(row(s)))
        # Every run starts from the same column probabilities L. Store
        # snapshots after full row-then-column cycles, without early stopping.
        z = L
        for k in range(1, max(steps) + 1):
            z = column(row(z))
            if k in steps:
                logs[str(k)] = z
        try:
            with np.errstate(invalid='raise', divide='raise', over='raise', under='ignore'):
                A = em.cut_balance(z.copy())
        except (ArithmeticError, np.linalg.LinAlgError):
            A = st.bal(s)
        logs['joint'] = A
        P = np.exp(A)
        close(P.sum(2), 1., 1.e-8)
        close(P.sum(1), 1.)
        C = np.maximum(0., (P * (A - L)).sum((1, 2)) / 3.)
        gains, votes = {}, {}
        for rule, q in logs.items():
            close(np.exp(q).sum(1), 1.)
            six = np.einsum('bij,kij->bk', q - L, match) / 3.
            g = gains[rule] = six.min(1)
            if not np.all(g <= C + tol):
                raise ArithmeticError('A forecast exceeds the Joint optimum.')
            if rule == 'joint':
                close(six, np.repeat(C[:, None], 6, axis=1), 1.e-8)
            votes[rule] = em.vote(q, axis=1)
        # Fill and Hard are assignment decisions only. No log score is
        # assigned to either. Fill leaves both visible local choices intact.
        util = np.einsum('bij,kij->bk', s, match)
        votes['hard'] = np.einsum('bk,kij->bij', em.vote(util, axis=1), match)
        local = votes['local']
        u, w = local[ix, :, (blank + 1) % 3], local[ix, :, (blank + 2) % 3]
        votes['fill'] = local.copy()
        votes['fill'][ix, :, blank] = np.einsum('bi,bj,ijk->bk', u, w, spare)
        close(local[ix, :, blank], 1. / 3.)
        for v in votes.values():
            close(v.sum(1), 1.)
        gamma = forced_winner(s)
        close(gamma.max(1), np.repeat(C[:, None], 3, axis=1), tol)
        support = gamma >= rho * C[:, None, None] - tol
        if not np.all(support | (votes['joint'] == 0.)):
            raise ArithmeticError('Joint winner missing from the .90 support.')
        ties = (votes['joint'][ix, :, blank] > 0.).sum(1) > 1
        active = (C > zero) & ~ties
        alt = np.sort(gamma[ix, :, blank], axis=1)[:, 1]
        critical = np.divide(alt, C, out=np.ones_like(C), where=active).clip(0., 1.)
        fixed = active & (alt < rho * C - tol)
        np.testing.assert_array_equal(fixed, support[ix, :, blank].sum(1) == 1)
        return dict(t=float(t), nll_validation=float(nll(validation).mean()),
                    nll_test=float(held.mean()), nll_visible=float(visible_nll.mean()),
                    C=float(C.mean()), zero=int((C <= zero).sum()), ties=int(ties.sum()),
                    kappa=dict(zip(('q25', 'median', 'q75'),
                                   np.quantile(critical, [.25, .50, .75]).tolist()))), (
                    votes, gains, C, support, fixed, held)

    # Fit both readers and freeze attribution before reading reports, choices,
    # answer keys, drafts or solver logits. The test split never enters fit().
    sources = {}
    for t in ('25', '3'):
        links = em.scores(array('link' + t, (2 * n, 3, 3, 2, 2))).mean(-1)
        beta = fit(links[:n])
        sources[t] = dict(raw=geometry(links, 1.), calibrated=geometry(links, beta))
        if sources[t]['calibrated'][0]['nll_validation'] > sources[t]['raw'][0]['nll_validation'] + 1.e-10:
            raise ArithmeticError('Validation NLL greater than the unscaled baseline.')

    # Every interval uses the same draws. The units are triples with all
    # their masks, never independent masks, headings or individual requests.
    ids = np.random.default_rng(seed).integers(n, size=(draws, n), dtype=np.int32)
    freq = np.zeros((draws, n))
    np.add.at(freq, (np.arange(draws)[:, None], ids), 1.)
    gold = array('gold', (6 * n,))[3 * n:]
    if not np.isin(gold, np.arange(4)).all():
        raise ValueError('Unexpected answer key.')
    draft = (array('draft', (6 * n, 4))[3 * n:].argmax(1) == gold).astype(int)

    def reader(t, peer):
        bits = (em.scores(array('opinion' + peer, (6 * n, 4, 2, 2))[3 * n:, 0])
                .mean(-1) > 0.).astype(int).reshape(n, 3)
        request = st.read(array('choice' + t, (2 * n, 4, 8, 3, 3))[n:, 0])
        j, mixed, actions = st.decision(bits, request, None)
        odd, different = j[group], mixed[group]
        choice = actions['free'][group]
        close(choice.sum(-1), 1.)
        solved = (array('expert' + t, (6 * n, 4))[3 * n:].argmax(1) == gold).astype(int)
        y = (solved - draft).reshape(n, 3)[group]
        value = (choice * y[:, None, :]).sum(2)
        pending = {False: [], True: []}

        def estimate(x, minority=False, scale=100.):
            z = np.asarray(x, dtype=float).reshape(n, -1).mean(1) * scale
            if not np.isfinite(z).all():
                raise ArithmeticError('Nonfinite estimate.')
            keep = mixed if minority else np.ones(n, bool)
            if not keep.any():
                return None
            leaf = dict(point=float(z[keep].mean()), n=int(keep.sum()))
            pending[minority].append((leaf, z))
            return leaf

        def evaluate(summary, frozen):
            votes, gains, C, support, fixed, held = frozen
            target = support[ix, :, odd]
            joint = votes['joint']
            net, repair, spoil, records = {}, {}, {}, {}
            for key, w in votes.items():
                credit = w[ix, :, odd]
                p = (credit[:, :, None] * choice).sum(1)
                close(p.sum(1), 1.)
                close(p[~different], choice[~different, 0])
                repair[key] = (p * (y > 0)).sum(1)
                spoil[key] = (p * (y < 0)).sum(1)
                net[key] = repair[key] - spoil[key]
                close(net[key], (credit * value).sum(1))
                # The minority index is arbitrary on unanimous messages.
                net[key][~different] = value[~different, 0]
                agree = (w == joint).all(1)
                records[key] = dict(net=estimate(net[key]), repair=estimate(repair[key]),
                    spoil=estimate(spoil[key]), id=estimate(credit[ix, odd], True),
                    agree_all=estimate(agree), agree_blank=estimate(agree[ix, blank]),
                    agree_mixed=estimate(agree[ix, odd], True))

            base = net['local']
            actual = net['joint'] - base
            lo = np.where(target, value, np.inf).min(1) - base
            hi = np.where(target, value, -np.inf).max(1) - base
            unrestricted_lo = value.min(1) - base
            unrestricted_hi = value.max(1) - base
            if not (np.all(lo <= actual + 1.e-10) and np.all(hi >= actual - 1.e-10)):
                raise ArithmeticError('Joint outside the target-wise outer bounds.')
            close(actual[~different], 0.)
            close(lo[~different], 0.)
            close(hi[~different], 0.)
            paired = dict(actual=actual, lower=lo, upper=hi, blank_forced=fixed.astype(float))
            for key, rec in records.items():
                effect = net[key] - base
                rec.update(over_local=estimate(effect), joint_minus=estimate(net['joint'] - net[key]),
                           repair_over_local=estimate(repair[key] - repair['local']),
                           spoil_over_local=estimate(spoil[key] - spoil['local']))
                if key not in gains:
                    continue
                g = gains[key]
                margin = g - rho * C
                passed, certified = margin >= 0., margin >= tol
                fail = ~certified
                if not np.all(support[certified] | (votes[key][certified] == 0.)):
                    raise ArithmeticError('A certified panel picked an excluded leader.')
                # A failed or borderline panel gets no restriction on its
                # author. Keep its contribution in the all-test denominator.
                low = np.where(certified, lo, unrestricted_lo)
                high = np.where(certified, hi, unrestricted_hi)
                if not (np.all(low <= effect + 1.e-10) and np.all(high >= effect - 1.e-10)):
                    raise ArithmeticError('Finite-iteration decision outside the conservative range.')
                rec.update(g_mean=float(g.mean()), g_min=float(g.min()),
                           negative=estimate(g < 0.), negative_tol=estimate(g < -tol),
                           retained=estimate(passed), certified=estimate(certified),
                           n_retained=int(passed.sum()), n_uncertified=int(fail.sum()),
                           near=int((np.abs(margin) <= tol).sum()),
                           conservative_lower=estimate(low), conservative_upper=estimate(high),
                           fail_lower=estimate(np.where(fail, low, 0.)),
                           fail_upper=estimate(np.where(fail, high, 0.)),
                           fail_actual=estimate(np.where(fail, effect, 0.)))
                if key in tuple(map(str, steps)):
                    paired[key] = dict(retained=passed.astype(float), actual=effect,
                                       conservative_lower=low)
            summary.update(blank_forced=estimate(fixed), n_blank_forced=int(fixed.sum()),
                           mixed_forced=estimate(target.sum(1) == 1, True),
                           lower=estimate(lo), upper=estimate(hi), actual=estimate(actual),
                           rules=records)
            return summary, paired, C, held

        out = dict(n=n, panels=3 * n, all_columns=9 * n, mixed=int(mixed.sum()),
                   mixed_panels=3 * int(mixed.sum()), seed=seed, rho=rho, tolerance=tol)
        out['raw'], raw, c0, held0 = evaluate(*sources[t]['raw'])
        out['calibrated'], cal, c1, held1 = evaluate(*sources[t]['calibrated'])
        change = dict(C=estimate(c1 - c0, scale=1.), nll_test=estimate(held1 - held0, scale=1.))
        for key, z in raw.items():
            if isinstance(z, dict):
                change[key] = {k: estimate(cal[key][k] - z[k]) for k in z}
            else:
                change[key] = estimate(cal[key] - z)
        out['calibrated_minus_raw'] = change
        for minority, items in pending.items():
            if not items:
                continue
            F = freq[:, mixed] if minority else freq
            den = F.sum(1)
            valid = den > 0.
            for start in range(0, len(items), 64):
                batch = items[start:start + 64]
                x = np.column_stack([z for _, z in batch])
                values = (F @ (x[mixed] if minority else x))[valid] / den[valid, None]
                limits = np.quantile(values, [.025, .975], axis=0)
                for i, (leaf, _) in enumerate(batch):
                    leaf.update(ci=limits[:, i].tolist(), draws=int(valid.sum()))
        return out

    return {t: reader(t, peer) for t, peer in [('25', '3'), ('3', '25')]}

def early_stop(openbook, scale=None):
    """Audit stopping certificates using only the two sets of link logits.

    Inputs contain link25 and link3 without dataset prefixes. Each entry of
    rounds compares the current iterate and the union of tests up to that
    checkpoint. Rates are percentages of ALL single-blank masks. A first
    pass refers to the first inspected checkpoint, not the first possible
    iteration. Gains and bounds are in nats per message.

    The fixed path never uses a true assignment, a converged scaling or the
    held-out answer key. Validation alone uses known order to fit one slope.
    The independent audit runs *after* all four forecasts. This measures
    coverage, not elapsed time, prompt savings or correctness of authorship.
    For the anonymous program include this function after em and forced_winner.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.special import logsumexp, softmax, xlogy

    rule = globals().get('em')
    triple = globals().get('forced_winner')
    if rule is None:
        import binding_rule as rule
    if triple is None:
        from forced_winner import forced_winner as triple

    steps = (1, 5, 20, 100)
    rho, slack, zero, tie = .9, 1.e-7, 1.e-10, 1.e-10
    tests = ('same', 'forced', 'retained')

    def count(mask):
        return int(np.count_nonzero(mask))

    def check(x, name, limit=1.e-9):
        worst = float(np.max(np.abs(x)))
        if not np.isfinite(worst) or worst > limit:
            raise ArithmeticError((name, worst, limit))
        return worst

    def scores(data, tag, shape):
        z = np.asarray(data['link' + tag], dtype=np.float64)
        if z.shape != shape or not np.isfinite(z).all():
            raise ValueError(('Expected finite link logits', tag, shape))
        return rule.scores(z).mean(-1)

    def col(x):
        return x - logsumexp(x, axis=1, keepdims=True)

    def cycle(x):
        return col(x - logsumexp(x, axis=2, keepdims=True))

    def fit(x):
        # Same complete, unmasked validation NLL and endpoints as real_prob.
        ii = np.arange(3)
        d = x - x[:, ii, ii][:, None, :]
        if not d.any():
            return 1.

        def grad(t):
            return (softmax(t * d, axis=1) * d).sum(1).mean()

        lo, hi = .01, 5.
        if grad(lo) >= 0.:
            return lo
        if grad(hi) <= 0.:
            return hi
        for _ in range(64):
            mid = (lo + hi) / 2.
            if grad(mid) < 0.:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.

    def bounds(q, l, blank):
        # q and l are LOG probabilities, each normalized by column. Every
        # permutation uses each additive row and column offset exactly once.
        n = l.shape[1]
        g = (q - l).mean((1, 2))
        p = np.exp(q)
        r = p.sum(2, keepdims=True)
        h = r.max(1, keepdims=True)
        B = (p + (h - r) / n) / h
        U = (xlogy(B, B) - B * l).sum((1, 2)) / n
        bcol = B[np.arange(len(B)), :, blank]
        b, a = np.sort(bcol, axis=1)[:, -2:].T
        m = (a + b) / 2.
        d = np.maximum(0., xlogy(a, a / m) + xlogy(b, b / m))
        return g, B, U, U - d / n

    def path(l, blank):
        # All three decisions depend only on the current iterate and L.
        q = l
        saved = {}
        for k in range(1, steps[-1] + 1):
            q = cycle(q)
            if k in steps:
                g, B, U, other = bounds(q, l, blank)
                flags = dict(same=g > other + slack,
                             forced=rho * g > other + slack,
                             retained=g >= rho * U + slack)
                saved[k] = q, g, B, U, other, flags
        return saved

    def absolute_balance(q):
        # For nearly disconnected matrices relative cut residuals can
        # underflow. Damped Newton on row offsets retains all log entries.
        n = q.shape[1]
        j = np.arange(n)
        for _ in range(128):
            p = np.exp(q)
            r = p.sum(2) - 1.
            use = np.abs(r).max(1) > 2.e-14
            if not use.any():
                return q
            p = p[use]
            H = -p @ p.swapaxes(1, 2)
            H[:, j, j] = 0.
            H[:, j, j] = 1.e-14 - H.sum(2)
            v = np.linalg.solve(H, -r[use, :, None])
            v -= v.mean(1, keepdims=True)
            v /= np.maximum(1., np.abs(v).max(1, keepdims=True))
            q[use] = col(q[use] + v)
        raise ArithmeticError('Unresolved reference row masses.')

    def reference(x):
        # Independent continuation solve, with no reuse of path snapshots.
        z = x - x.max(1, keepdims=True)
        depth = 0
        while z.min() < -32.:
            z *= .5
            depth += 1
        for stage in range(depth + 1):
            z = col(2. * z if stage else z)
            for _ in range(12):
                z = cycle(z)
            try:
                with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
                    z = rule.cut_balance(z)
            except (ArithmeticError, np.linalg.LinAlgError):
                z = absolute_balance(z)
        return col(z)

    def primal(q, l):
        # Check the common score independently against a worst permutation.
        delta = q - l
        check(delta - delta[:, :1, :] - delta[:, :, :1] + delta[:, :1, :1],
              'nonadditive log offsets')
        g = np.array([v[linear_sum_assignment(v)].mean() for v in delta])
        check(g - delta.mean((1, 2)), 'minimum permutation score')
        return g

    def validate(q, l, blank, B, U, other):
        n = l.shape[1]
        check(np.exp(q).sum(1) - 1., 'forecast columns', 1.e-12)
        if np.min(B) < 0.:
            raise ArithmeticError('Negative adversary mass.')
        residual = max(check(B.sum(k) - 1., 'adversary margins', 1.e-12) for k in (1, 2))
        low = primal(q, l)
        # The dual gap is KL(B || Q)/n. Recompute the alternative upper
        # bound by scoring B against a forecast tying its two leading names.
        div = (xlogy(B, B) - B * q).sum((1, 2)) / n
        check(U - low - div, 'primal-dual identity')
        check(np.minimum(div, 0.), 'negative divergence')
        alt = B.copy()
        row = np.arange(len(B))
        col_b = B[row, :, blank]
        a, b = np.argsort(col_b, axis=1)[:, -2:].T
        m = .5 * (col_b[row, a] + col_b[row, b])
        alt[row, a, blank] = m
        alt[row, b, blank] = m
        check((xlogy(B, alt) - B * l).sum((1, 2)) / n - other,
              'pooled alternative score')
        # L itself permits every leader in the uniform missing column.
        check(np.minimum(other, 0.), 'negative bound for a feasible alternative')
        return low, residual

    def summarize(flag, seen, bad):
        total = len(flag)
        now, first = count(flag), count(flag & ~seen)
        seen |= flag
        by = count(seen)
        errors = count(flag & bad)
        if errors:
            raise ArithmeticError(('False stopping certificates', errors))
        return dict(passed=now, coverage=100. * now / total, unresolved=total - now,
                    unresolved_pct=100. * (total - now) / total, first=first,
                    cumulative_passed=by, cumulative_coverage=100. * by / total,
                    cumulative_unresolved=total - by,
                    cumulative_unresolved_pct=100. * (total - by) / total, errors=errors)

    def evaluate(scores, size, t):
        # Order panels by block, contiguous group and omitted column.
        ix = np.arange(scores.shape[1]).reshape(-1, size)
        grouped = scores[:, ix[:, :, None], ix[:, None, :]].reshape(-1, size, size)
        x = np.repeat(t * grouped, size, axis=0)
        row = np.arange(len(x))
        blank = row % size
        x[row, :, blank] = 0.
        l = col(x)
        saved = path(l, blank)

        # From here on everything is offline verification. Bracket C via
        # a feasible permutation game and a feasible doubly stochastic B.
        A = reference(x)
        p = np.exp(A)
        check(p.sum(2) - 1., 'reference rows', 1.e-9)
        C = np.maximum(0., (p * (A - l)).sum((1, 2)) / size)
        _, D, hi, ref_other = bounds(A, l, blank)
        lo, residual = validate(A, l, blank, D, hi, ref_other)
        lo = np.maximum(0., lo)
        width = check(hi - lo, 'reference bracket', 1.e-8)
        check(C - lo, 'converged score', 1.e-8)
        reference_col = A[row, :, blank]
        optimal = reference_col.max(1, keepdims=True) - reference_col < tie
        tied = optimal.sum(1) != 1
        tiny = C <= zero
        answer = reference_col.argmax(1)
        out = dict(n=len(x), size=size, groups=len(grouped), t=float(t),
                   zero=count(tiny), ties=count(tied), inactive=count(tied | tiny),
                   C=float(C.mean()), max_reference_width=width,
                   max_reference_residual=residual, rounds={})
        # Raising the second probability to tie the first and normalizing
        # yields a feasible pair of leaders, hence a lower bound for gamma_2.
        b, a = np.sort(p[row, :, blank], axis=1)[:, -2:].T
        feasible = np.maximum(0., lo - np.log1p(a - b) / size)
        check(np.maximum(feasible - ref_other, 0.), 'reference alternative bracket')
        gamma2 = None
        if size == 3:
            gamma = triple(x)[row, :, blank]
            check(gamma.max(1) - C, 'constrained solver optimum', 1.e-8)
            gamma2 = np.sort(gamma, axis=1)[:, -2]
            check(np.maximum(feasible - gamma2, 0.), 'triple feasible bound', 1.e-8)
            check(np.maximum(gamma2 - ref_other, 0.), 'triple dual bound', 1.e-8)
            out['exact_forced'] = count(~(tiny | tied) & (gamma2 < rho * C - slack))

        seen = {key: np.zeros(len(x), bool) for key in tests}
        previous = np.zeros(len(x))
        for k in steps:
            q, g, B, U, other, flags = saved[k]
            low, residual = validate(q, l, blank, B, U, other)
            check(np.minimum(g - previous, 0.), 'decreasing primal gain')
            previous = g
            check(np.maximum(low - C, 0.), 'iterate above optimum', 1.e-8)
            check(np.maximum(C - U, 0.), 'upper bound below optimum', 1.e-8)
            check(np.maximum(feasible - other, 0.), 'alternative below feasible gain')
            if gamma2 is not None:
                check(np.maximum(gamma2 - other, 0.), 'alternative below triple solution', 1.e-8)
            qcol, bcol = q[row, :, blank], B[row, :, blank]
            leaders = qcol.max(1, keepdims=True) - qcol < tie
            agree = (leaders == optimal).all(1)
            b_unique = (bcol.max(1, keepdims=True) - bcol < tie).sum(1) == 1
            wrong = tiny | tied | ~agree | ~b_unique | (bcol.argmax(1) != answer)
            # The exact triple solver separately bounds every competitor
            # within 1e-8. For larger sizes check the dual exclusion against
            # a separate lower bound on C, without claiming exact gamma.
            bad = dict(same=wrong | (low <= other) | (lo <= other),
                       forced=wrong | (rho * lo <= other),
                       retained=low < rho * hi)
            if gamma2 is not None:
                bad['forced'] |= gamma2 + 1.e-8 >= rho * lo
            if np.any(flags['forced'] & ~flags['same']):
                raise ArithmeticError('Forced name was not certified for this iterate.')
            rec = dict(lower=float(g.mean()), upper=float(U.mean()),
                       width=float((U - g).mean()), max_width=float((U - g).max()),
                       max_residual=residual, agreement=100. * count(agree) / len(x),
                       ties=count(leaders.sum(1) > 1))
            for key in tests:
                rec[key] = summarize(flags[key], seen[key], bad[key])
            out['rounds'][str(k)] = rec
        for key in tests:
            if sum(rec[key]['first'] for rec in out['rounds'].values()) != count(seen[key]):
                raise ArithmeticError('First-pass counts do not partition cumulative coverage.')
        return out

    results = dict(steps=list(steps), rho=rho, tolerance=slack, zero_tolerance=zero,
                   tie_tolerance=tie, openbook={})
    if scale is not None:
        results['scale'] = {}
    for tag in ('25', '3'):
        links = scores(openbook, tag, (332, 3, 3, 2, 2))
        validation, test = links[:166], links[166:]
        beta = fit(validation)
        jj = np.arange(3)
        if col(beta * validation)[:, jj, jj].mean() + 1.e-10 < col(validation)[:, jj, jj].mean():
            raise ArithmeticError('Fitted validation NLL exceeds the raw baseline.')
        results['openbook'][tag] = dict(raw=evaluate(test, 3, 1.),
                                        calibrated=evaluate(test, 3, beta))
        if scale is not None:
            blocks = scores(scale, tag, (98, 24, 24, 2, 2))
            results['scale'][tag] = {str(n): evaluate(blocks, n, 1.) for n in (3, 4, 6, 8)}
    return results

def threshold(d):
    """Read only link25 and link3. All one-blank masks count equally.

    The unit of C and gamma is nats per message. Critical fractions and
    errors are on [0,1]. Forced rates are percentages, the paired contrast
    is in percentage points. A zero optimum or a tied optimum for a blank
    has critical fraction one. No strict protection is claimed at equality.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, xlogy

    n, seed, tol, zero = 332, 27123154, 1.e-7, 1.e-10
    levels = (25, 50, 90)
    ideal = 1. - np.log(2.) / np.log(3.)
    masks = np.array([tuple(i in cols for i in range(3))
                      for k in range(4) for cols in itertools.combinations(range(3), k)])
    hidden = np.tile(masks, (n, 1))
    count = hidden.sum(1)
    groups = np.repeat(np.arange(n), len(masks))
    draws = np.random.default_rng(seed).integers(n, size=(10000, n), dtype=np.int32)
    one = count == 1

    def maximum(x):
        return float(np.max(np.abs(x)))

    def contrast(panel, z):
        # Count complete triples, carrying along all three masks. In subgroups
        # the number of qualifying masks is re-counted on each draw.
        m = panel.reshape(n, 3).sum(1)
        v = (panel * z).reshape(n, 3).sum(1)
        denom = m[draws].sum(1)
        ok = denom > 0
        samples = 100 * v[draws[ok]].sum(1) / denom[ok]
        return dict(point=float(100 * v.sum() / m.sum()),
                    ci=np.quantile(samples, [.025, .975]).tolist(),
                    draws=int(ok.sum()), triples=int((m > 0).sum()))

    def bounds(a, gain, gamma):
        # Against the doubly stochastic adversary A, the best column
        # constrained to favor i pools i with all still-larger entries.
        low = np.zeros_like(a)
        for i in range(3):
            p = a[:, i]
            rivals = np.sort(np.delete(a, i, axis=1), axis=1)
            leader = np.maximum(p, (p + rivals[:, 1]) / 2)
            leader = np.where(rivals[:, 0] > leader, 1. / 3., leader)
            proj = np.minimum(a, leader[:, None])
            proj[:, i] = leader
            assert maximum(proj.sum(1) - 1.) < 1.e-10
            low[:, i] = (xlogy(a, a) - xlogy(a, proj)).sum(1)
        # For the other direction raise only cell i to the column maximum
        # and renormalize. The worst permutation need not use that cell.
        high = np.log1p(a.max(1, keepdims=True) - a)
        cost = 3 * (gain[:, None, None] - gamma)
        slack = dict(lower_violation=float(np.maximum(low - cost, 0.).max()),
                     upper_violation=float(np.maximum(cost - high, 0.).max()))
        assert max(slack.values()) < tol
        return slack

    def reader(t):
        links = np.asarray(d['link' + t], dtype=float)
        if links.shape != (n, 3, 3, 2, 2) or not np.isfinite(links).all():
            raise ValueError('Expected 332 source-link matrices with two binary judgments per edge.')
        s = aligned(links).mean(-1)[groups]
        s = np.where(hidden[:, None, :], 0., s)
        logl = s - logsumexp(s, axis=1, keepdims=True)
        local = np.exp(logl)
        loga = st.bal(s)
        a = np.exp(loga)
        gain = (a * (loga - logl)).sum((1, 2)) / 3
        assert gain.min() > -1.e-9
        gain = np.maximum(gain, 0.)
        gamma = forced_winner(s)
        checks = bounds(a, gain, gamma)
        checks['winner_gap'] = maximum(gamma.max(1) - gain[:, None])
        checks['permutation_gap'] = max(maximum((loga - logl)[:, p, np.arange(3)].mean(1) - gain)
                                         for p in itertools.permutations(range(3)))
        assert max(checks.values()) < tol

        # Blank columns have identical scores. Their balanced probabilities
        # and their alternative-winner guarantees must coincide even away
        # from the limiting case of nearly deterministic visible columns.
        ix = np.arange(len(s))
        j = hidden.argmax(1)
        isblank = count > 0
        for key, x in [('blank_probability_gap', a), ('blank_gamma_gap', gamma)]:
            diff = (x - x[ix, :, j][:, :, None]) * hidden[:, None, :]
            checks[key] = maximum(diff)
            assert checks[key] < tol
        allblank = count == 3
        checks['all_blank_gain'] = maximum(gain[allblank])
        checks['all_blank_gamma'] = maximum(gamma[allblank])
        assert maximum(a[allblank] - 1. / 3.) < tol and max(checks.values()) < tol

        # Original ties follow the same tolerance and log-space vote as
        # the attribution policy. For a blank Local is uniform, so every
        # candidate can retain at least zero worst-case gain.
        ties = (em.vote(loga[ix, :, j], axis=1) > 0.).sum(1) > 1
        tiny = gain <= zero
        second = np.sort(gamma[ix, :, j], axis=1)[:, 1]
        assert gamma[ix[isblank], :, j[isblank]].min() >= -tol
        r = np.divide(second, gain, out=np.ones_like(gain), where=~tiny)
        r = np.clip(r, 0., 1.)
        r[ties | tiny] = 1.
        forced = {k: ~ties & ~tiny & (second < (k / 100.) * gain - tol) for k in levels}
        assert not (forced[25] & ~forced[50] | forced[50] & ~forced[90]).any()

        visible = ~hidden
        occupied = (np.eye(3)[local.argmax(1)] * visible[:, :, None]).sum(1)
        distinct = occupied.max(1) <= 1
        top = local.max(1)
        sharp = distinct & np.all(hidden | (top >= .99), axis=1)
        # With k blanks and distinct sharp anchors, the limiting completion
        # assigns unit weight to anchors and spreads each blank over k rows.
        # Its average KL gives an independent finite upper bound on C.
        sym = np.eye(3)[local.argmax(1)].transpose(0, 2, 1)
        sym = np.where(visible[:, None, :], sym,
                       (1. - occupied[:, :, None]) / np.maximum(count[:, None, None], 1))
        sym = sym[distinct]
        assert maximum(sym.sum(1) - 1.) < tol and maximum(sym.sum(2) - 1.) < tol
        symcost = (xlogy(sym, sym) - sym * logl[distinct]).sum((1, 2)) / 3
        checks['symmetric_upper_violation'] = float(np.maximum(gain[distinct] - symcost, 0.).max())
        assert checks['symmetric_upper_violation'] < tol

        def summary(mask):
            mask = mask[one]
            z = r[one][mask]
            if not z.size:
                return dict(n=0)
            q25, med, q75 = np.quantile(z, [.25, .5, .75])
            rates = {str(k): float(100 * forced[k][one][mask].mean()) for k in levels}
            delta = forced[50][one].astype(int) - forced[25][one].astype(int)
            diff = contrast(mask, delta)
            assert abs(diff['point'] - rates['50'] + rates['25']) < 1.e-10
            return dict(n=int(z.size), q25=float(q25), median=float(med), q75=float(q75),
                        mean=float(z.mean()), mae=float(np.abs(z - ideal).mean()),
                        mean_gain=float(gain[one][mask].mean()), ties=int(ties[one][mask].sum()),
                        zero=int(tiny[one][mask].sum()), forced=rates, difference=diff,
                        no_slack={str(k): float(100 * (z < k / 100.).mean()) for k in levels})

        def limit(k):
            sel = count == k
            target = float(k * np.log(3. / k) / 3) if k else 0.
            target_r = (ideal if k == 1 else 1.) if k else None
            def report(mask):
                if not mask.any():
                    return dict(n=0)
                data = dict(n=int(mask.sum()), mean_gain=float(gain[mask].mean()),
                            mae_gain=float(np.abs(gain[mask] - target).mean()),
                            zero=int(tiny[mask].sum()))
                if k:
                    data.update(mean_r=float(r[mask].mean()), mae_r=float(np.abs(r[mask] - target_r).mean()),
                                ties=int(ties[mask].sum()))
                return data
            return dict(ideal_gain=target, ideal_r=target_r,
                        all=report(sel), sharp=report(sel & sharp), rest=report(sel & ~sharp))

        result = dict(ideal=float(ideal), seed=seed, tolerance=tol, zero_tolerance=zero,
                      all=summary(one), sharp=summary(sharp), rest=summary(~sharp),
                      limits={str(k): limit(k) for k in range(4)}, checks=checks)
        assert result['all']['n'] == result['sharp']['n'] + result['rest']['n'] == 996
        return result

    return {t: reader(t) for t in ('25', '3')}

def rival_solver(S, j):
    """Compute one challenger problem per display for a common column j.

    S is an array of finite unnormalized author-by-message scores (B,n,n),
    n >= 3. Every output has shape (B,). C and C_upper bracket the optimum.
    gamma2 and upper2 bracket the second-largest forced-winner value for j.
    All four are in nats per message. This is floating-point verification
    with a rounding allowance, not directed interval arithmetic. Inspect
    gap and C_gap before comparing values at a close threshold.

    leader is the nominal balanced maximizer, chosen_challenger is a
    different original row attaining a feasible lower bound. Ties count.
    residual measures scaling and adversary marginal errors, not score
    error. All imports and numerical helpers are local for portable replay.
    """
    import numpy as np
    from scipy.special import logsumexp, xlogy

    x = np.asarray(S, dtype=np.float64)
    if (x.ndim != 3 or x.shape[1] != x.shape[2] or x.shape[1] < 3 or
            not np.isfinite(x).all()):
        raise ValueError('Expected finite (batch,n,n) scores with n >= 3.')
    batch, n, _ = x.shape
    if isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)) or not 0 <= j < n:
        raise ValueError('j must be a zero-based target column.')
    cols = [int(j)] + [k for k in range(n) if k != j]
    orders = np.array([[[s, i] + [k for k in range(n) if k != s and k != i]
                        for i in range(n) if i != s] for s in range(n)])
    eps = np.finfo(float).eps

    def scale(z, joined=False):
        """Solve log-row offsets with unit column masses. Row zero may weigh two."""
        b, m, width = z.shape
        mass = np.ones(m)
        if joined:
            mass[0] = 2.
        assert width == int(mass.sum())
        k = np.arange(m)
        active = np.arange(b)
        u = np.zeros((b, m))
        # Short alternating initialization, then damped Newton on the
        # row dual. Build the Laplacian diagonal from positive off-diagonal
        # terms to avoid subtracting two near-unit values.
        for it in range(112):
            w = z[active] + u[active, :, None]
            w -= w.max(1, keepdims=True)
            p = np.exp(w)
            col = p.sum(1, keepdims=True)
            p /= col
            total = p.sum(2)
            r = total - mass
            keep = np.abs(r).max(1) > 4.e-14
            if not keep.any():
                break
            active = active[keep]
            if it < 4:
                if (total <= 0.).any():
                    row = logsumexp(w - np.log(col), axis=2)
                else:
                    row = np.log(total)
                v = np.log(mass) - row[keep]
            else:
                p = p[keep]
                h = -(p @ p.swapaxes(1, 2))
                h[:, k, k] = 0.
                h[:, k, k] = 1.e-14 - h.sum(2)
                v = np.linalg.solve(h, -r[keep, :, None])[..., 0]
                v /= np.maximum(1., np.ptp(v, axis=1, keepdims=True) / 1.7)
            u[active] += v - v.mean(1, keepdims=True)
        y = z + u[:, :, None]
        den = logsumexp(y, axis=1)
        logp = y - den[:, None, :]
        err = np.abs(np.exp(logp).sum(2) - mass).max(1)
        return u, logp, den, err

    def divergence(B, L):
        return (xlogy(B, B) - B * L).sum((1, 2))

    def error(B):
        return np.maximum(np.abs(B.sum(1) - 1.).max(1),
                          np.abs(B.sum(2) - 1.).max(1))

    def candidate(L, u):
        # Any two tied leaders yield a lower bound independent of which
        # row leads at the unconstrained solution. Raise the second entry
        # to the first, leaving a tight assignment bound on every other
        # edge. There exists a permutation avoiding the raised entry.
        w = L + u[:, :, None]
        t = w[:, :, 0]
        r = np.arange(len(t))
        first = t.argmax(1)
        t[r, first] = -np.inf
        second = t.argmax(1)
        t[r, first] = L[r, first, 0] + u[r, first]
        t[r, second] = t[r, first]
        witness = np.where(first != 0, first, second)
        den = logsumexp(w, axis=1)
        lower = (u.sum(1) - den.sum(1)) / n

        # B is independent of the raised entries. Mix the other columns
        # towards uniform only enough to leave a nonnegative residual
        # for every row, then complete the target column from row deficits.
        other = np.exp(w[:, :, 1:] - den[:, None, 1:])
        excess = np.maximum(0., other.sum(2).max(1) - 1.)
        mix = (excess / (1. / n + excess))[:, None, None]
        other = (1. - mix) * other + mix / n
        rem = np.maximum(0., 1. - other.sum(2))
        rem /= rem.sum(1, keepdims=True)
        B = np.concatenate((rem[:, :, None], other), axis=2)
        # Pair constraint P[1,j] >= P[0,j]. Its KL projection pools
        # these two entries when the inequality would be violated.
        s, a = rem[:, 0], rem[:, 1]
        d = xlogy(s, s) + xlogy(a, a) - xlogy(s+a, .5*(s+a))
        upper = (divergence(B, L) - np.where(s > a, d, 0.)) / n
        return lower, upper, witness, error(B)

    def block(raw):
        b = len(raw)
        rows = np.arange(b)
        # Subtract the column maximum first so irrelevant common offsets
        # do not reduce the precision of normalized scores.
        L = raw - raw.max(1, keepdims=True)
        L -= logsumexp(L, axis=1, keepdims=True)
        base, A, den, residual = scale(L)
        P = np.exp(A)
        rr = P.sum(2)
        h = np.maximum(1., rr.max(1, keepdims=True))
        B = (P + (h - rr)[:, :, None] / n) / h[:, :, None]
        residual = np.maximum(residual, error(B))
        guard = 32. * n * eps * (1. + np.abs(L).max((1, 2)))
        C = np.maximum(0., (base.sum(1) - den.sum(1)) / n - guard)
        Cup = divergence(B, L) / n + guard
        lead = A[:, :, 0].argmax(1)
        tied = ((A[:, :, 0].max(1, keepdims=True) - A[:, :, 0]) < 1.e-10).sum(1) > 1

        # For each challenger move the nominal leader to row 0 and its
        # challenger to row 1. Warm-start from the unconstrained offsets.
        order = orders[lead].reshape(-1, n)
        groups = np.repeat(rows, n - 1)
        lx = L[groups[:, None], order]
        start = base[groups[:, None], order]
        z = A[groups[:, None], order]
        smooth = z.copy()
        smooth[:, 0, 0] += np.log(2.)
        smooth[:, 1, 0] = -np.inf
        step, _, _, err = scale(smooth)
        low, high, win, err1 = candidate(lx, start + step)

        # On the tie face, bind the two log offsets and turn the first
        # two rows into one log-sum row of prescribed mass two.
        diff = .5 * (z[:, 0, 0] - z[:, 1, 0])
        merged = z[:, 1:].copy()
        merged[:, 0] = np.logaddexp(z[:, 0] - diff[:, None], z[:, 1] + diff[:, None])
        shift, _, _, err2 = scale(merged, True)
        v = np.column_stack((shift[:, 0] - diff, shift[:, 0] + diff, shift[:, 1:]))
        low2, high2, win2, err3 = candidate(lx, start + v)
        residual = np.maximum(residual, np.maximum.reduce(
            [err, err1, err2, err3]).reshape(b, n-1).max(1))
        witness = np.where(low2 > low, win2, win)
        lower = np.maximum(low, low2).reshape(b, n-1)
        upper = np.minimum(high, high2).reshape(b, n-1)
        index = rows * (n-1) + lower.argmax(1)
        chosen = order[index, witness[index]]
        lo = lower.max(1) - guard
        hi = np.minimum(upper.max(1) + guard, Cup)
        if (not np.isfinite([C, Cup, lo, hi, residual]).all() or
                np.any(Cup < C) or np.any(hi < lo) or np.any(lead == chosen)):
            raise ArithmeticError('Invalid numerical challenger bounds.')
        return dict(C=C, C_upper=Cup, C_gap=Cup-C, gamma2=lo, upper2=hi,
                    gap=hi-lo, leader=lead, chosen_challenger=chosen, tied=tied,
                    residual=residual)

    result = {k: np.empty(batch, dtype=dtype) for dtype, keys in
              ((float, ('C', 'C_upper', 'C_gap', 'gamma2', 'upper2', 'gap', 'residual')),
               (np.int64, ('leader', 'chosen_challenger')), (bool, ('tied',))) for k in keys}
    width = max(1, 4096 // (n-1))
    for start in range(0, batch, width):
        sl = slice(start, start + width)
        for key, value in block(x[sl][:, :, cols]).items():
            result[key][sl] = value
    return result

def rivals(data,books):
    """Maximum feasible log score of a competing name, with a numerical bracket."""
    import numpy as np
    from scipy.special import logsumexp
    out={}
    row=np.arange(2352)
    eps, zero, tol=1.e-7,1.e-10,1.e-8
    for tag in ('25','3'):
        bysize=out[tag]={}
        scores=em.scores(np.asarray(data['link'+tag],float)).mean(-1)
        assert scores.shape==(98,24,24)
        for n in (3,4,6,8):
            ref=books[tag]['sizes'][str(n)]
            ii=np.arange(24).reshape(-1,n)
            raw=np.repeat(scores[:,ii[:,:,None],ii[:,None,:]].reshape(-1,n,n),n,axis=0)
            # Put the blank in column zero, independent of which author it belongs to.
            k=(np.arange(n)[None,:]+row[:,None])%n
            x=np.take_along_axis(raw,k[:,None,:],axis=-1)
            x[:,:,0]=0.
            logl=x-logsumexp(x,axis=1,keepdims=True)
            visible=logl[:,:,1:]
            leaders=np.sort(visible.argmax(1),axis=1)
            sharp=(np.diff(leaders,axis=1)>0).all(1)&(visible.max(1)>=np.log(.99)).all(1)
            assert int(sharp.sum())==ref['sharp']['n']
            parts=[rival_solver(x[start:start+336],0) for start in range(0,len(x),336)]
            def get(key):
                y=np.concatenate([np.asarray(z[key]) for z in parts])
                assert y.shape==(2352,) and np.isfinite(y).all()
                return y
            c,uc,a,b=[get(k) for k in ('C','C_upper','gamma2','upper2')]
            if np.min(c)<-tol or np.min(uc-c)<-tol or np.min(b-a)<-tol or np.max(a-uc)>tol:
                raise ArithmeticError(('Infeasible bounds',tag,n,float(c.min()),float((uc-c).min()),float((b-a).min()),float((a-uc).max())))
            c,uc=np.maximum(c,0.),np.maximum(uc,c)
            a,b=np.maximum(a,0.),np.maximum(b,a)
            assert np.mean(c)-tol<=ref['all']['mean_gain']<=np.mean(uc)+tol
            # Any true permutation is admissible under Local. At a blank, every
            # source ties for the lead under Local, so zero score is feasible.
            assert np.min(b)>=-tol
            lc=np.clip(np.divide(a,uc,out=np.ones_like(uc),where=uc>zero),0.,1.)
            hc=np.clip(np.divide(b,c,out=np.ones_like(c),where=c>zero),0.,1.)
            lo,hi=np.minimum(lc,hc),np.maximum(lc,hc)
            check=0.
            if n==3:
                u=np.sort(forced_winner(x)[:,:,0],axis=1)
                check=float(np.max(np.maximum.reduce([c-u[:,-1],u[:,-1]-uc,a-u[:,-2],u[:,-2]-b,np.zeros_like(c)])))
                if check>tol:raise ArithmeticError(('independent triple check',check))
            rec={'size':n,'n':len(c),'gap':float((b-a).max()),'cgap':float((uc-c).max()),
                 'residual':float(np.abs(get('residual')).max()),'triple_residual':check,'rates':{},'unresolved':0}
            for name,mask in [('all',row>=0),('sharp',sharp),('rest',~sharp)]:
                p=ref[name]
                assert p['n']==int(mask.sum())>0
                l,h=lo[mask],hi[mask]
                ideal=p['ideal']
                stats=dict(n=len(l),median=[float(np.median(y)) for y in (l,h)],
                           mae=[float(np.maximum.reduce([l-ideal,ideal-h,np.zeros_like(l)]).mean()),
                                float(np.maximum(np.abs(l-ideal),np.abs(h-ideal)).mean())])
                assert p['median_lower']-tol<=stats['median'][1] and p['median_upper']+tol>=stats['median'][0]
                assert stats['mae'][0]<=p['mae_upper']+tol
                rec[name]=stats
            for level in (25,45,50,60,75,90,99):
                # Both endpoints implement the same 1e-7 practical slack.
                leave=(c>zero)&(b<(level/100.)*c-eps)
                possible=(uc>zero)&(a<(level/100.)*uc-eps)
                assert not np.any(leave&~possible)
                p=ref['all']['forced'][str(level)]
                floor,ceiling=100.*leave.mean(),100.*possible.mean()
                if n==3:
                    assert floor-tol<=p['exact']<=ceiling+tol
                assert p['lower']-tol<=ceiling and floor<=p['upper']+tol
                rec['rates'][str(level)]=[float(floor),float(ceiling)]
                rec['unresolved']+=int((possible&~leave).sum())
            bysize[str(n)]=rec
    return out

def clarify(d):
    """Replay one extra heading per pair of different test triples.

    Input keys omit the openbook__ prefix. Only em and forced_winner must
    precede this function in the anonymous replay. Each policy uses Hard
    both before and after a reveal. Rates are per 100 requests, except that
    id is the percentage of correct minority authors among mixed appearances.
    All contrasts are first policy minus second, in the same units.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, softmax

    n, draws, seed = 166, 10000, 27123167
    tags = (('25', '3'), ('3', '25'))
    ix = np.arange(3 * n)
    group, blank = np.divmod(ix, 3)
    people = np.arange(3)
    codes = np.array([4, 2, 1])
    perm = np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    metrics = ('net', 'repair', 'spoil', 'id')

    def close(x, y, tol=1.e-10):
        np.testing.assert_allclose(x, y, atol=tol, rtol=0.)

    def array(key, shape, part=slice(None)):
        z = np.asarray(d[key])
        if z.shape != shape:
            raise ValueError((key, z.shape, shape))
        z = np.asarray(z[part], dtype=float)
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite values in ' + key)
        return z

    def fit(x):
        # Complete validation links only. The other arrays and all masked
        # test panels are unavailable to this one-dimensional fit.
        delta = x - x[:, people, people][:, None, :]
        if not delta.any():
            return 1.
        def slope(t):
            return (softmax(t * delta, axis=1) * delta).sum(1).mean()
        lo, hi = .01, 5.
        if slope(lo) >= 0.:
            return lo
        if slope(hi) <= 0.:
            return hi
        for _ in range(64):
            t = (lo + hi) / 2.
            if slope(t) < 0.:
                lo = t
            else:
                hi = t
        return (lo + hi) / 2.

    def hard(x, j):
        # names[b,k,i] indicates whether permutation k credits j to i.
        names = perm.transpose(2, 0, 1)[j]
        score = np.einsum('bij,kij->bk', x, perm)
        H = np.einsum('bk,bki->bi', em.vote(score, axis=1), names)
        close(H.sum(1), 1.)
        return H, names, score

    def priorities(s, j, missing, t):
        # Inputs are masked log odds, the odd message index, the position
        # of the blank and the validation temperature. The true author is
        # never supplied as a row index to any of the ranking rules.
        b = np.arange(len(s))
        close(s[b, :, missing], 0.)
        H, names, score = hard(s, j)
        best = np.where(names > 0, score[:, :, None], -np.inf).max(1)
        gap = np.diff(np.sort(best, axis=1)[:, 1:], axis=1).ravel()
        gap[(H > 0).sum(1) > 1] = 0.
        local = em.vote(s, axis=1)
        fill = local[b, :, j].copy()
        left = local[b, :, (missing + 1) % 3]
        right = local[b, :, (missing + 2) % 3]
        spare = ((people[:, None, None] != people[None, None, :]) &
                 (people[None, :, None] != people[None, None, :])).astype(float)
        spare /= spare.sum(-1, keepdims=True)
        unclaimed = np.einsum('bi,bj,ijk->bk', left, right, spare)
        fill[j == missing] = unclaimed[j == missing]
        close(fill.sum(1), 1.)
        ranks = dict(margin=-gap, fill=.5 * abs(H - fill).sum(1))

        def risk(p):
            close(p.sum(1), 1.)
            return (1. - (H * p).sum(1)).clip(0., 1.)

        for method, exact, beta in (('raw', 'exact', 1.), ('calibrated', 'exact_calibrated', t)):
            x = beta * s
            loga = np.stack([em.balance(z) for z in x])
            a = np.exp(loga)
            close(a.sum(1), 1.)
            close(a.sum(2), 1.)
            ranks[method] = risk(a[b, :, j])
            ranks[exact] = risk(np.einsum('bk,bki->bi', softmax(beta * score, axis=1), names))
        # x, loga and a are the fitted quantities from the second pass.
        L = x - logsumexp(x, axis=1, keepdims=True)
        C = np.maximum(0., (a * (loga - L)).sum((1, 2)) / 3.)
        gamma = forced_winner(x)
        close(gamma.max(1), np.repeat(C[:, None], 3, axis=1), 1.e-8)
        rival = np.sort(gamma[b, :, j], axis=1)[:, 1]
        unique = (em.vote(loga[b, :, j], axis=1) > 0).sum(1) == 1
        ratio = np.divide(rival, C, out=np.ones_like(C), where=unique & (C > 1.e-10))
        ranks['critical'] = ratio.clip(0., 1.)
        return H, ranks

    def allocations(ranks, mixed):
        # P[i,k] is the probability of buying the heading of i when
        # paired with k. The entire same-original-triple block stays zero.
        m = np.repeat(mixed, 3)
        g = np.arange(len(m)) // 3
        eligible = (g[:, None] != g[None, :]).astype(float)
        out = dict(none=0. * eligible, all=eligible, random=.5 * eligible)
        for k, z in dict(mixed_random=np.zeros(len(m)), **ranks).items():
            z = np.round(z, 8 if k == 'critical' else 12)
            if z.shape != m.shape or not np.isfinite(z).all():
                raise ValueError('Invalid ranking score: ' + k)
            z = np.where(m, z, -np.inf)
            p = (z[:, None] > z[None, :]) + .5 * (z[:, None] == z[None, :])
            p *= eligible
            close(p + p.T, eligible)
            out[k] = p
        return out

    def paired(freq, mixed, alloc, base, after):
        """Return exposure counts and the net/repair/spoil/ID draw matrix.

        For group multiplicities w, each original g has w_g (N-w_g)
        distinct-origin partners, counting its repeated appearances. Each
        such ordered pair has nine mask pairs. The two orientations count
        different endpoints of the same unordered pair.
        """
        m = len(mixed)
        partner = freq * (freq.sum(1, keepdims=True) - freq)
        counts = partner.sum(1)
        active = partner[:, mixed].sum(1)
        denom = np.column_stack((counts, counts, counts, active))
        start = partner @ base.reshape(m, 3, 3).mean(1)
        # Only a changed endpoint contributes to the increment. The
        # denominator and all allocation decisions still use every display.
        delta = after - base
        changed = np.flatnonzero((delta != 0.).any(1))
        out = {}
        for k, p in alloc.items():
            # Average over the opponent's three masks. Multiply by both
            # sample multiplicities before averaging the focal three masks.
            other = p[changed].reshape(len(changed), m, 3).mean(2)
            bought = (freq @ other.T) * freq[:, changed // 3]
            total = start + (bought @ delta[changed]) / 3.
            values = np.column_stack((total[:, 0] - total[:, 1], total))
            out[k] = np.divide(100. * values, denom,
                               out=np.full_like(values, np.nan), where=denom > 0.)
        close(out['random'], .5 * (out['none'] + out['all']))
        close(out['all'][:, 1:3], np.divide(
            100. * (partner @ after.reshape(m, 3, 3).mean(1))[:, :2],
            counts[:, None], out=np.full((len(freq), 2), np.nan), where=counts[:, None] > 0.))
        return 9 * counts, 9 * active, out

    def small_check():
        # Independent enumeration on four groups, including repeated
        # samples of an original, tied priorities and zero denominators.
        mixed = np.array([True, False, True, False])
        ranks = np.array([.1, .3, .2, .5, .4, .7, .2, .3, .3, .6, .5, .9])
        a = allocations(dict(example=ranks), mixed)
        u = np.arange(12)
        base = np.column_stack((u % 3 / 4., (u + 1) % 4 / 5., (u % 2) * mixed[u // 3]))
        end = base.copy()
        end[mixed[u // 3]] = (1. - base[mixed[u // 3]]) / 2.
        samples = [[0, 1, 2, 3], [0, 2, 0, 1], [2, 0, 2, 0], [3, 1, 3, 1], [1] * 4]
        freq = np.array([np.bincount(s, minlength=4) for s in samples], dtype=float)
        den, active, out = paired(freq, mixed, a, base, end)
        for r, sample in enumerate(samples):
            num = {k: np.zeros(3) for k in a}
            nall = nid = 0
            for g, h in itertools.combinations(sample, 2):
                if g == h:
                    continue
                for x, y in itertools.product(range(3), repeat=2):
                    i, j = 3 * g + x, 3 * h + y
                    nall += 2
                    nid += int(mixed[g]) + int(mixed[h])
                    m = .5 if mixed[g] == mixed[h] else float(mixed[g])
                    take = m
                    if mixed[g] and mixed[h]:
                        take = .5 + .5 * np.sign(ranks[i] - ranks[j])
                    for k, (p, q) in dict(none=(0., 0.), all=(1., 1.), random=(.5, .5),
                                          mixed_random=(m, 1.-m), example=(take, 1.-take)).items():
                        num[k] += p * end[i] + (1.-p) * base[i] + q * end[j] + (1.-q) * base[j]
            assert nall == den[r] and nid == active[r]
            for k, z in num.items():
                expected = [100. * v / nall if nall else np.nan
                            for v in (z[0] - z[1], z[0], z[1])]
                expected.append(100. * z[2] / nid if nid else np.nan)
                close(out[k][r], expected)

    small_check()
    rng = np.random.default_rng(seed)
    sample = rng.integers(n, size=(draws, n), dtype=np.int32)
    freq = np.zeros((1 + draws, n))
    freq[0] = 1.
    np.add.at(freq, (1 + np.arange(draws)[:, None], sample), 1.)
    close(freq.sum(1), n)

    # Freeze both sets of allocation lotteries before revealing absent
    # headings and before reading any request, draft, solution or key.
    frozen = {}
    for t, peer in tags:
        links = em.scores(array('link' + t, (2 * n, 3, 3, 2, 2))).mean(-1)
        beta = fit(links[:n])
        s = links[n:][group].copy()
        s[ix, :, blank] = 0.
        reports = array('opinion' + peer, (6 * n, 4, 2, 2), (slice(3 * n, None), 0))
        words = (em.scores(reports).mean(-1) > 0.).astype(int).reshape(n, 3)
        counts = words.sum(1)
        mixed = np.isin(counts, [1, 2])
        odd = np.where((counts == 1)[:, None], words, 1 - words).argmax(1)
        H, rank = priorities(s, odd[group], blank, beta)
        frozen[t] = beta, words, mixed, odd, H, allocations(rank, mixed)

    def interval(z, primary=False):
        if not np.isfinite(z[0]):
            return None
        vals = z[1:][np.isfinite(z[1:])]
        if not len(vals):
            raise ArithmeticError('No valid bootstrap draws.')
        r = dict(point=float(z[0]), draws=len(vals), ci=np.quantile(vals, [.025, .975]).tolist())
        if primary:
            r.update(alpha=.05 / 4., adjusted=np.quantile(vals, [.05 / 8., 1. - .05 / 8.]).tolist())
        return r

    def report(x):
        return {k: interval(x[:, i]) for i, k in enumerate(metrics)}

    def extent(a):
        return dict(point=int(a[0]), minimum=int(a[1:].min()), maximum=int(a[1:].max()),
                    valid_draws=int((a[1:] > 0).sum()))

    gold = array('gold', (6 * n,), slice(3 * n, None))
    if not np.isin(gold, np.arange(4)).all():
        raise ValueError('Invalid test key.')
    def correct(k):
        return (array(k, (6 * n, 4), slice(3 * n, None)).argmax(1) == gold).reshape(n, 3)
    draft = correct('draft').astype(int)
    result = {}
    for t, peer in tags:
        beta, words, mixed, odd, H, alloc = frozen[t]
        # Retrieving the actual missing heading still requires inferring
        # its author. Hard on all three columns can make new mistakes.
        full = em.scores(array('link' + t, (2 * n, 3, 3, 2, 2), slice(n, None))).mean(-1)
        H1 = hard(full, odd)[0][group]
        logits = array('choice' + t, (2 * n, 4, 8, 3, 3), (slice(n, None), 0))
        q = np.mean([np.roll(softmax(logits[..., r, :], axis=-1), r, axis=-1)
                     for r in range(3)], axis=0)
        profile = words @ codes
        variants = np.where((words.sum(1) == 1)[:, None], codes[None], 7 - codes[None])
        variants = np.where(mixed[:, None], variants, profile[:, None])
        Q = q[np.arange(n)[:, None], variants]
        close(Q[np.arange(n), odd], q[np.arange(n), profile])
        close(Q.sum(2), 1.)
        y = (correct('expert' + t) - draft)[group]
        m = mixed[group]

        def endpoint(h):
            action = np.einsum('bi,bia->ba', h, Q[group])
            close(action.sum(1), 1.)
            action[~m] = Q[group[~m], 0]
            repair = (action * (y > 0)).sum(1)
            spoil = (action * (y < 0)).sum(1)
            close(repair - spoil, (action * y).sum(1))
            hit = m * h[ix, odd[group]]
            return np.column_stack((repair, spoil, hit))

        base, end = endpoint(H), endpoint(H1)
        close(base[~m], end[~m])
        den, active, levels = paired(freq, mixed, alloc, base, end)
        pairs = den / 2.
        n_mixed = int(mixed.sum())
        assert pairs[0] == 9 * n * (n - 1) // 2 == 123255
        assert active[0] == n_mixed * (n - 1) * 9
        close(levels['none'][0, 1:3], 100. * base[:, :2].mean(0))
        close(levels['all'][0, 1:3], 100. * end[:, :2].mean(0))
        if n_mixed:
            close(levels['none'][0, 3], 100. * base[m, 2].mean())
            close(levels['all'][0, 3], 100. * end[m, 2].mean())

        # Direct calculation on each unordered pair. In particular,
        # 25 * mean(sign(rank_i-rank_j) * (gain_i-gain_j)) is the
        # half-budget net contrast versus random per 100 requests.
        i, j = np.where(group[:, None] < group[None, :])
        assert len(i) == pairs[0]
        change = end - base
        diff = change[:, 0] - change[:, 1]
        counts = {}
        for k, P in alloc.items():
            p, q = P[i, j], P[j, i]
            units = 0 if k == 'none' else 2 if k == 'all' else 1
            close(p + q, units)
            both = base[i] + base[j] + p[:, None] * change[i] + q[:, None] * change[j]
            close(50. * both[:, :2].mean(0), levels[k][0, 1:3])
            if n_mixed:
                close(100. * both[:, 2].sum() / active[0], levels[k][0, 3])
            if units == 1:
                contrast = 25. * ((2. * p - 1.) * (diff[i] - diff[j])).mean()
                close(contrast, levels[k][0, 0] - levels['random'][0, 0])
            counts[k] = dict(queries_per_pair=30 + 6 * units,
                             reveals_per_pair=units, mixed_reveals=float(P[m].sum()),
                             tied_pairs=int((p == .5).sum()),
                             mixed_tied_pairs=int(((p == .5) & m[i] & m[j]).sum()))
        versus = {ref: {k: report(z - levels[ref]) for k, z in levels.items() if k != ref}
                  for ref in ('none', 'random', 'margin')}
        fitted = levels['calibrated']
        result[t] = dict(
            reader=t, sender=peer, beta=float(beta), n=n, masks=3*n, mixed=n_mixed,
            mixed_masks=int(m.sum()), seed=seed, draws=draws, triple_pairs=n*(n-1)//2,
            display_pairs=extent(pairs), requests=extent(den), minority_requests=extent(active),
            mixed_pairs=int((m[i] & m[j]).sum()), allocation=counts,
            changed_minority=int((m & (abs(H - H1).max(1) > 1.e-10)).sum()),
            changed_net=int((abs(diff) > 1.e-10).sum()),
            levels={k: report(z) for k, z in levels.items()}, versus=versus,
            calibrated_minus={k: report(fitted - z) for k, z in levels.items()
                              if k not in ('none', 'all', 'calibrated')},
            primary={k: interval(fitted[:, 0] - levels[k][:, 0], True)
                     for k in ('random', 'margin')})
    return result

def transferfit(openbook, scale):
    """Return paired block intervals conditional on the two source fits.

    Inputs use unprefixed keys. Only link25/link3[:166] enter the fit.
    NLL is in nats per distinct visible heading. Utility contrasts measure
    net corrections per 100 requests. Fixed and retained rates are percentages.
    The primary entries are raw minus fitted NLL and the fitted 90%
    lower bound on utility over Local. Their respective counts are 2352
    distinct headings and 784 triples. Both use 98-block paired intervals.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, softmax

    blocks, each, draws, seed = 98, 8, 10000, 27123173
    n = blocks * each
    rho, tol, alpha = .90, 1.e-7, .05 / 4.
    names = np.arange(3)
    panel = np.arange(3 * n)
    group, blank = np.divmod(panel, 3)
    perm = np.asarray(list(itertools.permutations(names)))
    match = np.eye(3)[perm]
    pairs = (('25', '3'), ('3', '25'))

    def close(a, b, eps=1.e-10):
        np.testing.assert_allclose(a, b, atol=eps, rtol=0.)

    def column(s):
        return s - logsumexp(s, axis=1, keepdims=True)

    def losses(s):
        return -column(s)[:, names, names]

    def fit(tag):
        # Same scalar convex calibration as real_prob, with no access to
        # test headings, target scores, reports, requests or outcomes.
        raw = openbook['link' + tag][:166]
        if raw.shape != (166, 3, 3, 2, 2):
            raise ValueError('Expected 166 validation triples.')
        x = em.scores(raw).mean(-1)
        delta = x - x[:, names, names][:, None, :]

        def grad(t):
            return (softmax(t * delta, axis=1) * delta).sum(1).mean()

        lo, hi = .01, 5.
        if not delta.any():
            beta = 1.
        elif grad(lo) >= 0.:
            beta = lo
        elif grad(hi) <= 0.:
            beta = hi
        else:
            for _ in range(64):
                mid = (lo + hi) / 2.
                if grad(mid) < 0.:
                    lo = mid
                else:
                    hi = mid
            beta = (lo + hi) / 2.
        raw_nll, fitted = float(losses(x).mean()), float(losses(beta * x).mean())
        if fitted > raw_nll + 1.e-10:
            raise ArithmeticError('The fixed validation fit exceeds raw NLL.')
        return dict(beta=float(beta), triples=166, headings=498,
                    nll_raw=raw_nll, nll_calibrated=fitted)

    validation = {t: fit(t) for t, _ in pairs}
    index = np.random.default_rng(seed).integers(blocks, size=(draws, blocks), dtype=np.int32)
    freq = np.zeros((draws, blocks))
    np.add.at(freq, (np.arange(draws)[:, None], index), 1.)

    def estimate(x, factor=100., primary=False, mask=None):
        # n counts the relevant units. All inference resamples the same
        # blocks even when the descriptive denominator varies by block.
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size in (n, 3 * n) and np.isfinite(x).all()
        use = np.ones(x.shape, bool) if mask is None else mask
        assert use.shape == x.shape and (not primary or use.all())
        count = int(use.sum())
        if not count:
            assert mask is not None and not primary
            return None
        num = (use * x).reshape(blocks, -1).sum(1)
        if mask is None:
            values = factor * (freq @ num) / count
        else:
            den = freq @ use.reshape(blocks, -1).sum(1)
            valid = den > 0.
            values = factor * (freq @ num)[valid] / den[valid]
        leaf = dict(point=float(factor * num.sum() / count), n=count, blocks=blocks,
                    draws=len(values), ci=np.quantile(values, [.025, .975]).tolist())
        if primary:
            assert len(values) == draws
            leaf.update(alpha=alpha, adjusted=np.quantile(values, [alpha / 2, 1. - alpha / 2]).tolist())
        return leaf

    def target_scores(tag):
        links = np.asarray(scale['link' + tag])
        if links.shape != (blocks, 24, 24, 2, 2):
            raise ValueError('Expected 98 blocks of 24 questions and headings.')
        idx = np.arange(24).reshape(each, 3)
        raw = links[:, idx[:, :, None], idx[:, None, :]]
        assert raw.shape == (blocks, each, 3, 3, 2, 2)
        return em.scores(raw).mean(-1).reshape(n, 3, 3)

    def geometry(scores, beta):
        x = beta * scores
        nll = losses(x)
        s = x[group].copy()
        s[panel, :, blank] = 0.
        L = column(s)
        # The two visible appearances of each heading agree. Count the
        # heading once, regardless of which other column was omitted.
        observed = -L[:, names, names].reshape(n, 3, 3)
        visible = 1. - np.eye(3)
        close((observed * visible).sum(1) / 2., nll)
        close(observed[:, names, names], np.log(3.))
        # Deduplicate exact input matrices only for the numerical solver.
        # Restore every display before measuring any percentage or bound.
        unique, inverse = np.unique(s, axis=0, return_inverse=True)
        inv = inverse.reshape(-1)
        C, gamma, upper, joint, local = (a[inv, 0] for a in winner_geometry(unique[:, None]))
        close(gamma.max(1), np.repeat(C[:, None], 3, axis=1), tol)
        assert (gamma <= upper + tol).all()
        allowed = gamma >= rho * C[:, None, None] - tol
        assert allowed.any(1).all() and (allowed | (joint == 0.)).all()
        close(local, em.vote(s, axis=1))
        close(local[panel, :, blank], 1. / 3.)

        # As in scale_value, split maximum-weight ties and integrate over
        # both independent visible choices, including collisions for Fill.
        weight = np.einsum('bij,kij->bk', s, match)
        hard = np.einsum('bk,kij->bij', em.vote(weight, axis=1), match)
        fill = local.copy()
        u = local[panel, :, (blank + 1) % 3]
        w = local[panel, :, (blank + 2) % 3]
        spare = ((names[None, None, :] != names[:, None, None]) &
                 (names[None, None, :] != names[None, :, None])).astype(float)
        spare /= spare.sum(2, keepdims=True)
        fill[panel, :, blank] = np.einsum('bi,bj,ijk->bk', u, w, spare)
        votes = dict(local=local, fill=fill, hard=hard, joint=joint)
        for v in votes.values():
            assert v.shape == s.shape and np.isfinite(v).all() and v.min() >= 0.
            close(v.sum(1), 1.)

        # Log-score retention is checked against the optimum after the
        # specified number of cycles. This is an offline audit, not a test
        # for early termination without knowing C.
        q, rounds = L, {}
        for k in range(1, 21):
            q = column(q - logsumexp(q, axis=2, keepdims=True))
            if k not in (5, 20):
                continue
            six = np.einsum('bij,kij->bk', q - L, match) / 3.
            g = six.min(1)
            close(six.max(1), g)
            close((q - L).mean((1, 2)), g)
            assert np.all(g <= C + tol)
            margin = g - rho * C
            passed, safe = margin >= 0., margin >= tol
            assert np.all(allowed[safe] | (em.vote(q, axis=1)[safe] == 0.))
            rounds[str(k)] = dict(retained=estimate(passed), certified=estimate(safe),
                                  n_retained=int(passed.sum()), n_certified=int(safe.sum()),
                                  near=int((abs(margin) <= tol).sum()))
        summary = dict(beta=float(beta), nll=estimate(nll, factor=1.), C=float(C.mean()),
                       fixed_blank=estimate(allowed[panel, :, blank].sum(1) == 1),
                       rounds=rounds)
        return summary, votes, allowed, nll

    # All assignment distributions and admissible leader sets are frozen
    # before reading the peer reports or any outcome on the target set.
    frozen = {}
    for t, _ in pairs:
        links = target_scores(t)
        frozen[t] = dict(raw=geometry(links, 1.), calibrated=geometry(links, validation[t]['beta']))

    def array(key, shape):
        x = np.asarray(scale[key], dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(('Unexpected ARC-Easy array', key, shape))
        return x

    gold = array('gold', (3 * n,))
    assert np.isin(gold, np.arange(4)).all()
    draft = (array('draft', (3 * n, 4)).argmax(1) == gold).astype(int)

    def analyze(t, peer):
        bits = em.scores(array('feeling' + peer, (3 * n, 2, 2))).mean(-1)
        bits = (bits > 0.).astype(int).reshape(n, 3)
        logits = array('request' + t, (n, 8, 3, 3))
        q = st.read(logits)
        close(q, np.mean([np.roll(softmax(logits[..., r, :], axis=-1), r, axis=-1)
                          for r in range(3)], axis=0))
        odd, mixed, choice = st.decision(bits, q, None)
        close(choice['free'][np.arange(n), odd], q[np.arange(n), bits @ np.array([4, 2, 1])])
        assert np.array_equal(mixed, np.isin(bits.sum(1), [1, 2]))
        minority, different = odd[group], mixed[group]
        expert = (array('expert' + t, (3 * n, 4)).argmax(1) == gold).astype(int)
        y = (expert - draft).reshape(n, 3)
        v = (choice['free'] * y[:, None, :]).sum(2)[group]
        constant = (~different) | (np.ptp(y, axis=1)[group] == 0)

        def evaluate(result, votes, allowed, nll):
            target = allowed[panel, :, minority]
            fixed = target.sum(1) == 1
            result['fixed_minority'] = estimate(fixed, mask=different)
            low = np.where(target, v, np.inf).min(1)
            high = np.where(target, v, -np.inf).max(1)
            net = {}
            for rule, w in votes.items():
                credit = w[panel, :, minority]
                net[rule] = (credit * v).sum(1)
                requested = (credit[:, :, None] * choice['free'][group]).sum(1)
                close(net[rule], (requested * y[group]).sum(1))
                close(net[rule][constant], v[constant, 0])
                net[rule][constant] = v[constant, 0]
            close(low[constant], v[constant, 0])
            close(high[constant], v[constant, 0])
            low[constant] = high[constant] = v[constant, 0]
            joint = net['joint']
            assert np.all(low <= joint + 1.e-10) and np.all(joint <= high + 1.e-10)
            close(low[fixed], joint[fixed])
            for rule in ('local', 'fill', 'hard'):
                diff = joint - net[rule]
                close(diff[constant], 0.)
                result['joint_' + rule] = estimate(diff.reshape(n, 3).mean(1))
                if rule in ('local', 'hard'):
                    lower = low - net[rule]
                    close(lower[constant], 0.)
                    result['lower_' + rule] = estimate(lower.reshape(n, 3).mean(1))
            return result, nll, (low - net['local']).reshape(n, 3).mean(1)

        raw, before, _ = evaluate(*frozen[t]['raw'])
        cal, after, lower = evaluate(*frozen[t]['calibrated'])
        primary = dict(nll=estimate(before - after, factor=1., primary=True),
                       lower=estimate(lower, primary=True))
        close(primary['nll']['point'], raw['nll']['point'] - cal['nll']['point'])
        close(primary['lower']['point'], cal['lower_local']['point'])
        close(primary['lower']['ci'], cal['lower_local']['ci'])
        return dict(reader=t, sender=peer, n=n, blocks=blocks, masks=3, panels=3 * n,
                    headings=3 * n, mixed=int(mixed.sum()), mixed_panels=int(different.sum()),
                    seed=seed, rho=rho, tolerance=tol, validation=validation[t],
                    raw=raw, calibrated=cal, primary=primary)

    return {t: analyze(t, peer) for t, peer in pairs}


def _fine_bundle():
    import hashlib, itertools, json, types
    import numpy as np
    from pathlib import Path
    def uid(x):
        return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    _FINE_PLAN = 'a44530aa86c7c5dca43b5d07eb9eeb6d70b9965d82919df3e518a113c3c10748'
    _FINE_MODELS = {'25': ('Qwen2.5-7B-Instruct', 'cdc8c07b368353625e8145400184ef3a6e20858b7f7045dee4922d3d5b114fcf'), '3': ('Qwen3-8B', '750801952794b92631b4e8ebc13d0f3d05a44ca3be897fb90adac74c239b4b56')}
    _FINE_BASE = {'m4.py': 'e7102dc6c50b807d843393729c8ae74dab52aab382a8a5977688c0ca2099c6e4', 'runner.py': '39ad91eddcb9f8bcdd678a73fe97ed713654578d057c1d7f261833e6c3c30a53', 'attribution_trial.py': 'a1fb4d3bcf01ec6707febc7097b9eb2fa62bfb1e4ed20447f7b7bb0c98aca98b', 'attribution_batch.py': '46027c0f66b21c8e251b90c627b1d41449e73bec0aae24c333ea803c9ef91771'}
    _FINE_SHAPES = {'binary': (256, 3, 3, 2, 2), 'direct': (256, 3, 6, 3), 'informed': (256, 3, 6, 3)}
    PIN = '9bf1d49f2d419ac36519226e5fc0bd16f57b54a736370ecf583bd3bcacacf3d7'
    PHASES = ('binary', 'direct', 'informed')
    def within_sample(cache):
        """Build 128 positive and 128 negative GoEmotions triples in alternating order.

        cache is the directory containing the three pinned simplified Parquet files.
        Rows are (comment ID, cleaned text, emotion), in independent random order.
        The corpus identifies comments, not necessarily distinct human authors.
        """
        import hashlib
        import io
        import json
        import re
        import unicodedata
        from collections import Counter
        from pathlib import Path
        import pyarrow.parquet as pq

        seed = 27123164
        groups = 128
        sources = (
            ('train', 43410, 'b7d74279616ae7c9b8374ab62ea9f9d6504d36a577bb17f745d720dc2b0d4e76'),
            ('validation', 5426, 'd46ad5633c4fa41829d22d549743a7bf858d94129536a02af7280c281db5e63a'),
            ('test', 5427, 'fd0953e535ba2569edc6a1daaa1133f8e4b9071691d540c9bab812fda132bc26'),
        )
        labels = ('admiration amusement anger annoyance approval caring confusion curiosity '
                  'desire disappointment disapproval disgust embarrassment excitement fear '
                  'gratitude grief joy love nervousness optimism pride realization relief '
                  'remorse sadness surprise neutral').split()
        # Google Research GoEmotions sentiment_dict. Ignore ambiguous and neutral.
        polarities = {
            'positive': ('admiration amusement approval caring desire excitement gratitude '
                         'joy love optimism pride relief').split(),
            'negative': ('anger annoyance disappointment disapproval disgust embarrassment '
                         'fear grief nervousness remorse sadness').split(),
        }
        # Only collision with the previous MELD pool among otherwise eligible test
        # comments. Hash of the normalized utterance, not its surrounding dialogue.
        meld_overlap = 'b7362fc39261f2fb448cc27312e2387d84f19205bdc92dfa37228b5f10dd158b'

        def check(ok, reason):
            if not ok:
                raise ValueError(reason)

        def digest(text):
            return hashlib.sha256(text.encode('utf-8')).hexdigest()

        def rank(*parts):
            return digest(json.dumps([seed, *parts], separators=(',', ':'), ensure_ascii=False))

        def norm(text):
            return ' '.join(re.findall(r'\w+', text.casefold()))

        # Reconstruct the older sample exactly, including neutral examples and
        # contexts seen before the split caps. All raw rows count for uniqueness.
        freq_id, freq_text = Counter(), Counter()
        prior_id, prior_text, seen = set(), set(), set()
        old_counts = []
        for split, nrows, expected in sources:
            blob = (Path(cache) / ('go_' + split + '.parquet')).read_bytes()
            check(hashlib.sha256(blob).hexdigest() == expected, 'Unexpected source file: ' + split)
            table = pq.ParquetFile(io.BytesIO(blob)).read(use_threads=False)
            meta = json.loads(table.schema.metadata[b'huggingface'])
            check(table.num_rows == nrows and table.column_names == ['text', 'labels', 'id']
                  and meta['info']['features']['labels']['feature']['names'] == labels,
                  'Unexpected GoEmotions schema: ' + split)
            single = []
            for row in table.to_pylist():
                ident = 'go:' + row['id']
                s = row['text'].replace('_comma_', ',').replace('\x92', "'").replace('\x91', "'")
                text = ' '.join(unicodedata.normalize('NFKC', s).split())
                key = norm(text)
                freq_id[ident] += 1
                freq_text[key] += 1
                if text and len(row['labels']) == 1:
                    single.append((ident, text, labels[row['labels'][0]], key))
            counts = Counter()
            kept = []
            for ident, text, label, key in sorted(single, key=lambda x: digest('affect-memory-v1:' + x[0])):
                # The old context includes the common "Author:" prefix. Its empty
                # suffix is therefore still eligible for one position before capping.
                if key in seen:
                    continue
                seen.add(key)
                counts[label] += 1
                if split == 'train':
                    keep = counts[label] <= 128
                else:
                    keep = len(kept) < (1000 if split == 'validation' else 2600)
                if keep:
                    prior_id.add(ident)
                    prior_text.add(key)
                    kept.append((ident, key, label))
            old_counts.append(len(kept))
            if split == 'test':
                test = single
        check(old_counts == [3332, 1000, 2600] and len(prior_id) == len(prior_text) == sum(old_counts),
              'Prior GoEmotions selection mismatch')

        pools = {label: [] for classes in polarities.values() for label in classes}
        excluded = 0
        for ident, text, label, key in test:
            if label not in pools or not key or ident in prior_id or key in prior_text:
                continue
            if freq_id[ident] != 1 or freq_text[key] != 1:
                continue
            if digest(key) == meld_overlap:
                excluded += 1
                continue
            pools[label].append((ident, text, label))
        totals = {p: sum(len(pools[k]) for k in classes) for p, classes in polarities.items()}
        check(totals == {'positive': 637, 'negative': 391} and excluded == 1,
              'Unexpected eligible sample')

        def partition(polarity):
            classes = polarities[polarity]
            size = {k: len(pools[k]) for k in classes}
            check(min(size.values()) > 0, 'An emotion is missing')
            # Allocate 384 seats by largest remaining proportional deficit. This
            # minimizes squared quota errors subject to coverage and group capacity.
            quota = dict.fromkeys(classes, 1)
            total = totals[polarity]
            for _ in range(3 * groups - len(classes)):
                available = [k for k in classes if quota[k] < min(groups, size[k])]
                k = max(available, key=lambda x: (3 * groups * size[x] - total * quota[x],
                                                 rank('quota', polarity, x)))
                quota[k] += 1

            panels = [[] for _ in range(groups)]
            for k in sorted(classes, key=lambda x: (-quota[x], rank('class', polarity, x))):
                chosen = sorted(pools[k], key=lambda x: rank('pick', x[0]))[:quota[k]]
                # One item of this class per panel, filling shortest panels first.
                order = sorted(range(groups), key=lambda i: (len(panels[i]), rank('bin', polarity, k, i)))
                for i, item in zip(order, chosen):
                    panels[i].append(item)
            for i, panel in enumerate(panels):
                check(len(panel) == len({x[2] for x in panel}) == 3, 'Invalid panel')
                panel.sort(key=lambda x: rank('display', polarity, i, x[0]))
            check(Counter(r[2] for g in panels for r in g) == quota, 'Quota mismatch')
            return panels

        out = [(p, g) for pair in zip(partition('positive'), partition('negative'))
               for p, g in zip(('positive', 'negative'), pair)]
        ids = {i for _, g in out for i, _, _ in g}
        keys = {norm(t) for _, g in out for _, t, _ in g}
        check(len(ids) == len(keys) == 6 * groups and ids.isdisjoint(prior_id)
              and keys.isdisjoint(prior_text), 'Repeated or previously selected comment')
        return out

    within_sample = types.SimpleNamespace(within_sample=within_sample)
    def fine_truth(cache):
        import re
        items=within_sample.within_sample(cache)
        assert uid(items)==PIN
        rows=[];answer=[];literal=[]
        for n,(tone,group) in enumerate(items):
            assert tone==['positive','negative'][n%2]
            labels=sorted(label for _,_,label in group)
            texts=[s for _,s,_ in group]
            source={l:i for i,(_,_,l) in enumerate(group)}
            rows.append([texts,labels])
            answer.append([source[l] for l in labels])
            literal.append(any(re.search(r'\b'+re.escape(l)+r'\b',s,re.I) for l in labels for s in texts))
        return rows,dict(gold=np.array(answer,dtype='i1'),literal=np.array(literal,dtype='i1'))

    fp = types.SimpleNamespace(PIN=PIN, fine_truth=fine_truth)
    def fine_prompts(rows,phase):
        import itertools
        assert phase in PHASES
        system='You are a careful reader. Use only the statements provided.'
        for comments,labels in rows:
            assert len(set(comments))==len(set(labels))==3 and labels==sorted(labels)
            if phase=='binary':
                for text in comments:
                    for label in labels:
                        for a,b in [('Yes','No'),('No','Yes')]:
                            yield [dict(role='system',content=system),dict(role='user',content=(
                                'Utterance: '+text+'\nDoes the label "'+label+'" describe the emotion expressed in this utterance?\nA. '+a+'\nB. '+b+'\nReply with A or B only.'))]
            else:
                prefix=''
                if phase=='informed':
                    prefix='The three utterances have the labels '+', '.join(labels)+'. Each label belongs to exactly one utterance. Consider all three assignments together.\n'
                for label in labels:
                    q=prefix+'Which of these utterances best expresses the emotion "'+label+'"?'
                    for p in itertools.permutations(comments):
                        yield [dict(role='system',content=system),dict(role='user',content=(
                            q+'\n'+'\n'.join(k+'. '+v for k,v in zip('ABC',p))+'\nReply with A, B or C only.'))]

    ft = types.SimpleNamespace(RESEARCH={'timing': 'Additional experiment after R10. The masking theorem and prior GoEmotions comparisons were known. No model judgments on these groups were examined. Local plan before new calls.', 'population': 'New GoEmotions comments. Exclude neutral, ambiguous, multi-label, duplicates and previously used items under within_sample.py. 128 positive and 128 negative triples, each with three different emotions sharing one sentiment according to the Google Research sentiment_mapping.json, seed 27123164. A source is a review text. No author identity, dialogue, or team outcome is inferred.', 'design': 'Present an alphabetized inventory with no mapping. Order of comments independent of their label. Binary fit judgments for nine pairs and reversed answer codes. Direct chooses source from three comments in each of six possible orders. Informed direct has the same task and budget plus the full inventory and the one-to-one rule. Arithmetic mean of the realigned probabilities, top-1 with uniform tie splitting. All options and permutations are used. No hidden states or optimization against reference outcomes. Each of the three strategies makes 18 scoring calls per triple.', 'contrasts': 'Four primary paired estimates: direct change in source accuracy from independent binary Local to balanced EmoBind on all three targets with all text visible, and lower endpoint for assigning the blank at .90 retention minus one third, for each of two readers. A correct blank is guaranteed only when the true source is the only eligible leader. Use exact three-column solver with 1e-7 nat slack, keep zero-C panels unresolved. Top ties within 1e-10 in logs split equally. The masked column is zeroed before normalizing and no baseline sees that target word. Only the other two emotion labels are available. Restoring a held-out label is measured by the original comment it belongs to, no welfare or answer repair.', 'alternatives': 'On complete panels include Row, hard assignment, Direct and Informed direct and balancing on each direct baseline with realigned choice probabilities averaged before taking natural logarithms. No free commentary enters a pair query. Report both polarities separately, the subset with no whole word literally matching any of the three target emotion names in any of its comments (case insensitive) and overall. On masked panels include Fill, Row and hard, triggered only by visible labels. Report actual accuracy, forced fraction, forced but wrong, lower and upper at .25,.50,.90, and exact critical fraction. The comparison with Fill is secondary. Report gains in percentage points. No hyperparameter selection.', 'inference': '10000 paired bootstrap samples stratified equally by positive and negative panels, seed 27123165. Each sample retains all options and omissions from the same triple. Fixed two-sided Bonferroni 98.75 percent intervals for the four primary tests. Other paired intervals at 95 percent descriptive. Never stop or select a result based on significance. No gold link on inference host for this study.', 'hardware': 'Qwen2.5-7B-Instruct and Qwen3-8B, no thinking, BF16, GPU, uncached forward passes, exact logits of the indicated answer letters. Use aggregate indexed logs.'}, fine_prompts=fine_prompts)
    def _fine_freeze(freeze):
        assert uid(freeze) == _FINE_PLAN and freeze['sample'] == fp.PIN
        rules = freeze['details']
        assert rules['plan'] == ft.RESEARCH and freeze['total'] == 2 * rules['calls'] == 27648
        assert set(rules['fingerprints']) == set(_FINE_SHAPES)
        assert set(freeze['files']) == {'onedevice.py', 'idle_score.sh', 'fineaffect.py', 'affect_panels.gz'}
        assert set(freeze['local']) == {'fine_prepare.py', 'within_sample.py'}
        return rules

    def _fine_worker(record, tag, files, manifest, freeze):
        assert record['study'] == 'fineaffect' and record['tag'] == tag
        assert record['rules'] == freeze['details'] and files == {**_FINE_BASE, **freeze['files']}
        assert uid(manifest) == _FINE_MODELS[tag][1]
        assert record['letters'] == [32, 33, 34] and record['seed'] == 27122026
        assert record['device'] == 'cuda:0' and record['dtype'] == 'bfloat16' and record['threads'] == 3
        chat = dict(add_generation_prompt=True, tokenize=True)
        if tag == '3':
            chat['enable_thinking'] = False
        assert record['chat'] == chat

    def _fine_prompts(rows, phase, rules):
        """Inspect each logical item independently of the worker's iteration order."""
        prompts = list(ft.fine_prompts(rows, phase))
        assert len(rows) == 256 and uid(rows) == rules['panels']
        assert len(prompts) == 4608 and uid(prompts) == rules['fingerprints'][phase]
        perms = tuple(itertools.permutations(range(3)))
        for item, prompt in enumerate(prompts):
            group, offset = divmod(item, 18)
            texts, labels = rows[group]
            assert len(texts) == len(set(texts)) == 3 and labels == sorted(set(labels)) and len(labels) == 3
            if phase == 'binary':
                pair, flip = divmod(offset, 2)
                source, label = divmod(pair, 3)
                answer = ('No', 'Yes') if flip else ('Yes', 'No')
                lines = ['Utterance: ' + texts[source],
                         'Does the label "' + labels[label] + '" describe the emotion expressed in this utterance?',
                         'A. ' + answer[0], 'B. ' + answer[1], 'Reply with A or B only.']
            else:
                label, order = divmod(offset, 6)
                lines = []
                if phase == 'informed':
                    lines.append('The three utterances have the labels ' + ', '.join(labels) +
                                 '. Each label belongs to exactly one utterance. Consider all three assignments together.')
                lines.append('Which of these utterances best expresses the emotion "' + labels[label] + '"?')
                lines.extend(letter + '. ' + texts[i] for letter, i in zip('ABC', perms[order]))
                lines.append('Reply with A, B or C only.')
            assert prompt == [dict(role='system', content='You are a careful reader. Use only the statements provided.'),
                              dict(role='user', content='\n'.join(lines))]
        order = sorted(range(len(prompts)), key=lambda i: (len(prompts[i][1]['content']), i))
        return prompts, np.asarray(order, dtype=np.int32)

    def _fine_seal(data, phase, tag, archive, rules):
        """Bind the item-indexed scores to the archived execution order and batch accounting."""
        return uid([_FINE_PLAN, 'fineaffect' + tag, archive, _FINE_MODELS[tag][1], phase,
                    rules['fingerprints'][phase], data[phase + 'order'].tolist(),
                    data[phase + tag].tolist(), data[phase + 'tokens' + tag].tolist(),
                    data[phase + 'batches' + tag].tolist()])

    def _fine_arrays(data, freeze, archives, sample=None):
        if not __debug__:
            raise RuntimeError('Run with assertions enabled.')
        rules = _fine_freeze(freeze)
        fields = {'gold', 'literal'}
        gold, literal = data['gold'], data['literal']
        assert gold.shape == (256, 3) and gold.dtype.kind in 'iu'
        assert np.all(np.sort(gold, axis=1) == np.arange(3))
        assert literal.shape == (256,) and literal.dtype.kind in 'iu' and np.isin(literal, (0, 1)).all()
        assert uid({k: data[k].tolist() for k in fields}) == freeze['reference']
        if sample is not None:
            rows, truth = sample
            for key in fields:
                np.testing.assert_array_equal(data[key], truth[key])
        assert set(archives) == set(_FINE_MODELS) and len(set(archives.values())) == 2
        for phase, shape in _FINE_SHAPES.items():
            fields.add(phase + 'order')
            order = data[phase + 'order']
            assert order.shape == (4608,) and order.dtype.kind in 'iu'
            np.testing.assert_array_equal(np.sort(order), np.arange(4608))
            if sample is not None:
                np.testing.assert_array_equal(order, _fine_prompts(rows, phase, rules)[1])
            for tag, archive in archives.items():
                assert len(bytes.fromhex(archive)) == 32
                fields.update(phase + k + tag for k in ('', 'tokens', 'batches', 'seal'))
                logits = data[phase + tag]
                tokens = data[phase + 'tokens' + tag]
                batches = data[phase + 'batches' + tag]
                seal = data[phase + 'seal' + tag]
                assert logits.shape == shape and logits.dtype.kind == 'f' and np.isfinite(logits).all()
                assert tokens.shape == shape[:-1] and tokens.dtype.kind in 'iu' and (tokens > 0).all()
                assert batches.shape == (288,) and batches.dtype.kind in 'iu' and (batches > 0).all()
                np.testing.assert_array_equal(batches, tokens.ravel()[order].reshape(-1, 16).sum(1))
                assert seal.shape == (32,) and seal.dtype == np.dtype('u1')
                assert seal.tobytes().hex() == _fine_seal(data, phase, tag, archive, rules)
        assert set(data) == fields
        return data

    def _fine_journal(journal):
        note, = (q for q in journal['notes'] if q['study'] == 'fineaffect' and q['entry'] == 'plan')
        freeze = note['rule']
        rules = _fine_freeze(freeze)
        archives = {}
        for tag, (model, key) in _FINE_MODELS.items():
            r = journal['completed']['fineaffect' + tag]
            assert note['local_event'] < r['ingest_event'] and note['saved'] <= r['ingested']
            # These two times share a worker clock. Ingest times use the local clock.
            assert r['protocol_saved'] <= r['finished']
            assert r['checkpoint'] == model and r['model_digest'] == key
            _fine_worker(r, tag, r['code_and_assets'], journal['manifests'][key], freeze)
            assert r['rule_digest'] == uid(rules) and r['calls'] == rules['calls']
            assert r['counts'] == dict.fromkeys(_FINE_SHAPES, 4608)
            archives[tag] = r['archive_sha256']
        return freeze, archives

    def fine_verify(cache=None, root=None):
        """Replay the bundle. A directory of three original GoEmotions files is optional."""
        if not __debug__:
            raise RuntimeError('Run with assertions enabled.')
        root = Path(ROOT if root is None else root)
        freeze, archives = _fine_journal(json.loads((root / 'protocols.json').read_text(encoding='utf-8')))
        with np.load(root / 'scores.npz', allow_pickle=False) as store:
            data = {k[6:]: store[k] for k in store if k.startswith('fine__')}
        sample = None if cache is None else fp.fine_truth(cache)
        _fine_arrays(data, freeze, archives, sample)
        print('Verified 27648 same-valence calls, scores, batch token counts and',
              'reconstructed prompts and labels.' if sample is not None else 'archived prompt and reference digests.')
        return data

    return fine_verify
fine_verify = _fine_bundle()
def fine_value(d):
    """Return source accuracy in percent and paired changes in percentage points.

    Gold maps each alphabetized label to a source row. A masked assessment
    scores only the blank, once per possible omission. Forced and forced_wrong
    both use all blanks in the stratum. Critical fractions use [0,1], C uses
    nats per label. Only the four primary contrasts have adjusted intervals.
    """
    import itertools
    import numpy as np
    from scipy.special import logsumexp, softmax

    n, seed, draws, alpha = 256, 27123165, 10000, .05 / 4
    tol, zero = 1.e-7, 1.e-10
    names, idx = np.arange(3), np.arange(n * 3)
    group, blank = np.divmod(idx, 3)
    perm = np.array(list(itertools.permutations(range(3))))
    match = np.eye(3)[perm]
    spare = ((names[None, None, :] != names[:, None, None]) &
             (names[None, None, :] != names[None, :, None])).astype(float)
    spare /= spare.sum(2, keepdims=True)

    def array(key, shape):
        x = np.asarray(d[key], dtype=float)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(('Expected finite inputs', key, shape))
        return x

    def close(a, b, atol=1.e-10):
        np.testing.assert_allclose(a, b, atol=atol, rtol=0.)

    def balanced(s):
        # Full row and column scaling, in logs. The warm start only adds
        # row/column offsets. Stop at the reference solver's residual check.
        z = s.copy()
        for _ in range(14):
            for axis in (1, 2):
                z -= logsumexp(z, axis=axis, keepdims=True)
        z -= logsumexp(z, axis=1, keepdims=True)
        try:
            with np.errstate(divide='raise', invalid='raise', over='raise', under='ignore'):
                z = em.cut_balance(z)
        except (ArithmeticError, np.linalg.LinAlgError):
            z = np.stack([em.balance(x) for x in s])
        a = np.exp(z)
        close(a.sum(1), 1.)
        close(a.sum(2), 1., 1.e-8)
        return z

    def direct(raw):
        # perm[p,letter] is the row shown at that letter. Undo the six
        # orderings before taking the arithmetic mean, even for tiny scores.
        logp = raw - logsumexp(raw, axis=3, keepdims=True)
        aligned = np.take_along_axis(logp, perm.argsort(1)[None, None, :, :], axis=3)
        s = (logsumexp(aligned, axis=2) - np.log(6.)).transpose(0, 2, 1)
        close(np.exp(s), np.einsum('gjpa,pai->gij', softmax(raw, axis=3), match) / 6.)
        return em.vote(s, axis=1), em.vote(balanced(s), axis=1)

    def binary(s):
        z = balanced(s)
        row = s - logsumexp(s, axis=2, keepdims=True)
        utility = np.einsum('gij,kij->gk', s, match)
        hard = np.einsum('gk,kij->gij', em.vote(utility, axis=1), match)
        votes = dict(local=em.vote(s, axis=1), joint=em.vote(z, axis=1),
                     row=em.vote(row, axis=1), hard=hard)
        return z, votes

    def masked(s):
        # Only binary scores of the two visible labels enter any rule here.
        x = s[group].copy()
        x[idx, :, blank] = 0.
        z, votes = binary(x)
        local = votes['local']
        a, b = local[idx, :, (blank + 1) % 3], local[idx, :, (blank + 2) % 3]
        selected = {k: w[idx, :, blank] for k, w in votes.items()}
        selected['fill'] = np.einsum('gi,gj,ijk->gk', a, b, spare)
        close(selected['local'], 1. / 3.)
        delta = z - (x - logsumexp(x, axis=1, keepdims=True))
        C = np.maximum(0., (np.exp(z) * delta).sum((1, 2)) / 3.)
        close(np.einsum('gij,kij->gk', delta, match) / 3., np.repeat(C[:, None], 6, axis=1), tol)
        gamma = forced_winner(x)[idx, :, blank]
        close(gamma.max(1), C, tol)
        if gamma.min() < -tol:
            raise ArithmeticError('The uniform blank must admit every source at zero gain.')
        tied = (selected['joint'] > 0.).sum(1) > 1
        tiny = C <= zero
        second = np.sort(gamma, axis=1)[:, 1]
        critical = np.divide(second, C, out=np.ones_like(C), where=~(tied | tiny)).clip(0., 1.)
        eligible = {}
        for level in (25, 50, 90):
            allowed = gamma >= C[:, None] * (level / 100.) - tol
            allowed[tiny] = True
            if not np.all(allowed | (selected['joint'] == 0.)):
                raise ArithmeticError('Joint winner missing from the weak support.')
            unique = ~(tied | tiny) & (second < C * (level / 100.) - tol)
            np.testing.assert_array_equal(allowed.sum(1) == 1, unique)
            eligible[str(level)] = allowed
        assert np.all(~eligible['90'] | eligible['50']) and np.all(~eligible['50'] | eligible['25'])
        return selected, eligible, C, critical, tiny, tied

    # Fixed policy construction precedes access to reference assignments.
    forecasts = {}
    for t in ('25', '3'):
        s = em.scores(array('binary' + t, (n, 3, 3, 2, 2))).mean(-1)
        _, full = binary(s)
        for key in ('direct', 'informed'):
            full[key], full[key + '_joint'] = direct(array(key + t, (n, 3, 6, 3)))
        forecasts[t] = full, masked(s)

    raw_gold = array('gold', (n, 3))
    if not np.all(np.sort(raw_gold, axis=1) == names):
        raise ValueError('Each label must have a different source in its triple.')
    gold = raw_gold.astype(int)
    literal = array('literal', (n,))
    if not np.isin(literal, (0, 1)).all():
        raise ValueError('Expected one binary literal-word indicator per triple.')
    positive = np.arange(n) % 2 == 0
    subsets = dict(all=np.ones(n, bool), positive=positive, negative=~positive, nonliteral=literal == 0)

    # The same 128+128 draws apply to both models, every option, every
    # omission and every contrast. Recount subset membership within a draw.
    sample = np.random.default_rng(seed).integers(n // 2, size=(draws, 2, n // 2), dtype=np.int32)
    sample *= 2
    sample[:, 1] += 1
    freq = np.zeros((draws, n))
    np.add.at(freq, (np.arange(draws)[:, None, None], sample), 1.)
    close(freq[:, positive].sum(1), n / 2)
    close(freq[:, ~positive].sum(1), n / 2)

    def reader(t):
        full, (selected, eligible, C, critical, tiny, tied) = forecasts[t]
        complete, hidden, bounds = {}, {}, {}
        for k, w in full.items():
            close(w.sum(1), 1.)
            complete[k] = np.take_along_axis(w, gold[:, None, :], axis=1)[:, 0]
        for k, w in selected.items():
            close(w.sum(1), 1.)
            hidden[k] = w[idx, gold.ravel()].reshape(n, 3)
        for level, allowed in eligible.items():
            fixed = (allowed.sum(1) == 1).reshape(n, 3)
            hit = allowed[idx, gold.ravel()].reshape(n, 3)
            lower = fixed & hit
            wrong = fixed & ~hit
            if not np.all((lower <= hidden['joint']) & (hidden['joint'] <= hit)):
                raise ArithmeticError('Realized blank accuracy outside the outer bounds.')
            np.testing.assert_array_equal(lower.astype(int) + wrong, fixed)
            bounds[level] = dict(forced=fixed, forced_wrong=wrong, lower=lower, upper=hit,
                                 lower_minus_chance=lower - 1. / 3.)

        def summarize(mask, overall):
            count = int(mask.sum())
            result = dict(n=count, targets=3 * count, positive=int((mask & positive).sum()),
                          negative=int((mask & ~positive).sum()))
            if not count:
                return result
            F = freq[:, mask]
            denom = F.sum(1)
            ok = denom > 0.
            batch = []

            def estimate(x, primary=False):
                z = np.asarray(x, dtype=float).reshape(n, 3)[mask].mean(1) * 100.
                leaf = dict(point=float(z.mean()), n=count, draws=int(ok.sum()))
                batch.append((leaf, z, primary))
                return leaf

            def comparisons(scores, primary=False):
                accuracy = {k: estimate(v) for k, v in scores.items()}
                diff = {k: estimate(scores['joint'] - v, primary and k == 'local')
                        for k, v in scores.items() if k != 'joint'}
                return dict(accuracy=accuracy, joint_minus=diff)

            result['complete'] = comp = comparisons(complete, overall)
            comp['balancing'] = {k: estimate(complete[k + '_joint'] - complete[k])
                                 for k in ('direct', 'informed')}
            comp['informed_minus_direct'] = estimate(complete['informed'] - complete['direct'])
            result['masked'] = omit = comparisons(hidden)
            omit['retention'] = {
                level: {k: estimate(x, overall and level == '90' and k == 'lower_minus_chance')
                        for k, x in values.items()} for level, values in bounds.items()}
            keep = mask[group]
            crit = critical[keep]
            omit['critical'] = dict(mean=float(crit.mean()), median=float(np.median(crit)),
                                    q25=float(np.quantile(crit, .25)), q75=float(np.quantile(crit, .75)),
                                    C=float(C[keep].mean()), zero=int(tiny[keep].sum()),
                                    ties=int(tied[keep].sum()))
            z = np.column_stack([v for _, v, _ in batch])
            b = (F @ z)[ok] / denom[ok, None]
            limits = np.quantile(b, [.025, .975, alpha / 2, 1. - alpha / 2], axis=0)
            for j, (leaf, _, primary) in enumerate(batch):
                leaf['ci'] = limits[:2, j].tolist()
                if primary:
                    assert overall and leaf['draws'] == draws
                    leaf.update(alpha=alpha, adjusted=limits[2:, j].tolist())
            return result

        out = {k: summarize(mask, k == 'all') for k, mask in subsets.items()}
        out.update(n=n, targets=3 * n, seed=seed, draws=draws, tolerance=tol, zero_tolerance=zero)
        out['primary'] = dict(gain=out['all']['complete']['joint_minus']['local'],
                              lower=out['all']['masked']['retention']['90']['lower_minus_chance'])
        assert out['positive']['n'] == out['negative']['n'] == 128
        return out

    return {t: reader(t) for t in ('25', '3')}


ROOT=Path(__file__).resolve().parent
def uid(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
@functools.lru_cache(maxsize=3)
def weights(n,seed,family):
    assert not family
    ind=np.random.default_rng(seed).integers(n,size=(10000,n),dtype=np.int32)
    freq=np.zeros((10000,n))
    np.add.at(freq,(np.arange(10000)[:,None],ind),1.)
    return freq/n
def assert_close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1.e-7)
def rotated(z):
    return np.mean(np.stack([np.roll(softmax(z[:,i],axis=-1),i,axis=-1) for i in range(3)]),0)
def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k,v in x.items():verify(v,y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y):verify(a,b)
    elif isinstance(x,str) or x is None:assert x==y
    else:assert_close(x,y)
def assign_and_request(stems,threads,reader,*,roster=(0,1,2),byline=(0,1,2),channel=0,prior=None,
                       rule="joint",policy="free",tie_draw=None):
    """Request from the three people in PEOPLE order, with no access to a solution or sender key.
    stems are question strings in PEOPLE order. Each unnamed thread is a pair
    (topic heading or None, adverse bit). Order is arbitrary. For channel 0, 1 means
    disappointed and 0 means pleased. The other channels follow CUES. The caller can
    optionally supply (incorrect_bits, uncertain_bits) in PEOPLE order for channel 0.
    reader(messages, letters) returns next-token logits in the supplied letter order.
    A tie is resolved by one uniform draw; pass a value in [0,1) for a seeded run.
    The returned three probabilities specify the final choice, conditional on that draw.
    """
    if len(stems)!=3 or len(threads)!=3 or not all(isinstance(s,str) for s in stems):raise ValueError('Three named questions and three unsigned threads required.')
    if sorted(roster)!=[0,1,2] or sorted(byline)!=[0,1,2]:raise ValueError('Supply permutations of the three people.')
    if rule not in ('joint','local','row','hard','exclusion') or policy not in ('follow','free'):raise ValueError('Unknown rule.')
    if channel not in range(4) or (prior is not None and (channel!=0 or np.asarray(prior).shape!=(2,3) or not np.isin(prior,[0,1]).all())):raise ValueError('Unknown channel or invalid signed judgments.')
    x=[dict(question=k) for k in stems]
    label=np.asarray([b for h,b in threads])
    if not np.isin(label,[0,1]).all():raise ValueError('The communicated reactions are binary.')
    label=label.astype(int)
    if tie_draw is None:tie_draw=random.random()
    if not 0<=tie_draw<1:raise ValueError('Uniform tie draw outside [0,1).')
    m=int(label.sum())
    q=np.zeros((3,3))
    calls=0
    def ask(group,letters):
        nonlocal calls
        z=np.asarray([reader(p,letters) for p in group],float)
        if z.shape!=(len(letters),len(letters)) or not np.isfinite(z).all():raise ValueError('Unexpected answer logits.')
        calls+=len(group)
        return z
    for i in range(3):
        for j,(s,b) in enumerate(threads):
            if s is None:continue
            q[i,j]=em.scores(ask(local(x[i],s),'AB')).mean()
    if m in (1,2):
        j=int(np.where(label==int(m==1))[0][0])
        if rule=='local':p=em.vote(q[:,j])
        elif rule=='row':p=em.vote((q-logsumexp(q,axis=1,keepdims=True))[:,j])
        elif rule=='hard':
            perm=np.array(list(itertools.permutations(range(3))))
            score=np.array([q[list(o),np.arange(3)].sum() for o in perm])
            p=np.eye(3)[perm[:,j]].T@em.vote(score)
        else:
            if rule=='exclusion':q[:,j]=0.
            p=em.vote(em.balance(q)[:,j])
        i=min(int(np.searchsorted(np.cumsum(p),tie_draw,side='right')),2)
        report=np.full(3,int(m==2))
        report[i]=int(m==1)
    else:
        j=None;p=None;report=label.copy()
    if policy=='follow':
        request=report/m if m else np.ones(3)/3
    else:
        oq=named(x,(roster,byline,None),channel,report,prior)
        request=rotated(ask(oq,'ABC')[None])[0]
    return dict(request=request,calls=calls,reactions=report,minority_thread=j,author=p)

def check_unsigned(d,items,head,t):
    """Replay real masks as anonymous threads. The routine under test sees no author indexes, keys, or downstream outcomes."""
    other='3' if t=='25' else '25'
    group_bits=(aligned(d['opinion'+other]).mean(-1)>0).reshape(-1,3,4).astype(int)
    ruled=source(aligned(d['link'+t]).mean(-1))[0]
    people=triples(items)
    calls=cases=0
    for a,(x,H,maps,w) in enumerate(zip(people,triples(head),layout(),group_bits)):
        roster,byline,order=maps
        for h in range(3):
            threads=[(None if j==h else H[k],int(w[k,0])) for j,k in enumerate(order)]
            logits=[(q,z) for i in range(3) for j,k in enumerate(order) if j!=h
                    for q,z in zip(local(x[i],H[k]),d['link'+t][a,i,k])]
            z1=d['choice'+t][a,0]
            for rule in (('joint','full'),('local','local')):
                # Simulate a memory-free logit endpoint. Only exact request text is accepted.
                mapping={uid(q):s for q,s in logits}
                for v,vec in enumerate(VECTORS):
                    for q,z in zip(named(x,maps,0,vec),z1[v]):mapping[uid(q)]=z
                def backend(q,letters):
                    z=mapping[uid(q)]
                    assert len(letters)==len(z)
                    return z
                ans=assign_and_request([i['question'] for i in x],threads,backend,roster=roster,byline=byline,
                                       rule=rule[0],tie_draw=.375)
                assert ans['calls']==15
                if ans['minority_thread'] is not None:
                    k=order[ans['minority_thread']]
                    assert_close(ans['author'],ruled[rule[1]][a,order[h],:,k])
                slot=VECTORS.index(tuple(ans['reactions']))
                assert_close(ans['request'],rotated(z1[slot][None])[0])
                calls+=ans['calls'];cases+=1
    print('Reader',t,'verified',cases,'complete anonymous requests and',calls,'logit lookups, including repeated uses.')

def raw(d,meta,path):
    items,answers=build(path)
    assert uid(items)==meta['item_hash']
    assert [[a['split'],a['id']] for a in items]==meta['ids']
    assert_close(answers,d['gold'])
    checks=meta['checks'].copy()
    def verify_phase(run,phase,inputs,outputs):
        inp=list(inputs)
        if isinstance(outputs,np.ndarray):outputs=outputs.tolist()
        assert len(inp)==len(outputs)
        payload=set()
        for x,y in zip(inp,outputs):
            assert len(x)==len(y)
            payload.add(uid([[a,b] for a,b in zip(x,y)]))
        assert uid(sorted(payload))==checks.pop(run+'_'+phase),(run,phase)
    initial=[[ad.query(x)] for x in items]
    verify_phase('bookdraft25','draft',initial,d['draft'][:,None,:])
    verify_phase('bookdraft25','topic',[[topic(x)] for x in items],[[s] for s in meta['topics']])
    proposals=d['draft'].argmax(1)
    head=[' '.join(s.split()) or '[empty]' for s in meta['topics']]
    assert_close(topic_terms(items,head),d["terms"])
    for t in ('25','3'):
        reader='bookprivate'+t
        other='3' if t=='25' else '25'
        verify_phase(reader,'expert',initial,d['expert'+t][:,None,:])
        verify_phase(reader,'source',pairmatch(items,head),d['link'+t].reshape(-1,2,2))
        for j,(c,_,_) in enumerate(CUES):
            verify_phase(reader,c,responses(items,proposals,j),d['opinion'+t][:,j])
            verify_phase('bookfree'+t,c,signed((items,layout()),j),d['choice'+t][:,j].reshape(-1,3,3))
        v=(aligned(d['opinion'+other]).mean(-1)>0).astype(int).tolist()
        arg=items,layout(),head,v
        verify_phase('bookoverlay'+t,'anchor',anchored(arg),d['anchor'+t].reshape(-1,3,3))
        verify_phase('bookoverlay'+t,'direct',direct(arg),d['direct'+t].reshape(-1,3,3))
        check_unsigned(d,items,head,t)
        if 'near_group'+t in d:
            teams,similarities=near_clusters(items)
            assert_close(teams,d['near_group'+t])
            assert_close(similarities,d['near_sim'+t])
            near=tuple([x[i] for tri in teams for i in tri] for x in (items,head,v))
            for phase,m in [('link',2),('choice',3),('request',3)]:
                verify_phase('neighbor'+t,phase,near_prompts(near,phase),d['near_'+phase+t].reshape(-1,m,m))
        if 'budget_direct'+t in d:
            for phase in ('direct','identify'):
                verify_phase('fairdirect'+t,phase,fair_rows(arg,phase),d['budget_'+phase+t].reshape(-1,3,3))
        if 'role_one'+t in d:
            for k,n,m in [(1,'one',9),(2,'two',3)]:
                verify_phase('address'+t,n,addr_rows(items,k),d['role_'+n+t].reshape(-1,m,3))
        # Hash every prompt and vector, preserving multiplicity when the same text has different cache entries.
        if 'tasktrace'+t+'_memory' in checks:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                tasks=archive['trace'+t+'__keys']
                cache_scores=archive['trace'+t+'__scores']
            where=layout()
            totals=[]
            for key,block in zip(tasks,cache_scores):
                r=stimulus(key.tolist(),items,where)
                for z in range(2):
                    prefix=before(r,z)[0]
                    for arm in range(4):
                        totals.append(uid([[chat(prefix+suffix),a.tolist()] for suffix,a in zip(after(r),block[z,arm])]))
            assert uid(sorted(totals))==checks.pop('tasktrace'+t+'_memory')
            print('Verified reader',t,'and',6*len(totals),'cache suffixes and scores.')
        if 'latepolicy'+t+'_memory' in checks:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                keys=archive['late'+t+'__keys']
                rscore=archive['late'+t+'__scores']
            assert_close(keys,[(g,i,j,1) for g,i,j,k in random_pairs()[166:]])
            where=layout();totals=[]
            for index,block in enumerate(rscore):
                r=stimulus(keys[index].tolist(),items,where)
                for z in range(2):
                    prefix=before(r,z)[0]
                    for arm in range(4):
                        totals.append(uid([[common_chat(prefix+suffix),a.tolist()] for suffix,a in zip(goal_after(r),block[z,arm])]))
            assert uid(sorted(totals))==checks.pop('latepolicy'+t+'_memory')
            print('Verified',12*len(totals),'queries under opposing decisions, reader',t)
            if 'goalhigha'+t+'_goals' in checks:
                with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                    gscore=archive['goalfp'+t+'__scores']
                np.testing.assert_equal(gscore.shape,(166,2,5,24,3))
                for first,v in enumerate('abcd'):
                    requests=[]
                    for index in range(first,len(gscore),4):
                        r=stimulus(keys[index].tolist(),items,where)
                        tails=list(focused_after(r))
                        assert tails[:12]==list(goal_after(r)) and len(set(tails))==24
                        requests.append([common_chat(before(r,z)[0]+s) for z in range(2) for a in range(5) for s in tails])
                    verify_phase('goalhigh'+v+t,'goals',requests,gscore[first::4].reshape(-1,240,3))
                print('Verified',166*240,'full-precision suffix and end-to-end queries, reader',t)
        if 'pairedprompt'+t+'_memory' in checks:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                keys=archive['common'+t+'__keys']
                rscore=archive['common'+t+'__scores']
            assert_close(keys,[(g,i,j,1) for g,i,j,k in random_pairs()[166:]])
            where=layout();totals=[]
            for index,block in enumerate(rscore):
                r=stimulus(keys[index//2].tolist(),items,where)
                r['long']=bool(index%2)
                for z in range(2):
                    prefix=common_before(r,z)[0]
                    for arm in range(4):
                        totals.append(uid([[common_chat(prefix+suffix),a.tolist()] for suffix,a in zip(common_after(r),block[z,arm])]))
            assert uid(sorted(totals))==checks.pop('pairedprompt'+t+'_memory')
            print('Verified',24*len(totals),'queries to shared memory, reader',t)
    if 'external' in d:
        words=(aligned(d['opinion3']).mean(-1)>0).astype(int).tolist()
        ppl=items,layout(),words
        raw_groups=[]
        for i,task in enumerate(['given','free']):
            z=np.empty((166,8,3,3))
            for u,(_,signature_order,_) in enumerate(layout()[166:]):
                ids=[]
                for b in VECTORS:
                    if b[signature_order[-1]]:continue
                    v=list(b);v[signature_order[-1]]=1
                    ids.extend((VECTORS.index(b),VECTORS.index(tuple(v))))
                z[u]=d['external'][u,i,ids]
            verify_phase('outsidell',task,pairgroups(ppl,i==0),z.reshape(166*4,6,3))
            raw_groups.append(z)
        assert_close(d['external'],reconstruct(ppl,np.stack(raw_groups,axis=1)))
    assert not checks
    print('Verified',len(items),'keys and the prompt-to-output mappings in all',len(meta['checks']),'phases.')
def main():
    with np.load(ROOT/'scores.npz',allow_pickle=False) as store:
        d={k.split('__',1)[1]:store[k] for k in store if k.startswith('openbook__')}
    meta=json.load(gzip.open(ROOT/'openbook.json.gz'))
    ref=json.loads((ROOT/'results.json').read_text())
    assert_close(d['layout'],layout())
    path=Path(sys.argv[1]) if len(sys.argv)>1 else None
    cqfile=path/'cqa-validation.parquet' if path and ('commonsense' in ref or 'devicepilot' in ref) else None
    have_cq=cqfile is not None and cqfile.is_file()
    full=path is not None and (not have_cq or any((path/(n+'.parquet')).is_file()
                    for n in ('train','test','validation','openbook-test','openbook-validation')))
    if full:raw(d,meta,path)
    if 'appraisal' in ref:
        appraisal_verify(ref['appraisal'],path if full else None)
    if 'decisionbounds' in ref:
        verify(decompose(d),ref['decisionbounds'])
        print('Verified error targeting and replacement quality and all eight attainable solver outcomes.')
    if 'forecastbench' in ref:
        verify(benchmark(d),ref['forecastbench'])
        print('Verified analytic and empirical forecast baselines and residual terms for all 24 settings.')
    if 'commonsense' in ref:
        with np.load(ROOT/'scores.npz',allow_pickle=False) as store:
            data={k[4:]:store[k] for k in store if k.startswith('cq__')}
        cq_verify(data,meta['commonsense'],ref['commonsense'],cqfile if have_cq else None,full)
    if 'devicepilot' in ref:
        device_verify(meta,ref,cqfile if have_cq else None,full)
    if 'cqmatch' in ref:
        with np.load(ROOT/'scores.npz',allow_pickle=False) as store:verify(cqmatch_scores(store),ref['cqmatch'])
        print('Verified matched source and priority effects on all CommonsenseQA reviews.')
    if 'forced' in ref:
        with np.load(ROOT/'scores.npz',allow_pickle=False) as store:verify(winner_results(d,store),ref['forced'])
        print('Verified constrained source predictions and attainable decision bounds for all panels.')
    if 'scale' in ref:
        given_scale=scale_verify(path if path and (path/'easy-test.parquet').is_file() else None)
        shape=scale_bound(given_scale)
        verify(dict(sizes=shape,value=scale_value(given_scale),certificate=scale_cert(given_scale,shape)),ref['scale'])
        print('Verified held-out reviewer set sizes and decision ranges')
    if 'rivals' in ref:
        verify(rivals(given_scale,shape),ref['rivals'])
        print('Verified pairwise challengers at every retention level on all 18816 masked sets.')
    if 'transferfit' in ref:
        verify(transferfit(d,given_scale),ref['transferfit'])
        print('Verified transfer of frozen inverse temperatures to ARC-Easy triples.')
    if 'fine' in ref:
        human_data=fine_verify(path/'corpus_inputs' if path and (path/'corpus_inputs'/'go_test.parquet').is_file() else None)
        verify(fine_value(human_data),ref['fine'])
        print('Verified complete and masked attribution among comments with the same sentiment.')
    if 'onepass' in ref:
        human_scores={t:em.scores(human_data['binary'+t]).mean(-1) for t in ('25','3')}
        verify(onepass(d,given_scale,human_scores),ref['onepass'])
        print('Verified the elimination test across team sizes and within each sentiment.')
    if 'onepass_open' in ref:
        verify(onepass(d),ref['onepass_open'])
        print('Verified the one-row test for agreement on the complete assignment.')
    if 'clarify' in ref:
        verify(clarify(d),ref['clarify'])
        print('Verified paired heading recovery, the competing priority rules and their budgets.')
    if 'realprob' in ref:
        verify(real_prob(d),ref['realprob'])
        print('Verified held-out temperature fitting, per-panel score guarantees and value comparisons.')
    if 'earlystop_open' in ref:
        verify(early_stop(d),ref['earlystop_open'])
        print('Verified label-free author and retention certificates at four checkpoints.')
    if 'earlystop' in ref:
        verify(early_stop(d,given_scale),ref['earlystop'])
        print('Verified early stopping tests across all team sizes.')
    if 'eligibility' in ref:
        elicited=eligibility_verify(cqfile if have_cq else None)
        verify(elig_stats(elicited),ref['eligibility'])
        print('Verified the third report and changing the available reviewers on all 407 groups.')
    if 'threshold' in ref:
        verify(threshold(d),ref['threshold'])
        print('Verified critical retention for all 1992 masked source columns and the blank controls.')
    if 'renderbit' in ref:
        verify(renderbit(d),ref['renderbit'])
        print('Verified all 16 pairs of reported signals and signed wordings per reader.')
    if 'signform' in ref:
        forms=signform_verify(path if full else None)
        verify(sfstats(forms,d),ref['signform'])
        print('Verified two matched headers, polarity mappings and all 135456 signed-form outputs.')
        if 'odds' in ref:
            verify(context_odds(forms,d),ref['odds'])
            print('Verified within-rotation exchange log odds and the additive projection on the full cube.')
    for role in ['25','3','ll']:
        if 'transport'+role in ref:
            xf=transfer_forecast(d,role)
            verify(xf,ref['transport'+role])
            if role=='ll':
                journal=json.loads((ROOT/'protocols.json').read_text())
                note,=[n for n in journal['notes'] if n['study']=='transport' and n['entry']=='forecast']
                assert note['local_event']<journal['completed']['outsidell']['ingest_event']
                assert note['saved']<journal['completed']['outsidell']['ingested']
                for name in ['free','given']:
                    for key in ['forecast','net']:
                        assert_close(xf[name][key]['point'],ref['transport25'][name][key]['point'])
                        assert_close(xf[name][key]['point'],note['rule'][name][key])
            print('Checked relabelings, validation forecasts and prediction errors',role)
    if 'firstgroup' in ref:
        verify(first_example(d,meta),ref['firstgroup'])
        print('Verified the complete example from the first test triple.')
    for t in ['25','3']:
        exact=run(d,t)
        verify(exact,ref['book'+t])
        verify(study(d,t),ref['reactionfit'+t])
        verify(baseline_test(d,t),ref['swapfit'+t])
        verify(relay_compare(d,t),ref['relay'+t])
        pred=forecast_scores(d,t)
        verify(pred,ref['predicted'+t])
        assert_close(pred['alpha'],fit(read(d['choice'+t])[:166,0]).mean(0).clip(0,1.-1.e-6))
        print('Verified response forecasts, including every held-out mask and name permutation for',t)
        g=given_outcomes(d,t)
        verify(g,ref['anchorvalue'+t])
        assert_close(g['reference']['point'],exact['anchor']['value']['point'])
        assert_close(g['net']['known'],exact['anchor']['actual'])
        assert_close(g['net']['omitted'],exact['anchor']['none'])
        assert_close(g['alone'],exact['channels']['feeling']['aggregate']['omit']['free']['all']['point'])
        verify(extra_signal(d,t),ref['residual'+t])
        print('Recomputed the held-out diagnostic with public reports and private logits for solver',t)
        if 'publiccases'+t in ref:
            details=case_report(d,t)
            verify(details,ref['publiccases'+t])
            assert_close(details['all'],g['gain']['point'])
            print('Verified the correction decomposition and examples under signed judgments',t)
        for design in ('masked','complete','near'):
            if 'center'+design+t in ref:
                verify(priority_gain(d,t,design),ref['center'+design+t])
                print('Verified centered swap effects on outcomes',t,design)
        if 'headings'+t in ref:
            details=heading_test(d,t)
            verify(details,ref['headings'+t])
            assert_close(details['free']['full']['over']['all']['point'],exact['channels']['feeling']['aggregate']['omit']['free']['all']['point'])
            print('Verified the coverage partition and the fallback rule',t)
        if 'near'+t in ref:
            verify(near_stats(d,t),ref['near'+t])
            print('Reproduced matched-topic panels, joint and independent decisions',t)
        if 'fair'+t in ref:
            z=budget_test(d,t)
            verify(z,ref['fair'+t])
            for k,r in exact['channels']['feeling']['rules']['omit'].items():
                assert_close(z['policies'][k]['net'],r['free']['net'])
                assert_close(z['policies'][k]['author'],r['author'])
            print('Reproduced the two 15-call controls and input token counts',t)
        if 'addressed'+t in ref:
            verify(addressed(d,t),ref['addressed'+t])
            print('Verified all contrasts between the sender, recipient and object of the reaction for reader',t)
        if 'precision'+t in ref:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                def bykey(k):return {n.split('__',1)[1]:archive[n] for n in archive if n.startswith(k+'__')}
                high=bykey('precision'+t)
                mem=bykey(t+'memorygo')
                trace=bykey('trace'+t)
                i,j=units(list(range(561)))
                assert_close(i,high['read_units'])
                assert_close(j,high['act_units'])
                verify(precision_effects(high,mem,trace),ref['precision'+t])
                print('Verified higher precision subset and full prefix checks for',t)
        if 'late'+t in ref:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                probes={n.split('__',1)[1]:archive[n] for n in archive if n.startswith('late'+t+'__')}
            assert_close(probes['keys'],[(g,i,j,1) for g,i,j,k in random_pairs()[166:]])
            assert_close(probes['orders'],np.array([orders(row) for row in probes['keys']]))
            verify(late_effect(probes),ref['late'+t])
            print('Verified both goals on the same prefix, reader',t)
            if 'goalexact'+t in ref:
                with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                    hi={n.split('__',1)[1]:archive[n] for n in archive if n.startswith('goalfp'+t+'__')}
                verify(high_effect(hi,probes),ref['goalexact'+t])
                print('Verified precision and simplification checks, reader',t)
        if 'common'+t in ref:
            with np.load(ROOT/'scores.npz',allow_pickle=False) as archive:
                u={n.split('__',1)[1]:archive[n] for n in archive if n.startswith('common'+t+'__')}
            assert_close(u['keys'],[(g,i,j,1) for g,i,j,k in random_pairs()[166:]])
            assert_close(u['orders'],np.array([orders(row) for row in u['keys']]))
            verify(shared_contrasts(u),ref['common'+t])
            print('Checked every combination of query, syntax, answer format and answer order',t)
        c=term_effect(d,t)
        verify(c,ref["terms"+t])
        for cond in c:
            assert_close(c[cond]['net']['joint'],exact['channels']['feeling']['rules'][cond]['full']['free']['net'])
        s=check_from_rows(d,t,read,fit,exact)
        print('Reader',t,'fixed multiset effect, pp',float(100*s.mean()),'verified every swap and projected response.')
        print('Reader',t,'paired attribution across',exact['n'],'triples.',exact['drafts'],'correct drafts and',exact['solved'],'successful independent solutions.')
    if 'external' in d:
        verify(outside_test(read(d['external']),d),ref['outside'])
        if 'centerexternalll' in ref:
            verify(priority_gain(d,'ll','external'),ref['centerexternalll'])
            print('Verified centered swap effects for Llama')
        print('Verified the two cross-family test contrasts for all 166 test groups and three rotations.')
    print('Verified the complete external test, all assignments, corrected and spoiled answers, source votes, and simultaneous intervals.')
if __name__=='__main__':main()
