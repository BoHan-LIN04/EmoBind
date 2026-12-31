"""Anonymous post hoc routing diagnostic on all 384 report worlds. Run next to replay.py."""
import itertools,json
import numpy as np
from scipy.special import softmax
import replay as core

def run():
    mats=np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    out={}
    rng=np.random.default_rng(20261227)
    indices=16*rng.integers(8,size=(10000,8,1),dtype=np.int32)+rng.integers(16,size=(10000,8,16),dtype=np.int32)
    w=np.zeros((10000,128))
    np.add.at(w,(np.arange(10000)[:,None],indices.reshape(10000,128)),1/128)
    def estimate(x):
        assert x.shape==(384,) and np.isfinite(x).all()
        boot=w@(100*x.reshape(128,3).mean(1))
        return dict(point=float(x.mean()*100),ci=np.quantile(boot,[.025,.975]).tolist())
    def top(x):
        return core.indicator(x.transpose(0,2,1)).transpose(0,2,1)
    for t in ['25','3','ll']:
        v=core.data(t+'reports')
        z=core.data(t+'registry')
        S=v['yes'].mean(-1)
        assert S.shape==(384,3,3)
        A=core.balanced(S)
        L=softmax(S,axis=1)
        logits=np.einsum('bij,kij->bk',S,mats)
        E=np.einsum('bk,kij->bij',softmax(logits,axis=1),mats)
        H=np.einsum('bk,kij->bij',core.indicator(logits),mats)
        prior=core.indicator(core.prob(v['emotion']))
        u=np.ones_like(prior)/3
        g=z['period']-z['number']
        def value(B,p,y):return np.einsum('bij,bj,bi->b',B,p,y)
        ref=top(S)
        out[t]={}
        for name,B in [('local_top',ref),('local',L),('balanced_top',top(A)),('balanced',A),('exact_top',top(E)),('exact',E),('permutation',H)]:
            assert np.all(B>=0)
            np.testing.assert_allclose(B.sum(1),1.,atol=1e-9,rtol=0)
            if name in {'balanced','exact','permutation'}:
                np.testing.assert_allclose(B.sum(2),1.,atol=1e-9,rtol=0)
                np.testing.assert_allclose(value(B,u,g),g.mean(1),atol=1e-9,rtol=0)
            change=B-ref
            chosen=value(change,prior,g)
            uniform=value(change,u,g)
            absolute=value(B,u,g)
            result=dict(accuracy=estimate(value(B,prior,v['strict'])),
                number=estimate(value(change,prior,z['number'])),period=estimate(value(change,prior,z['period'])),
                shift=estimate(chosen),uniform=estimate(uniform),raw_uniform=estimate(absolute),
                residual=estimate(chosen-uniform),top_gap=estimate(value(B-top(A),prior,g)),
                priority=estimate(value(B,prior,g)-absolute),
                repeat=int((B.sum(-1).max(-1)>1.000001).sum()))
            np.testing.assert_allclose(result['period']['point']-result['number']['point'],result['shift']['point'],atol=1e-9)
            if name in ('local_top','balanced_top','exact_top','permutation'):
                k={'local_top':'raw','balanced_top':'soft','exact_top':'exact','permutation':'hard'}[name]
                np.testing.assert_allclose(result['accuracy']['point'],core.ref['primary'][t]['metrics'][k]['final'],atol=1e-7,rtol=0)
            out[t][name]=result
        q=out[t]
        for k in ('balanced','exact','permutation'):
            np.testing.assert_allclose(q[k]['uniform']['point'],q['balanced']['uniform']['point'],atol=1e-7,rtol=0)
        if t=='3':
            assert round(q['balanced_top']['uniform']['point'],2)==20.57
            assert round(q['balanced_top']['shift']['point'],2)==20.96
    return out
def rows(result):
    rules=[('local_top','Local, top'),('local','Local, proportional'),('balanced_top','EmoBind, top'),('balanced','EmoBind, proportional'),('exact_top','Posterior, top'),('exact','Posterior, proportional'),('permutation','Max. weight')]
    out=[]
    def fmt(z):return ('%+.2f'%z if abs(z)>=.005 else '0.00')
    for t,title in [('25','Qwen2.5'),('3','Qwen3'),('ll','Llama')]:
        if out:out.append(r'\addlinespace')
        for ix,(k,label) in enumerate(rules):
            v=result[t][k]
            delta=v['top_gap']
            cells=[title if not ix else '',label,'%.2f'%v['accuracy']['point']]
            cells+=['$'+fmt(v[q]['point'])+'$' for q in ('shift','uniform','residual','raw_uniform')]
            cells+=['$'+fmt(delta['point'])+r'\, ['+','.join('%.2f'%z for z in delta['ci'])+']$']
            out.append(' & '.join(cells)+r'\\')
    return '\n'.join(out)
if __name__=='__main__':
    result=run()
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    print(rows(result))
    print('Verified all 384 cases for three readers, seven rules and two priorities.')
