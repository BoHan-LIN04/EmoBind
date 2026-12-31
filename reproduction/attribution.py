"""Post hoc contrasts using frozen inference logs only. Run next to replay.py."""
import json
import numpy as np
from scipy.special import softmax
import replay as base

def priority_and_value():
    # Sample families, then reports within family. Never break the triplet
    # of fault locations or pair a condition with a different resample.
    rng=np.random.default_rng(20261227)
    idx=16*rng.integers(8,size=(10000,8,1),dtype=np.int32)+rng.integers(16,size=(10000,8,16),dtype=np.int32)
    weights=np.zeros((10000,128))
    np.add.at(weights,(np.arange(len(idx))[:,None],idx.reshape(10000,128)),1/128)
    def summary(x):
        assert x.shape==(384,)
        samples=weights @ (100*x.reshape(128,3).mean(-1))
        def ci(tests):
            a=.025/tests
            return np.quantile(samples,(a,1-a)).round(6).tolist()
        return dict(mean=round(100*float(x.mean()),6), paired95=ci(1), paired9875=ci(4),
                    paired6=ci(6), paired9=ci(9), paired12=ci(12), families=(100*x.reshape(8,48).mean(-1)).round(5).tolist())
    comparisons={}
    for t in ('25','3','ll'):
        d=base.data(t+'reports')
        L,J,K=base.assign(d)
        v=comparisons[t]={}
        y=d['strict'].astype(float)
        true=np.eye(3)[d['source']]
        p=base.indicator(base.prob(d['emotion']))
        assert np.array_equal(true,K['vote'])
        assert all(np.isin(b['vote'],(0,1)).all() for b in (J,L))
        # A tied choice is split once, then the same message is followed
        # under each alternative author rule.
        def changes(A,B,priority):
            return (A['vote']-B['vote'])*priority[:,None,:]
        def final(A,B,priority):
            return (changes(A,B,priority)*y[:,:,None]).sum((1,2))
        def target(A,B,priority):
            return (changes(A,B,priority)*true).sum((1,2))
        for name,A,B in [('joint',J,L),('given',K,L),('given_vs_joint',K,J)]:
            u=target(A,B,p);w=final(A,B,p)
            np.testing.assert_allclose(u,A['selected']-B['selected'],atol=1.e-12)
            np.testing.assert_allclose(w,A['final']-B['final'],atol=1.e-12)
            v[name]=dict(target=summary(u),final=summary(w),check=summary(A['check']-B['check']))
        np.testing.assert_allclose(v['joint']['final']['paired9875'],base.report_se(J['final']-L['final'],.9875),atol=1e-6)
        # Attribute each changed request to a corrected link, newly
        # incorrect link, or redirection between two incorrect names.
        before=(true*L['vote']).sum(1)
        after=(true*J['vote']).sum(1)
        switched=(J['vote']!=L['vote']).any(1)
        delta=((J['vote']-L['vote'])*y[:,:,None]).sum(1)
        group=(after-before)
        parts={}
        for label,key in [('corrected',1),('introduced',-1),('different_wrong',0)]:
            mass=p*(group==key)*switched
            parts[label]=dict(weight=round(float(mass.sum()),6),effect=summary((mass*delta).sum(1)))
        v['partition']=parts
        np.testing.assert_allclose((delta*p).sum(1),J['final']-L['final'],atol=1.e-12)
        assert abs(sum(i['effect']['mean'] for i in parts.values())-v['joint']['final']['mean'])<.000003
        # The given-name manipulation can only correct wrong links.
        fix=((true-L['vote'])*y[:,:,None]).sum(1)
        assert np.all(fix[before==1]==0)
        v['given']['fixes']=round(float((p*(1-before)).sum()),5)
        v['given']['wins']=round(float((p*(fix>0)).sum()),5)
        v['given']['losses']=round(float((p*(fix<0)).sum()),5)
        v['ties']=int((p.max(1)<1).sum())
        direct=(base.indicator(d['direct'])*y).sum(1)
        v['direct']=summary(direct-L['final'])
        assert abs(100*direct.mean()-base.ref['primary'][t]['metrics']['direct']['final'])<1.e-7
        # Robustness to numerical saturation in the priority comparison.
        z=d['emotion']
        stable=np.logaddexp.reduce(-np.logaddexp(0.,-z),axis=2)-np.logaddexp.reduce(-np.logaddexp(0.,z),axis=2)
        for name,prio in [('logspace',base.indicator(stable)),('uniform',np.full_like(p,1/3))]:
            v[name]=dict(joint=summary(final(J,L,prio)),given=summary(final(K,L,prio)),
                         target=summary(target(J,L,prio)),ties=int((prio.max(1)<1).sum()))
        if t!='ll':
            known=base.ref['priority'][t]['exact_probability']['effects']
            np.testing.assert_allclose(v['logspace']['joint']['mean'],known['final']['point'],atol=1.e-6)
        # Separate keyed-record experiment with unchanged requests.
        z=base.data(t+'registry')
        for case in ('number','period'):
            v[case]=summary(((J['route']-L['route'])*z[case]).sum(1))
        v['shift']=summary(((J['route']-L['route'])*(z['period']-z['number'])).sum(1))
    return comparisons

def balanced_rivals():
    # Give the unused author s a common row offset u and normalize each
    # column of L. The sum of log gains of this forecast is identical on
    # every permutation. It lower bounds n*C, also when challengers are
    # restricted to the doubly stochastic set, since A* belongs to it.
    out={}
    for t in ('25','3'):
        logits=base.a['scale__link'+t].astype(float)
        scores=(logits[...,0,0]-logits[...,0,1]+logits[...,1,1]-logits[...,1,0])/2
        assert scores.shape==(98,24,24)
        sizes=out[t]={}
        for n in (3,4,6,8):
            ii=np.arange(24).reshape(-1,n)
            x=np.repeat(scores[:,ii[:,:,None],ii[:,None,:]].reshape(-1,n,n),n,axis=0)
            row=np.arange(len(x))
            x[row,:,row%n]=0.
            prob=softmax(x,axis=1)
            b=(np.arange(1,n)+row[:,None])%n
            maxprob=np.take_along_axis(prob.max(1),b,axis=1)
            winners=np.take_along_axis(prob.argmax(1),b,axis=1)
            distinct=(np.diff(np.sort(winners,axis=1),axis=1)>0).all(1)
            sharp=distinct&(maxprob.min(1)>=.99)
            s=(n*(n-1)//2-winners[sharp].sum(1))
            p=prob[sharp,s,:]
            # One fixed witness, no fitting or answer labels.
            u=np.log(20.)
            c=u-np.log1p(p*np.expm1(u)).sum(1)
            U=np.log(n)-np.log(maxprob[sharp]).sum(1)
            assert np.all(c<=U+1e-10)
            gap=.6*c-(U-np.log(4))
            sizes[n]=dict(sharp=int(sharp.sum()),certified=int((gap>n*1e-7).sum()),min_margin=round(float(gap.min()),6),
                          median_margin=round(float(np.median(gap)),6))
    return out

def paired_appraisals():
    """Retrospective alignment of the two-question judgments with saved solutions."""
    import openbook as book
    a=base.data('appraisal')
    d=base.data('openbook')
    assert a['questions'].tobytes().hex()=='17660c13c5177ab61b9431b2a01177152c970b46201a182b7e523371c784d475'
    expected='145f8f6cfa83823d938baf8888f143c191ff3e1120ff35ed66e0ebea6f288fdc'
    assert json.loads((base.ROOT/'protocols.json').read_text())['completed']['bookdraft25']['rules']['questions']==expected
    import sys
    if len(sys.argv)==2:
        import contextlib,io
        with contextlib.redirect_stdout(io.StringIO()):
            items,gold=book.build(sys.argv[1])
        assert book.uid(items)==expected
        assert book.uid([i['question'] for i in items])==a['questions'].tobytes().hex()
        np.testing.assert_array_equal(gold,d['gold'])
    def right(x):
        return (x.argmax(1)==d['gold']).astype(int).reshape(498,2)
    draft=right(d['draft'])
    sign=draft[:,1]-draft[:,0] # +1 if only A is wrong, -1 if only B is wrong
    one=(sign!=0)
    def summarize(z,special=False):
        z=np.asarray(z)*100
        assert z.shape==(498,)
        z=z[one] if special else z
        g=np.random.default_rng(27123114)
        means=z[g.integers(len(z),size=(10000,len(z)),dtype=np.int32)].mean(1)
        ci=lambda k:np.quantile(means,(.025/k,1-.025/k)).round(6).tolist()
        return dict(n=len(z),mean=round(float(z.mean()),6),ci=ci(1),family8=ci(8),family12=ci(12))
    result={}
    for t in ('25','3'):
        p=softmax(np.asarray(a['logits'+t],float),-1)
        assert p.shape==(498,2,2,7,2,2)
        q=(p[...,0,0]+p[...,1,1])/2
        delta=q[:,:,0]-q[:,:,1]
        y=right(d['expert'+t])-draft
        # net_follow_first assigns the first word to the author of the wrong draft.
        # The separate aligned_net diagnostic reverses that direction for positive words.
        # For a negative (positive) pair, link the first adjective to the
        # answers for the author of the wrong (right) draft. Then reverse.
        # The answer key sets the contrast only after all scores were obtained.
        value=sign*(y[:,0]-y[:,1])
        assert (value>=0).all()
        o=result[t]={}
        for mode,f in [('negative',delta[:,0]),('positive',delta[:,1]),('pooled',delta.mean(1))]:
            o[mode]=dict(responsibility=summarize(f[:,2]),check=summarize(f[:,0]),accept=summarize(f[:,1]),
                shift=summarize(f[:,0]-f[:,1]),net_follow_first=summarize(f[:,0]*value,True))
        o['interaction']=summarize((delta[:,0,0]-delta[:,0,1]-delta[:,1,0]+delta[:,1,1])/4)
        o['aligned_net']=summarize((delta[:,0,0]-delta[:,1,0])*value/2,True)
        o['mean_abs_net']=summarize((abs(delta[:,0,0])+abs(delta[:,1,0]))*value/2,True)
        o['net_check_any']=summarize((delta[:,0,0]+delta[:,1,0])*value/2,True)
        # Confirm the request change by computing both decisions separately.
        u=np.stack((q[:,:,:,0],1-q[:,:,:,0]),axis=-1)
        direct=(u*y[:,None,None,:]).sum(-1)
        np.testing.assert_allclose((direct[:,:,0]-direct[:,:,1])*sign[:,None],delta[:,:,0]*value[:,None],atol=1.e-12)
    return result

def attribution_disagreements():
    """Compare possible credited authors, not merely equality of rounded scores."""
    import openbook as ob
    d=base.data('openbook')
    info={}
    for t,peer in [('25','3'),('3','25')]:
        out=info[t]={}
        word=(ob.aligned(d['opinion'+peer]).mean(-1)[:,0]>0).astype(int)
        utility=(d['expert'+t].argmax(1)==d['gold']).astype(int)-(d['draft'].argmax(1)==d['gold']).astype(int)
        for kind in ('masked','visible','related'):
            if kind=='related':
                idx=d['near_group'+t]
                choices=ob.st.read(d['near_choice'+t])
                score=ob.aligned(d['near_link'+t]).mean(-1)
            else:
                idx=np.arange(996).reshape(332,3)
                choices=ob.st.read(d['choice'+t][:,0])
                score=ob.aligned(d['link'+t]).mean(-1)
            j,mixed,r=ob.st.decision(word[idx],choices,None)
            n=len(j)
            sel=slice(3) if kind=='masked' else slice(3,4)
            rules={k:p[:,sel].copy() for k,p in ob.st.source(score)[0].items()}
            local=rules['local']
            fill=local.copy()
            if kind=='masked':
                for b in range(3):
                    i,l=sorted(set(range(3))-{b})
                    y=np.zeros((n,3))
                    for g in range(3):
                        for h in range(3):
                            free=(np.arange(3)!=g)&(np.arange(3)!=h)
                            y+=(local[:,b,g,i]*local[:,b,h,l])[:,None]*free[None,:]/free.sum()
                    fill[:,b,:,b]=y
            rules['fill']=fill
            names={k:u[np.arange(n),:,:,j] for k,u in rules.items()}
            def values(m):
                return ((m@r['free'])*utility[idx][:,None,:]).sum(-1)
            now=names['full']; y=values(now)
            section=out[kind]=dict(triples=int(mixed.sum()),masks=int(mixed.sum()*now.shape[1]),net=round(float(100*y.mean()),6))
            for k in ('fill','hard','local','known'):
                other=names[k]
                apart=(abs(now-other).max(-1)>1.e-9)&mixed[:,None]
                delta=y-values(other)
                np.testing.assert_allclose(delta[~apart],0.,atol=1.e-9)
                def pair(mask):
                    cnt=mask.sum(1)
                    add=(mask*delta).sum(1)
                    w=ob.weights(332,27122903,False)
                    den=w@cnt
                    if cnt.sum()==0:return None
                    return [round(100*float(add.sum()/cnt.sum()),5),
                           *np.quantile(100*(w@add)[den>0]/den[den>0],(.025,.975)).round(5).tolist()]
                a=section[k]=dict(count=int(apart.sum()),independent_groups=int(apart.any(1).sum()),
                    changed=pair(apart),all=pair(np.ones_like(apart)),
                    disagreements_all=int((abs(rules['full']-rules[k]).max((-1,-2))>1.e-9).sum()))
                if not apart.any():assert abs(a['all'][0])<1.e-8
                else:assert abs(a['changed'][0]*apart.mean()-a['all'][0])<1.e-4
            if kind=='masked':
                for k,r0 in [('fill','fallback'),('hard','hard'),('local','local')]:
                    gold=base.ref['headings'+t]['free'][r0]
                    np.testing.assert_allclose(section[k]['all'][0],section['net']-gold['net'],atol=1e-5)
    return info


def decoding_audit():
    """Ordinary and equal-priority field shares in the report task."""
    import itertools
    perms=np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    expected=json.loads((base.ROOT/'routing_soft.log').read_text().splitlines()[0])
    out={}
    for t in ('25','3','ll'):
        v=base.data(t+'reports')
        a=base.data(t+'registry')
        L,J,K=base.assign(v)
        S=v['yes'].mean(-1)
        A=base.balanced(S)
        m=base.indicator(np.einsum('bij,kij->bk',S,perms))
        hard=np.einsum('bk,kij->bij',m,perms)
        priority=base.indicator(base.prob(v['emotion']))
        def fields(p):
            total=np.einsum('ni,nij->nj',p,v['fields']).mean(0)
            np.testing.assert_allclose(total.sum(),1.,atol=1.e-10)
            return (100*total).round(6).tolist()
        res=out[t]={}
        for key,P in [('local_top',L['vote']),('balanced_top',J['vote']),('balanced',A),('permutation',hard)]:
            ref=expected[t][key]
            p=np.einsum('bij,bj->bi',P,priority)
            u=P.mean(-1)
            count=int((P.sum(2).max(1)>1+1e-6).sum())
            assert ref['repeat']==count
            if key in ('balanced','permutation'):
                np.testing.assert_allclose(u,1/3,atol=1e-9)
            z=res[key]=dict(overfull_rows=count,priority=fields(p),equal=fields(u))
            for name,D in [('priority',p-L['route']),('equal',u-L['vote'].mean(-1))]:
                number=100*np.mean(np.sum(D*a['number'],axis=1))
                period=100*np.mean(np.sum(D*a['period'],axis=1))
                check=ref['shift' if name=='priority' else 'uniform']['point']
                np.testing.assert_allclose(period-number,check,atol=1e-7)
                z[name+'_net']=[round(float(s),5) for s in (number,period,period-number)]
    return out

def heldout_roles():
    """Pair orientation across templates, wordings, orders and code mappings."""
    import gzip
    items=json.loads(gzip.decompress((base.ROOT/'findings.json.gz').read_bytes()))['verification']
    sort=lambda r:(r['item'],-r['r'],r['wording'],r['message_order'],r['x'])
    rows=sorted(items,key=sort)
    row=np.array([r['hidden_row'] for r in rows]).reshape(-1,2)
    assert np.array_equal(row,base.a['code__rows'])
    assert all(x['x']=='confusion' and y['x']=='relief' and x['r']==y['r'] for x,y in zip(rows[::2],rows[1::2]))
    groups=np.array([r['item'].split(':')[0] for r in rows[::16]])
    assert np.array_equal(np.unique(groups,return_inverse=True)[1],np.repeat(np.arange(32),4))
    rng=np.random.default_rng(27122806)
    draws=4*rng.integers(32,size=(10000,32,1))+rng.integers(4,size=(10000,32,4))
    def contrast(name):
        x=(base.a['code__'+name].astype('<u4')<<16).view('<f4').astype(float)
        return (x[:,0]-x[:,1]).reshape(128,2,2,2,-1,3584)
    pre=contrast('pre')
    post=contrast('post')
    r=np.array([1.,-1.])[None,:,None,None,None,None]
    # For every target, the training set excludes its template and
    # uses the other wording and the other message order, never their average.
    def evaluate(H,flip):
        x=(H*r).mean(1)
        donor=x.reshape(32,4,*x.shape[1:]).sum(1)
        leave=(donor.sum(0)-donor)/124
        weight=leave[np.repeat(np.arange(32),4),::-1,::-1]
        if flip:weight=weight[:,:,:,::-1]
        v=np.einsum('iwokd,irwokd->irwok',weight,H*r)
        def summarize(z):
            zz=z.reshape(128,-1).mean(1)*100
            means=zz[draws].mean((1,2))
            return [round(float(zz.mean()),5),*np.quantile(means,(.025/3,1-.025/3)).round(5).tolist()]
        return dict(individual=summarize((v>0)+.5*(v==0)),by_duty=[summarize(v[:,i]>0) for i in (0,1)],
                    both=summarize((v>0).all(3)),both_duties=summarize((v>0).all(1)))
    obj=dict(prefix=evaluate(pre,False),same=evaluate(post,False),opposite=evaluate(post,True))
    for key,n in zip(('prefix','same','opposite'),(675,1774,439)):
        scale=1024 if key=='prefix' else 2048
        np.testing.assert_allclose(obj[key]['individual'][0],100*n/scale,atol=.00001)
    return obj

if __name__=='__main__':
    for name,fn in [('reports',priority_and_value),('forecast_class',balanced_rivals),('appraisals',paired_appraisals),('disagreements',attribution_disagreements),('routing',decoding_audit),('heldout',heldout_roles)]:
        print(json.dumps({name:fn()},sort_keys=True,allow_nan=False))
    print('Checked 384 report cases per reader, paired resampling, true names, and 18,816 masked panels, 498 appraisal pairs, 332 question triples, four routing rules and held-out role contrasts.')
