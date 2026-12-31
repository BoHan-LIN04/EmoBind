"""Standalone replay of the primary decision, transfer and robustness calculations.
Run with Python 3.9+, NumPy, SciPy and scikit-learn, alongside scores.npz and results.json.
No access to any checkpoint, remote system or question text is necessary.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import softmax, expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
a=np.load(ROOT/'scores.npz',allow_pickle=False)
ref=json.loads((ROOT/'results.json').read_text())
seen=0
def data(kind):return {k.split('__',1)[1]:a[k] for k in a if k.startswith(kind+'__')}
def check(x,y,atol=1e-7):
    global seen
    np.testing.assert_allclose(x,y,rtol=0.,atol=atol)
    seen+=1
def indicator(x):
    m=(x>x.max(-1,keepdims=True)-1.e-10).astype(float)
    return m/m.sum(-1,keepdims=True)
def prob(x):return np.exp(-np.logaddexp(0.,-x)).mean(-1)
def pct(x):return 100*np.mean(x)
def balanced(z):
    # Solve for column offsets after row normalization. Damped column steps
    # followed by Newton updates, independently of the prediction targets.
    res=[]
    for mat in z:
        b=np.zeros(3)
        for j in range(400):
            u=softmax(mat+b,axis=1)
            col=u.sum(0)
            if np.max(abs(col-1))<1.e-10:break
            if j<20:b-=np.log(col)
            else:
                step=np.linalg.solve(np.diag(col)-u.T@u+1e-12*np.eye(3),1-col)
                b+=step/max(1.,abs(step).max()/1.5)
        check(u.sum(0),np.ones(3))
        res.append(u)
    return np.stack(res)
def source_rule(v,S,priority):
    choice=indicator(S.transpose(0,2,1)).transpose(0,2,1)
    score=(choice*np.eye(3)[v['source']]).sum(1)
    route=(choice*priority[:,None,:]).sum(2)
    check(route.sum(1),1.)
    return dict(vote=choice,all=score.mean(1),selected=(score*priority).sum(1),route=route,
            check=(route*v['error']).sum(1),final=(route*v['strict']).sum(1))
def assign(v,priority=None):
    s=v['yes'].mean(-1)
    if priority is None:priority=indicator(prob(v['emotion']))
    return [source_rule(v,x,priority) for x in [s,balanced(s),np.eye(3)[v['source']]]]
def report_se(x,level=.95,mask=None):
    # Draw eight families, then 16 reports per sampled family. Keep all three worlds.
    if mask is None:mask=np.ones(384)
    rng=np.random.default_rng(20261227)
    ii=16*rng.integers(8,size=(10000,8,1),dtype=np.int32)+rng.integers(16,size=(10000,8,16),dtype=np.int32)
    num=(x*mask).reshape(128,3).sum(1)[ii].sum((1,2))
    den=mask.reshape(128,3).sum(1)[ii].sum((1,2))
    return 100*np.quantile(num[den>0]/den[den>0],[(1.-level)/2.,(1.+level)/2.])
def reports(t):
    v=data(t+'reports')
    if not v:return
    L,J,K=assign(v)
    if t=='3':
        errors=np.einsum('ijk,ij->k',v['fields'],v['error'])
        right=np.einsum('ijk,ij->k',v['fields'],v['error']*v['strict'])
        check(errors,[128,128,128]);check(right,[11,107,118])
        print('    after opening the faulty field: number, unit, period',right.astype(int),'out of',errors.astype(int))
    selected=J['selected']-L['selected'];final=J['final']-L['final']
    print(t,'    target    final   95% interval on final')
    print('   change %+.2f     %+.2f'%(pct(selected),pct(final)),report_se(final).round(2))
    if t=='ll':
        x=ref['third']
        check(pct(final),x['gaps']['raw']['final']['point'])
        check(pct(selected),x['gaps']['raw']['selected']['point'])
    else:
        x=ref['bounds'][t]
        check(pct(selected),x['target']['point']);check(pct(final),x['contrast']['point'])
        check(report_se(final,.9875),x['contrast']['adjusted'])
        check(pct(J['all']-L['all']),x['all_author']['point'])
    if t in ref.get('primary',{}):
        # Reconstruct the main table, including alternative normalizations,
        # using enumeration rather than the analysis code.
        import itertools
        table=ref['primary'][t]
        score=v['yes'].mean(-1);n=len(v['yes'])
        mat=np.eye(3)[np.array(list(itertools.permutations(range(3))))]
        z=np.einsum('bij,kij->bk',score,mat)
        h=np.einsum('bk,kij->bij',indicator(z),mat)
        e=np.einsum('bk,kij->bij',softmax(z,axis=1),mat)
        prior=indicator(prob(v['emotion']))
        allrules=dict(raw=L,soft=J,known=K)
        for name,source in [('center',score-score.mean(-1,keepdims=True)),('norm',logrows(score)),
                   ('hard',h),('exact',e),('pr_soft',balanced(np.log(prob(v['yes']))))]:
            allrules[name]=source_rule(v,source,prior)
        for name in ('direct','update'):
            if name in v:
                r=indicator(v[name])
                allrules[name]=dict(check=(r*v['error']).sum(1),final=(r*v['strict']).sum(1))
        for name,observed in allrules.items():
            for k,a0 in table['metrics'][name].items():
                metric='all' if k=='author' else k
                val=observed[metric]
                check(pct(val),a0)
                if name in table['against']:
                    delta=J[metric]-val
                    pair=table['against'][name][k]
                    check(pct(delta),pair['point'])
                    if k in ['author','final']:check(report_se(delta),pair['ci'])
                if name=='raw':
                    values=100*delta.reshape(8,-1).mean(1)
                    check(values,table['family'][k]['effects'])
                    if k in ('author','final'):
                        check(report_se(delta,.975 if t=='ll' else .9875),table['contrasts'][k]['adjusted'])
        print('    checked primary table, paired controls and eight report families')
    # Decomposition with uniform mass on tied priorities
    hit=np.eye(3)[v['source']]
    u=v['strict'][:,:,None]
    other=(u*(1-hit)).sum(1)/2.
    h=(u*hit).sum(1)-other
    t0=indicator(prob(v['emotion']))
    shift=J['vote']-L['vote']
    aligned=(shift*hit).sum(1)
    rate=(t0*h).sum(1).mean()*selected.mean()
    cov=(t0*h*aligned).sum(1).mean()-rate
    wrong=((shift*(1-hit)*(u-other[:,None,:])).sum(1)*t0).sum(1).mean()
    pieces=100*np.array([rate,cov,wrong])
    check(pieces.sum(),pct(final))
    old=x['components' if t=='ll' else 'parts']
    check(pieces,[old[k][0] for k in ['rate','cov','redirected']])
    print('    rate, covariance, alternatives',pieces.round(2))
    if t!='ll':
        assert (v['strict'].sum(1)<=1).all()
        s=K['final'].mean();r=v['strict'].sum(1).mean()-s;q=J['selected'].mean()
        bound=[100*q,100*max(0.,q+s-1),pct(J['final']),100*(min(s,q)+min(r,1-q))]
        check(bound,x['methods']['soft'])
        check(pct((indicator(v['direct'])*v['strict']).sum(1)-K['final']),x['direct_minus_known']['point'])
        print('    q, min, observed, max',np.round(bound,2))
        z=v['emotion'];a1=np.logaddexp.reduce(-np.logaddexp(0.,-z),axis=2);a0=np.logaddexp.reduce(-np.logaddexp(0.,z),axis=2)
        L2,J2,_=assign(v,indicator(a1-a0))
        for key in ['check','selected','final']:
            check(pct(J2[key]-L2[key]),ref['priority'][t]['exact_probability']['effects'][key]['point'])
    for tag in ([t,'ll'] if t!='ll' else [t]):
        m=data(tag+'registry')
        if not m:continue
        shift=((J['route']-L['route'])*(m['period']-m['number'])).sum(1)
        print('    key relocation',tag,round(pct(shift),2),report_se(shift,.975).round(2))
        if tag=='ll':
            target=ref['transfer'][t] if t!='ll' else ref['third']['registry']
            check(pct(shift),target['relocation']['actual']['point'])
        else:
            check(round(pct(shift),2),{'3':20.96,'25':-4.51}[tag])
            check(report_se(shift,.975).round(2),{'3':[16.49,25.09],'25':[-10.68,2.08]}[tag])
def calibrate(x):
    J=balanced(x['matching']);raw=softmax(x['matching'],axis=2);c=x['emotion'].mean(-1)
    u=x['update']
    return dict(full=np.stack([u,(J*c[:,None,:]).sum(2)],2),
                row=np.stack([u,(raw*c[:,None,:]).sum(2)],2),
                direct=x['direct'][:,:,None],updates=u[:,:,None])
def risks(p,v):
    a=calibrate(p);b=calibrate(v)
    def fit(k):
        d=a[k].shape[-1]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=500))
        model.fit(a[k].reshape(-1,d),p['error'].ravel())
        return model.predict_proba(b[k].reshape(-1,d))[:,1].reshape(-1,3)
    return {k:fit(k) for k in a}
def rates():
    family=[]
    for t in ('25','3'):
        e=data(t+'reports')['error'];m=data(t+'registry')
        family.append(np.stack([(e*m[k]).sum(1).reshape(8,16,3).mean(1) for k in ['given','product']],2))
    x=np.mean(family,0)
    return (x.sum(0)-x)/7.
def linkage(p,v,y,c,name):
    import itertools
    if name not in ref:return
    a=calibrate(p)['full']
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=500))
    model.fit(a.reshape(-1,2),p['error'].ravel())
    z=v['emotion'].mean(-1)
    B=balanced(v['matching'])
    gains=[];loss=[]
    for order in itertools.permutations(range(3)):
        scores=np.einsum('nij,nj->ni',B,z[:,order])
        inp=np.column_stack([v['update'].ravel(),scores.ravel()])
        pred=model.predict_proba(inp)[:,1].reshape(-1,3)
        gains.append(np.mean([(indicator(pred*c[k])*item).sum(1) for k,item in y.items()],axis=0))
        loss.append(((pred-v['error'])**2).mean(1))
    h=ref[name]['full']
    contrast=gains[0]-np.mean(gains,axis=0)
    check(pct(contrast),h['decisions']['net']['benefit']['point'])
    check(pct(np.mean(loss,0)-loss[0]),h['prediction']['benefit100']['point'])
    if 'science' in name:
        iid=np.random.default_rng(27122716).integers(385,size=(10000,385),dtype=np.int32)
        check(100*np.quantile(contrast[iid].mean(1),[.00625,.99375]),h['decisions']['net']['benefit']['adjusted'])
    else:check(report_se(contrast),h['decisions']['net']['benefit']['ci'])
    print("    aligned minus permuted",name,round(pct(contrast),2))
def policy(t):
    p=data(t+'pilot');v=data(t+'reports')
    if 'matching' not in p:return
    pred=risks(p,v)
    for tag in ['original','ll']:
        key='risk_'+tag+t
        if key not in ref:continue
        if tag=='original':
            y={'ordinary':v['strict']}
            lookup=(p['error']*p['strict']).sum(1).reshape(64,3).mean(0)
            c={'ordinary':v['fields']@lookup}
        else:
            m=data('llregistry');fields=['number','unit','period']
            y={f:m[f] for f in fields}
            known=rates()
            check(known,ref['transfer']['spec']['estimates'])
            c={f:np.einsum('nij,nj->ni',v['fields'],np.repeat(known[:,np.arange(3),(np.arange(3)==j).astype(int)],48,axis=0)) for j,f in enumerate(fields)}
            L,J,K=assign(v)
            pred_change=((J['route']-L['route'])*v['error']*(c['period']-c['number'])).sum(1)
            check(pct(pred_change),ref['transfer'][t]['relocation']['prediction'])
        linkage(p,v,y,c,'link_'+tag+t)
        values={}
        for k,x in pred.items():
            values['weighted_'+k]=np.mean([(indicator(x*c[f])*y[f]).sum(1) for f in c],0)
            values['uncosted_'+k]=np.mean([(indicator(x)*y[f]).sum(1) for f in c],0)
        values['direct']=np.mean([(indicator(v['direct'])*z).sum(1) for z in y.values()],axis=0)
        target=ref[key]['results'][ref[key]['main']]
        for k,val in values.items():check(pct(val),target['metrics'][k][1])
        print('   ',tag,'value, risk, direct',np.round([pct(values[k]) for k in ['weighted_full','uncosted_full','direct']],2))
        for k in ['direct','uncosted_full']:
            diff=values['weighted_full']-values[k]
            check(report_se(diff),target['diff'][k]['ci'])
        if tag=='ll' and data('practice') and 'readpilot' in ref:
            z=data('practice')
            good=np.asarray(z['valid'],bool)
            check(z['y'].shape,[64,3,2]);check((~good).sum((0,1)),ref['readpilot']['invalid'])
            check(z['y'][~good],np.zeros_like(z['y'][~good]))
            r=z['y'].mean(0);check(r,ref['readpilot']['correction_rate'])
            new={f:v['fields']@r[np.arange(3),(np.arange(3)==i).astype(int)] for i,f in enumerate(fields)}
            observed=ref['readpilot'][t]
            loc=((J['route']-L['route'])*v['error']*(new['period']-new['number'])).sum(1)
            check(pct(loc),observed['forecast']['point'])
            residual=((J['route']-L['route'])*(y['period']-y['number'])).sum(1)-loc
            check(pct(residual),observed['residual']['point'])
            check(report_se(residual),observed['residual']['ci'])
            updated={k:np.mean([(indicator(x*new[f])*y[f]).sum(1) for f in fields],0) for k,x in pred.items()}
            for k,x in updated.items():
                check(pct(x),observed['new'][k])
                check(pct(x-values['weighted_'+k]),observed['vs_pooled'][k]['point'])
                check(report_se(x-values['weighted_'+k]),observed['vs_pooled'][k]['ci'])
                check(report_se(updated['full']-x),observed['difference'][k]['ci'])
            print('    Llama-specific pilot, value',round(pct(updated['full']),3))
def diagnose(t):
    """Independent calculation of both decompositions from raw aligned logit contrasts."""
    q=data(t+'reports')
    grids=ref.get('criteria_all',ref.get('criteria',{}))
    worlds=ref.get('worlds_all',ref.get('worlds',{}))
    if t not in worlds:return
    D=data(t+'more'); F=q['fields'];Z=q['emotion']
    C=indicator(prob(Z))
    delta=indicator(np.logaddexp.reduce(-np.logaddexp(0,-Z),axis=-1)-np.logaddexp.reduce(-np.logaddexp(0,Z),axis=-1))
    orders=dict(confusion=C,uniform=np.ones_like(C)/3.,margin=indicator(Z.mean(2)),precise=delta)
    if t!='ll':
        m=prob(D['cues'])
        s=sum(softmax(np.roll(D['stance'][:,:,i],i,axis=2),axis=2)/3 for i in range(3))
        orders.update(uncertainty=indicator(m[:,:,0]),mistake=indicator(m[:,:,1]),stance=indicator((s.argmax(2)==0).astype(float)))
    L,J,K=assign(q)
    auth=K['vote']
    def md(mat,x):return np.einsum('ijk,ik->ij',mat,x)
    def field(x):return np.einsum('ink,in->ik',F,x)
    def ip(x,y):return (x*y).sum(1)
    v=J['vote']-L['vote']
    unif=field(v.mean(-1))
    Y=data(t+'registry')
    # Explicitly carry each speaker's weights across the 3 fault cases of the same report.
    check(F.reshape(-1,3,3,3),np.repeat(F[::3,None],3,axis=1))
    for k,tr in orders.items():
        if k=='uniform':continue
        owner=md(auth,tr).reshape(-1,3,3)
        prior=owner.mean(1).repeat(3,axis=0)
        moved=np.einsum('ikj,ik->ij',auth,prior)
        for r,matrix in [('soft',J['vote']),('raw',L['vote']),('known',auth),('gap',v)]:
            x=md(matrix,tr-moved)
            for label,pay in [('final',q['strict']),('fault',q['error']),('relocation',Y['period']-Y['number'])]:
                z=worlds[t][label][k][r];gain=ip(x,pay)
                check(pct(gain),z['case']['point'])
                check(pct(ip(md(matrix,moved),pay)),z['scores']['same_report'])
                if r=='soft' and k=='confusion':check(report_se(gain,.9875),z['case']['adjusted'])
    old=None
    if t!='ll':
        p=data(t+'pilot');M,N,_=assign(p)
        old=(p['fields']*(N['vote']-M['vote']).mean(-1)[:,:,None]).sum(1).mean(0)
    for solver in ['25','3','ll']:
        grid=grids[t+'_'+solver]
        A=data(solver+'registry')
        values=dict(move=A['period']-A['number'],number=A['number'],period=A['period'])
        if 'standard' in grid:values['standard']=data(solver+'reports')['strict']
        if solver!='ll':values['imove']=data(solver+'more')['index']
        for mode,y in values.items():
            b=grid[mode]
            check(ip(unif,field(y)),ip(v.mean(-1),y))
            mix=100*unif.mean(0)@field(y).mean(0)
            cov=pct(ip(unif,field(y)))-mix
            check(mix,b['uniform']['constant']['point'])
            check(cov,b['uniform']['within']['point'])
            if old is not None:check(100*old@field(y).mean(0),b['uniform']['pilot']['point'])
            for priority,w in orders.items():
                check(pct(ip(md(v,w),y)),b['gap'][priority]['point'])
                dev=ip(md(v,C-w),y)
                check(pct(dev),b['difference'][priority]['point'])
                if priority in ('uniform','mistake') and mode=='move':
                    check(report_se(dev,.99375),b['difference'][priority]['adjusted'])
    print('    verified field mix, priorities, and all matched fault exchanges',t)
def semantic(t):
    v=data(t+'reports');s=data(t+'switch')
    if s:
        o=s['owner'];g=s['eligible'];m=s['choice']
        diff=((m[:,:,0]-m[:,:,1])*(o[:,0]-o[:,1])[:,None,:]).sum(2)/2.
        dst=ref['switch'+t]['all']
        for k,name in enumerate(['anonymous','travel','signed']):
            check(pct(diff[g,k]),dst[name]['half_change']['point'])
            isbad=(o*v['error'][:,None,:]).sum(-1)
            j=isbad.sum(1)>0
            ff=(((m[:,k,0]-m[:,k,1])*v['strict']).sum(1))*(isbad[:,0]-isbad[:,1])
            check(pct(ff[j]),dst[name]['final']['point'])
            check(report_se(ff,.95,j),dst[name]['final']['ci'])
        if 'matches' in s and 'accepted' in ref['switch'+t]:
            for mask,word in [('matches','accepted'),('strict','strict'),('recognize','manipulation')]:
                keep=s[mask]
                r=ref['switch'+t][word]
                check(keep.sum(),r['n'])
                if keep.any():check(pct((diff[:,2]-diff[:,0])[keep]),r['signed_minus_anonymous']['point'])
        u=diff[:,2]-diff[:,0]
        check(report_se(u,.9875,g),dst['signed_minus_anonymous']['adjusted'])
        print('    changed words, anonymous/travel/signed',np.round(100*diff[g].mean(0),2))
    z=data(t+'tone')
    if z:
        for mode in ['fixed','refreshed']:
            target=indicator(prob(v['emotion'])) if mode=='fixed' else None
            l,r=[assign(dict(v,yes=z['yes'][:,j],emotion=z['emotion'][:,j]),target)[1] for j in (0,1)]
            dif=ref['tone'+t]['all'][mode]['soft']
            for k in ['author','check','selected','final']:
                m='all' if k=='author' else k
                check(pct(l[m]-r[m]),dif[k]['difference']['point'])
def corpora(t):
    d=data(t+'deli')
    if d:
        L,J,K=assign(d)
        y=J['all']-L['all']
        check(pct(y),ref['teamdialog'+t]['gaps']['soft-raw']['all']['point'])
        print('    DeliData attribution',round(pct(y),2))
        if 'time'+t in ref:
            ballot=data('dialogtime')
            for name,key,mask in [('change','changed','eval'),('gain','delta','eval'),('probing','probe','ann')]:
                who=(K['route']*ballot[key]).sum(1)
                test=ballot[mask].astype(bool)
                benefit=who-ballot[key].mean(1)
                check(pct(benefit[test]),ref['time'+t]['results'][name]['gaps']['known-uniform']['point'])
    for key in ['meld','go']:
        v=data(t+key)
        if not v:continue
        base=ref['corpusmenu'+t][key]['metrics']
        for name,s in [('binary',v['yes'].mean(-1)),('sourcemenu',v['source']),('labelmenu',np.log(v['labels'])),('both',.5*(v['source']+np.log(v['labels'])))]:
            raw=s
            if name in ('sourcemenu','labelmenu'):
                raw=v['labels'] if name=='labelmenu' else np.exp(s)
                for target,axis in [('source',1),('label',2)]:
                    def hit(x):
                        upright=x.swapaxes(axis,-1)
                        return (indicator(upright).swapaxes(axis,-1)*v['truth']).sum((1,2))/3.
                    qa,qb=hit(raw),hit(s)
                    old=ref['corpusmenu'+t][key]['menu_ties'][name][target]
                    check([pct(qa),pct(qb),(abs(qa-qb)>1.e-9).sum()],[old[k] for k in ('prob','log','changed')])
            for method,score in [('raw',raw),('soft',balanced(s))]:
                y=v['truth'];source=indicator(score.transpose(0,2,1)).transpose(0,2,1)
                acc=[pct((x*y).sum((1,2))/3) for x in (source,indicator(score))]
                check(acc,base[name+'_'+method])
    for group in ['go','meld','report']:
        v=data(t+'memory'+group)
        if not v:continue
        verify_retrieval(t,group,v)
        d=v['donor']
        for j,name in enumerate(['emotion','quote']):
            c=(d[:,:,1,j]-d[:,:,2,j]).mean((1,2,3))
            check(pct(c),ref['context'+t][group][name]['source_gain']['point'])
        print('    late-key transfer',group,np.round(100*(d[:,:,1]-d[:,:,2]).mean((0,1,3,4)),2))
def evidence(t):
    import itertools
    tags={'meld':'meld','go':'go','reports':'report','deli':'deli','arc':'arc'}
    perm=np.array([np.eye(3)[list(p)] for p in itertools.permutations(range(3))])
    for task,tag in tags.items():
        x=data(t+task)
        if not x:continue
        if task=='arc':x={k:w[372:] for k,w in x.items()}
        t0=tag+t
        b=ref.get('distinction_legacy',{}).get(t0) or ref.get('distinction_new',{}).get(t0)
        if not b:continue
        hit=x['truth'] if task in ['go','meld'] else np.eye(3)[x['source']]
        s=x['yes'].mean(-1)
        prob_perm=softmax(np.einsum('nij,mij->nm',s,perm),axis=1)
        marg=np.einsum('nm,mij->nij',prob_perm,perm)
        same=s-s.mean(-1,keepdims=True)
        for k,z in [('raw',s),('exact',marg),('center',same)]:
            score=indicator(z.transpose(0,2,1)).transpose(0,2,1)
            check(pct((score*hit).sum((1,2))/3),b['accuracy'][k])
        # Independent re-derivation with each non-target column replaced.
        for j in range(3):
            q=s.copy()
            al=[r for r in range(3) if r!=j]
            q[:,:,al]=s[:,:,al].mean(2,keepdims=True)
            w=softmax(np.einsum('nij,mij->nm',q,perm),axis=1)
            check(np.einsum('nm,mi->ni',w,perm[:,:,j]),softmax(same[:,:,j]*1.5,axis=1))
        print('    attribution, three vs collapsed to two',task,round(b['margins']['exact-center']['point'],2))
def factorial():
    import itertools,math
    lab=['25','3']
    tables={t:data(t+'reports') for t in lab+['ll'] if data(t+'reports')}
    effects={}
    for t,v in tables.items():
        L,J,K=assign(v)
        d=J['route']-L['route']
        effects[t]=d
        if t!='ll':
            mask=np.arange(384)%3!=1
            final=(d*v['strict']).sum(1)
            details=ref['dimensions'][t]['estimates']['no_unit']
            check(pct(final[mask]),details['final']['point'])
            check(report_se(final,.95,mask),details['final']['ci'])
            p=data(t+'budget')
            if p:
                for i in range(1,9):
                    u=[indicator(p['groups'][:,j].mean(1)) for j in itertools.combinations(range(8),i)]
                    acc=(np.stack(u)*v['strict']).sum(2).mean(1)
                    b=ref['curve'][t][str(3*i)]
                    check(100*np.array([acc.mean(),acc.min(),acc.max()]),[b['direct'],*b['template_range']])
        for h,u in tables.items():
            a=t+'_'+h
            c=ref.get('cross_all',ref['cross_old'])['grid']
            if a not in c:continue
            m=data(h+'registry')
            z=c[a]['gaps']
            check(pct((d*u['strict']).sum(1)),z['standard']['point'])
            check(pct((d*(m['period']-m['number'])).sum(1)),z['move']['point'])
    if 'roles' not in ref or not data('roles25_3'):return
    for replay in [False,True]:
        der={};anchor='frozen' if replay else 'uncached'
        output=ref['roles'][anchor]
        for w,e,m,r in itertools.product(lab,repeat=4):
            old=tables[w]
            z=old['emotion'] if replay and w==e else data('roles'+w+'_'+e)['affect']
            s=old['yes'] if replay and w==m else data('roles'+w+'_'+m)['match']
            v=dict(old,yes=s,emotion=z,strict=tables[r]['strict'])
            L,J,K=assign(v)
            y=J['final']-L['final']
            check(pct(y),output['details']['_'.join((w,e,m,r))]['final'])
            der[tuple(x=='3' for x in (w,e,m,r))]=y
        for i,name in enumerate(['writers','emotion','matcher','reader']):
            val=np.zeros(384)
            for key,h in der.items():
                if key[i]:continue
                alt=list(key);alt[i]=True
                val+=(der[tuple(alt)]-h)/(4*math.comb(3,sum(key)))
            q=output['attribution']['final']['effects'][name]
            check(pct(val),q['point'])
            check(report_se(val,.9875),q['adjusted'])
        if 'role_dependence' in ref:
            dep=ref['role_dependence'][anchor]['final']
            keys=['writers','emotion','matcher','reader']
            for i,j in itertools.combinations(range(4),2):
                root=dep[keys[i]+'_'+keys[j]]
                # Walsh contrast over the 16 actual settings, averaged over nuisance roles.
                delta=sum(x*(1 if g[i]==g[j] else -1)/4 for g,x in der.items())
                check(pct(delta),root['result']['point'])
                check(report_se(delta,1-.05/6),root['result']['adjusted'])
                check([pct(np.delete(delta.reshape(8,48),k,axis=0)) for k in range(8)],root['omit'])
    print("All four roles and factorial replacements verified.")
def arbitrary_marker(t):
    import itertools
    z=data(t+'marker');d=ref.get('marker'+t)
    if not z or not d:return
    generators=np.random.default_rng(20261227)
    ii=(6*generators.integers(8,size=(10000,8,1),dtype=np.int32)+generators.integers(6,size=(10000,8,6),dtype=np.int32)).reshape(-1,48)
    v={k:a[z['ids']] for k,a in data(t+'reports').items()}
    check(z['update'],np.take_along_axis(z['note'],v['source'],axis=1))
    status=(z['update']==0)*v['error']
    cases=status.sum(1).reshape(-1,3)
    check(cases.sum(1),np.ones(48))
    f=indicator(prob(v['emotion']));g=(z['note']==0).astype(float)
    out={}
    for mode,var in [('emotion','logits'),('travel','plain')]:
        raw=z[var]
        logodds=(raw[...,0,0]-raw[...,0,1]-raw[...,1,0]+raw[...,1,1])/2
        score=np.stack([np.take_along_axis(logodds,np.array(p)[z['update']][:,:,None,None],axis=3)[...,0] for p in itertools.permutations(range(3))])
        a=balanced(score.reshape(-1,3,3)).reshape(score.shape)
        votes=indicator(a.swapaxes(-1,-2)).swapaxes(-1,-2)
        for c,q in [('author',np.eye(3)[v['source']]),('final',v['strict'][:,:,None])]:
            values=(votes*q[None]).sum(2)
            for label,focus,mask in [('original',f,np.ones_like(cases)),('indicated',g,np.ones_like(cases)),('error',g,cases),('valid',g,1-cases)]:
                per=((values*focus[None]).sum(2).reshape(6,48,3)*mask[None]).sum(2)/mask.sum(1)
                change=per[0]-per.mean(0)
                out[label,c,mode]=change
                r=d['soft'][label][c][mode]
                check(pct(change),r['effect'])
                check(100*np.quantile(change[ii].mean(1),[.025,.975]),r['ci95'])
    for l in ['original','indicated','error','valid']:
        for k in ('author','final'):
            diff=out[l,k,'emotion']-out[l,k,'travel']
            a=d['soft'][l][k]['difference']
            check(pct(diff),a['effect'])
            check(100*np.quantile(diff[ii].mean(1),[.025,.975]),a['ci95'])
    p,e,h=[out[k,'final','emotion'] for k in ('indicated','error','valid')]
    check(p,(e+2*h)/3)
    r=d['sensitivity']
    check(-h.mean()/(e.mean()-h.mean()),r['critical'])
    eb,hb=e[ii].mean(1),h[ii].mean(1)
    ok=(eb>0)&(hb<0);check(ok.sum(),r['interior'])
    check(np.quantile(-hb[ok]/(eb[ok]-hb[ok]),[.025,.975]),r['interval_on_interior'])
    check(100*np.quantile(p[ii].mean(1),[.05,.95]),r['ci90'])
    check(max(abs(np.asarray(r['ci90']))),r['symmetric90'])
    print('    random marker, group intervals and break-even prevalence',t)
def judge_risk(t):
    x=data(t+'arc')
    if not x or 'cue_advice' not in x:return
    truth=x['error'];T=372
    ids=np.random.default_rng(27122716).integers(385,size=(10000,385),dtype=np.int32)
    for method,coupling in [('soft',balanced(x['matching'])),('true',np.eye(3)[x['source']])]:
        names=['uncertain','advice','verdict','emotion']
        features={}
        for k in names:
            m=x[k if k=='emotion' else 'cue_'+k]
            features[k]=np.einsum('rij,rj->ri',coupling,m.mean(-1))
        out={}
        r=ref['cues'+t][method]
        for k in names+['other','all']:
            include=[k] if k in names else names[:3] if k=='other' else names
            X=np.stack([x['update']]+[features[v] for v in include],-1)
            u=X[:T].reshape(-1,1+len(include))
            fit=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,solver='lbfgs')).fit(u,truth[:T].ravel())
            score=fit.predict_proba(X[T:].reshape(-1,u.shape[1]))[:,1].reshape(-1,3)
            params=r['settings'][k]
            check(fit.steps[1][1].coef_[0],params['weights'],atol=1.e-5)
            m=dict(brier=((score-truth[T:])**2).mean(-1),
                   nll=-np.log(np.where(truth[T:]>0,score,1-score)).mean(-1),
                   net=(indicator(score)*x['strict'][T:]).sum(-1))
            if k in names:
                cue=x[k if k=='emotion' else 'cue_'+k]
                vote=indicator(coupling[T:].swapaxes(1,2))
                choice=(vote*indicator(prob(cue[T:]))[:,:,None]).sum(1)
                m['follow']=(choice*x['strict'][T:]).sum(-1)
                m['gap_uniform']=m['follow']-x['strict'][T:].mean(-1)
            for i,v in m.items():check(v.mean(),r['metrics'][k][i])
            out[k]=m
        for key,values in r['gaps'].items():
            i,j=key.split('-')
            for h,row in values.items():
                delta=out[i][h]-out[j][h]
                check(pct(delta),row['point'])
                check(100*np.quantile(delta[ids].mean(1),[.025,.975]),row['ci'])
    print('    repeated risk-model fits, cue comparisons and sampling intervals',t)
def science(t):
    x=data(t+'arc')
    if not x:return
    p={k:a[:372] for k,a in x.items()};v={k:a[372:] for k,a in x.items()}
    d=ref['arc'+t]
    L,J,K=assign(v)
    net=J['final']-L['final'];truth=K['final']-v['strict'].mean(-1)
    for k,u in [('known-uniform',truth),('soft-raw',net)]:
        dst=d['gaps'][k]['net']
        check(pct(u),dst['point'])
        iid=np.random.default_rng(27122716).integers(385,size=(10000,385),dtype=np.int32)
        check(100*np.quantile(u[iid].mean(1),[.00625,.99375]),dst['adjusted'])
    linkage(p,v,{'a':v['strict']},{'a':1.},'link_science'+t)
    tests=risks(p,v)
    if 'limit'+t in ref:
        # Independent dual, evaluating the five possible slopes at integer costs.
        d0=ref['limit'+t]['metrics']
        w=K['route'];n=len(w)
        vals=v['strict'][:,None,:]-np.arange(-2,3)[:,None,None,None]*np.eye(3)[None,:,:]
        for name,method in [('raw',L),('soft',J),('known',K)]:
            q=method['selected'].mean()
            up=(np.arange(-2,3)*q+(w*vals.max(-1)).sum((1,2))/n).min()
            lo=(np.arange(-2,3)*q+(w*vals.min(-1)).sum((1,2))/n).max()
            check(100*np.array([q,lo,method['final'].mean(),up]),d0[name])
    if data('science70') and 'cost_revision'+t in ref:
        sec=data('science70')['second']
        base=p['first']==1
        r=np.array([[z[~base].mean(),1-z[base].mean()] for z in [p['second'],sec[:372]]])
        h=ref['cost_revision'+t]
        check(r,h['training_rates'])
        b=h['results']['mixed']
        check(pct(sec[372:]-v['first']),b['scores']['big_always']['net'])
        for k,z in dict(tests,confidence=1-v['confidence']).items():
            obs=[];orig=[]
            for pos in np.eye(3,dtype=int):
                c0,h0=r[pos].T
                val=np.where(pos,sec[372:],v['second'])-v['first']
                new=z*(c0+h0)-h0
                obs.append((indicator(new)*val).sum(1))
                orig.append((indicator(z)*val).sum(1))
            diff=np.mean(obs,axis=0)-np.mean(orig,axis=0)
            b=h['results']['mixed']
            check(pct(obs),b['scores'][k+'_weighted']['net'])
            check(pct(orig),b['scores'][k+'_plain']['net'])
            check(pct(diff),b['diff'][k+'_plain']['point']+b['scores'][k+'_weighted']['net']-b['scores']['full_weighted']['net'])
            if k in b['effect']:check(pct(diff),b['effect'][k]['point'])
            if k=='full':check(100*np.quantile(diff[iid].mean(1),[.0125,.9875]),b['effect'][k]['adjusted'])
    for k,z in tests.items():
        val=(indicator(z)*v['strict']).sum(1)
        check(pct(val),d['methods']['uncosted_'+k]['net'])
    print('    ARC net gain known v uniform, joint v independent',np.round([pct(truth),pct(net)],2))

def logcolumns(s):
    from scipy.special import logsumexp
    return s-logsumexp(s,axis=1,keepdims=True)
def logrows(s):return logcolumns(s.transpose(0,2,1)).transpose(0,2,1)
def check_all_cuts(Q):
    """Independent check for a nearly disconnected score matrix.
    Enumerate every row subset up to complement, using at most eight rows.
    An update in the worst direction rescales only the members of that set.
    """
    n=Q.shape[1]
    assert 3<n<=8
    bits=(np.arange(1,1<<(n-1))[:,None]>>np.arange(n)[None,:])&1
    U=bits.astype(float)
    count=bits.sum(-1)
    for offset in range(0,len(Q),256):
        ids=np.arange(offset,min(offset+256,len(Q)))
        for it in range(400):
            z=Q[ids];A=np.exp(z)
            inside=U@A;outside=(1.-U)@A
            large=inside>.5
            # Compute the excess over an integer using the smaller of the two
            # probabilities of each event and its complement.
            gradient=np.where(large,-outside,inside).sum(2)+(large.sum(2)-count)
            curvature=(inside*outside).sum(2)
            error=gradient/curvature
            which=np.argmax(abs(error),axis=1)
            delta=error[np.arange(len(z)),which]
            go=abs(delta)>5.e-11
            if not go.any():break
            ids=ids[go]
            change=np.clip(-delta[go],-1.,1.)[:,None]*U[which[go]]
            Q[ids]=logcolumns(z[go]+change[:,:,None])
        else:raise ArithmeticError('Unresolved imbalance in a subset of authors.')
    return Q
def flexible(s,t=None):
    """Independent double precision solver with last potential zero and row normalization residuals."""
    from scipy.special import logsumexp
    n=s.shape[1]
    w=np.ones((len(s),1,n)) if t is None else t[:,None,:]*n
    h=np.zeros((len(s),n,1))
    todo=np.arange(len(s));pred=np.zeros_like(s)
    for k in range(600):
        L=logcolumns(s[todo]+h[todo]/w[todo]);x=np.exp(L);err=x.sum(2)-1.
        if n==3:
            # Evaluate each residual against the column containing its largest
            # event. This preserves the accuracy of very small probabilities.
            ids=x.argmax(-1)
            other=np.array([[(i+1)%3,(i+2)%3] for i in range(3)])
            spend=np.take_along_axis(x,other[ids],axis=2).sum(-1)
            room=np.take_along_axis(x[:,other,:].sum(2),ids[:,:,None],axis=-1)[:,:,0]
            err=spend-room
            ok=(abs(err)/(room+spend)).max(1)<4.e-12
        else:ok=abs(err).max(1)<1.e-12
        pred[todo[ok]]=L[ok]
        todo=todo[~ok]
        if not len(todo):break
        x=x[~ok];err=err[~ok];g=w[todo]
        if k<30:
            z=-np.log(x.sum(-1))*g.min(2)
        elif n==3:
            gram=(x/g)@x.transpose(0,2,1)*(1.-np.eye(3))
            degree=gram.sum(2)
            system=np.eye(3)-gram/degree[:,:,None]
            base=np.arange(len(todo));pos=degree.argmax(1)
            system[base,pos,:]=np.eye(3)[pos]
            y=-err/degree;y[base,pos]=0.
            z=np.linalg.solve(system,y[:,:,None])[:,:,0]
            z/=np.maximum(1.,np.abs(z).max(1,keepdims=True))
        else:
            b=x[:,:-1,:]/g
            jac=np.eye(n-1)[None]*(1.e-12+b.sum(2))[:,:,None]-b@x[:,:-1,:].transpose(0,2,1)
            y=np.linalg.solve(jac,-err[:,:-1,None])[:,:,0]
            z=np.column_stack((y,np.zeros(len(y))))/np.maximum(1.,np.abs(y).max(1,keepdims=True))
        h[todo]+=(z-z[:,[-1]])[:,:,None]
    assert not len(todo)
    check(np.exp(pred).sum(1),1);check(np.exp(pred).sum(2),1)
    if n>3:
        assert t is None
        pred=check_all_cuts(pred)
    return pred
def oracle(s):
    import itertools
    from scipy.special import logsumexp
    # Compare permanent-based metrics independently by enumeration for each 3-, 4- and 8-way group.
    n=s.shape[-1]
    idx=np.array(list(itertools.permutations(range(n))))
    out=[];match=[];full=[]
    for item in s:
        z=item[idx,np.arange(n)].sum(1)
        w=np.abs(z-z.max())<1.e-10
        match.append(np.mean(np.equal(idx[w],np.arange(n)),axis=0));full.append(w[0]/w.sum())
        norm=logsumexp(z);p=softmax(z)
        out.append(np.array([np.bincount(idx[:,a],p,minlength=n) for a in range(n)]).T)
    return np.log(out),np.array(match),np.array(full)
def logcheck(t):
    import itertools
    key='guarantee'+t
    if key not in ref:return
    for task,study in ref[key].items():
        v=data(t+{'report':'reports','deli':'deli','go':'go','meld':'meld','science':'arc'}[task])
        if not v:continue
        if task=='science':v={k:u[372:] for k,u in v.items()}
        X=v['truth'] if 'truth' in v else np.eye(3)[v['source']]
        y=v['yes'].mean(-1);U=np.full((len(y),3),1/3)
        if 'emotion' in v:
            W=indicator(prob(v['emotion']))
            check(np.bincount((W>0).sum(1),minlength=4),study['grid']['1']['count'])
        perm=np.array(list(itertools.permutations(range(3))))
        for k,j in study['grid'].items():
            z=y/int(k);L=logcolumns(z);A=flexible(z);Q=logcolumns(logrows(z))
            g=jointlog=(X*(A-L)).sum((1,2))/3
            check((np.exp(A)*(A-L)).sum((1,2))/3,jointlog)
            check((A-L)[:,perm,np.arange(3)].mean(-1),np.repeat(g[:,None],6,axis=1))
            for m,B in [('raw',L),('row',Q),('soft',A)]:
                h=j['all'][m]
                check(h['nll'],-np.mean((X*B).sum(1)))
                check(h['loses'],int(((X*(B-L)).sum((1,2))/3< -1.e-8).sum()))
                check(pct((indicator(B.transpose(0,2,1))*X.transpose(0,2,1)).sum(-1)),h['acc'])
            if 'priority' in j:
                M=(U+W)/2;R=flexible(z,M)
                for mode,J,F in [('priority',W,A),('half',M,A),('half',M,R)]:
                    # For every item independently, compute minimum over all 6 assignments.
                    stat=j[mode]['mixed' if F is R else 'soft']
                    d=J[:,None,:]*(F-L)
                    lo=d[:,perm,np.arange(3)].sum(2).min(1)
                    check(lo.mean(),stat['low']);check((X*d).sum((1,2)).mean(),stat['gain'])
                    check(((X*d).sum((1,2))< -1.e-8).sum(),stat['loses'])
                    if F is R:check((X*d).sum((1,2)),lo)
        print('    source score',t,task,'raw to joint',np.round([study['grid']['1']['all'][m]['nll'] for m in ['raw','soft']],4))
def linkcheck(t):
    v=data(t+'lexlink');k='lexlink'+t
    if not v or k not in ref:return
    o=v['owners'];fault=v['pairmask'];ix=v['i'];w=v['worked']
    maps=[];prior=[]
    ok=fault.sum(1)>0
    mask=np.zeros(384);mask[ix]=ok
    for i,mode in enumerate(['plain','travel']):
        a=ref[k][mode];check(a['n'],len(o));check(a['altered'],ok.sum())
        z=v['yes'][:,i].mean(-1).reshape(-1,3,3)
        T=indicator(prob(v['emotion'][:,i]))
        check(pct((v['slot']*T).sum(-1)),a['wordpick'])
        prior.append(T)
        effect={}
        for rule,S in [('raw',z),('soft',flexible(z)),('known',np.repeat(v['X'],2,axis=0))]:
            M=indicator(S.transpose(0,2,1)).transpose(0,2,1).reshape(len(o),2,3,3)
            if rule=='soft':maps.append(M)
            h=a['methods'][rule]
            check(pct(((M*v['X'][:,None]).sum(2)*v['slot']).sum(2)),h['wordsource'])
            y=np.einsum('buij,buj,bi->bu',M,T,w)
            delta=((2*fault-1)*y).sum(1)
            check(pct(delta[ok]),h['final']['point'])
            effect[rule]=np.zeros(384);effect[rule][ix]=delta
            if i==0 and rule=='soft':check(report_se(effect[rule],.9875,mask),h['final']['adjusted'])
        if i==0:check(report_se(effect['soft']-effect['raw'],.9875,mask),a['versus']['raw']['adjusted'])
    if 'relink'+t in ref:
        out=ref['relink'+t]['data']['soft']
        worlds={}
        for row,M in enumerate(maps):
            for column,T in enumerate(prior):
                val=np.einsum('buij,buj,bi->bu',M,T,w)
                delta=(fault*(val-val[:,::-1])).sum(-1)
                item=np.zeros(384);item[ix]=delta
                worlds[row,column]=item
                nm=[['original','priority'],['source','both']][row][column]
                check(pct(delta[ok]),out[nm]['point'])
        for k,term in [('priority_effect',(0,1)),('identity_effect',(1,0))]:
            dx=worlds[term]-worlds[0,0]
            check(pct(dx[mask>0]),out[k]['point'])
            check(report_se(dx,.95,mask),out[k]['ci'])
def largecheck(t):
    v=data(t+'panels');key='panels'+t
    if not v or key not in ref:return
    full=v['ell'].mean(-1)
    n0=len(full)
    check(n0,210)
    check(np.sort(v['order'],axis=1),np.tile(np.arange(8),(n0,1)))
    iid=np.random.default_rng(27122726).integers(n0,size=(10000,n0),dtype=np.int32)
    def evaluate(s,f=1):
        A=flexible(s);n=s.shape[1]
        scores={}
        for method,L in [('ind',logcolumns(s)),('row',logcolumns(logrows(s))),('soft',A)]:
            votes=indicator(L.transpose(0,2,1))
            top=np.diagonal(votes,axis1=1,axis2=2)
            per=top.reshape(n0,-1).mean(1)
            scores[method]=(per,-np.diagonal(L,axis1=1,axis2=2).mean(),100*top.prod(1).mean())
        return scores
    for size in ('four','eight'):
        base=full if size=='eight' else np.stack((full[:,:4,:4],full[:,4:,4:]),axis=1).reshape(-1,4,4)
        for temp in (1,2,4,8):
            v0=ref[key][size+str(temp)]
            d=v0['means'];Z=base/temp
            scores=evaluate(Z)
            for k,(x,y,j) in scores.items():check([pct(x),y,j],[d[k]['acc'],d[k]['nll'],d[k]['full']])
            if temp==1:
                Q,w,h=oracle(Z)
                check([pct(w),pct(h)],[d['hard']['acc'],d['hard']['full']])
                check(-np.diagonal(Q,axis1=1,axis2=2).mean(),d['exact']['nll'])
                check(pct(np.diagonal(indicator(Q.transpose(0,2,1)),axis1=1,axis2=2)),d['exact']['acc'])
                if size=='eight':
                    for other in ['ind','row']:
                        diff=scores['soft'][0]-scores[other][0]
                        check(100*np.quantile(diff[iid].mean(1),[.00625,.99375]),v0['delta'][other]['acc']['adjusted'])
    # Enumerate both omissions in a different order from scoring.
    mats=[]
    for i in range(8):
        for j in range(8):
            if i==j:continue
            rest=[k for k in range(8) if k not in (i,j)]
            mats.append(full[:,rest+[j]][:,:,rest+[i]])
    S=np.concatenate(mats,axis=0)
    R=np.zeros((len(S),8,8));R[:,:7,:7]=S;R[:,-1,-1]=-np.inf
    v0=ref[key]['incomplete']['means']
    for k,Q in [('forced_ind',logcolumns(S)),('forced_soft',flexible(S)),('null_soft',flexible(R))]:
        pred=indicator(Q.transpose(0,2,1))
        check(pct(np.diagonal(pred,axis1=1,axis2=2)[:,:6]),v0[k]['acc'])
        check(-np.diagonal(Q,axis1=1,axis2=2)[:,:6].mean(),v0[k]['nll'])
        if k=='null_soft':check(pct(pred[:,6,7]),v0[k]['reject'])


def compare8(t):
    v=data(t+'panels')
    if not v:return
    m=data(t+'octave')
    raw=v['ell'].mean(-1)
    def scores(M):
        return dict(ind=logcolumns(M),row=logcolumns(logrows(M)),soft=flexible(M),exact=oracle(M)[0])
    def acc(P):return np.diagonal(indicator(P.swapaxes(-1,-2)),axis1=1,axis2=2).mean(1)
    def nll(P):return -np.diagonal(P,axis1=1,axis2=2).mean(1)
    if m and 'octave'+t in ref:
        a=ref['octave'+t]
        check(m['rank'],v['order'])
        L=softmax(m['logits'],axis=-1)
        M=np.stack([np.roll(L[:,:,i],i,axis=2) for i in range(8)],axis=0).mean(0)
        W=np.log(np.take_along_axis(M,v['order'][:,None,:],axis=2))
        check(W,m['ell'])
        for name,y in [('source',W),('joint',.5*(W+logrows(raw))),('label',W.transpose(0,2,1))]:
            d=scores(y)
            for lab,Z in d.items():
                row=a[name]['means'][lab]
                check([pct(acc(Z)),nll(Z).mean()],[row['acc'],row['nll']])
            if name=='source':
                ix=np.random.default_rng(27122872).integers(210,size=(10000,210),dtype=np.int32)
                b=100*(acc(d['soft'])-acc(d['ind']))
                check(np.quantile(b[ix].mean(1),[.0125,.9875]),a['primary']['adjusted'])
        print('    all label rotations on eight comments',t)
    k=data(t+'temper8')
    if k and 'temp8'+t in ref:
        res=ref['temp8'+t]
        check(np.sort(k['rank'],axis=1),np.tile(np.arange(8),(80,1)))
        dev=k['ell'].mean(-1)
        U=np.array(res['grid'])
        assert U.shape==(65,4)
        ix=np.random.default_rng(27122873).integers(210,size=(10000,210),dtype=np.int32)
        for j,key in enumerate(['ind','row','soft','exact']):
            z=res['choices'][key]
            beta=U[:,j].argmin()/32.
            check(beta,z['beta'])
            for a,label in ((dev,'train'),(raw,'loss')):
                arg=a*beta
                if key=='exact':P=oracle(arg)[0]
                elif key=='soft':P=flexible(arg)
                elif key=='row':P=logcolumns(logrows(arg))
                else:P=logcolumns(arg)
                Z=nll(P)
                check(Z.mean(),z[label])
                if label=='loss':
                    check(pct(acc(P)),z['acc'])
                    check(np.quantile(np.log(8.)-Z[ix].mean(1),[.025,.975]),z['gain']['ci'])
        print('    development-selected scales and test losses',t)
        partialcheck(t,True)
def partialcheck(t,tuned=False):
    witness=data(t+'witness')
    if not witness:return
    d=ref['coverage'+t]
    S=data(t+'panels')['ell'].mean(-1)
    if tuned:
        r=ref['temp8'+t]
        witness={'missing':data(t+'temper8')['witness']}
        d={'omissions':dict(audit=r['audit'],results=r['omissions'])}
        S=S*r['choices']['ind']['beta']
    I,J=np.where(~np.eye(8,dtype=bool));z=[]
    for i,j in zip(I,J):
        rest=[k for k in range(8) if k!=i and k!=j]
        z.append(S[:,rest+[j]][:,:,rest+[i]])
    sub=np.stack(z,axis=1).reshape(-1,7,7)
    for name,a in witness.items():
        test=name=='missing'
        Z=sub if test else S;m=6 if test else int(name[1:]);n=Z.shape[1]
        answer=d['omissions'] if test else d['complete'][str(m)]
        pen=a[:,:n];b=a[:,n:2*n];delta=a[:,[-1],None]
        assert pen.min()>=-1.e-10 and b.min()>=0 and b.max()<=1 and delta.min()>=0
        check(b.sum(1),m)
        assert np.all((pen>1.e-8).sum(1)<m)
        L=logcolumns(Z)
        u=L-pen[:,:,None]
        Q=logcolumns(u)
        P=np.exp(Q)*b[:,None,:]
        surplus=P.sum(2,keepdims=True)-1.
        spare=np.maximum(0.,-surplus)
        moved=P*(np.maximum(0.,surplus)/(1.+np.maximum(0.,surplus)))
        X=(P-moved)+spare/spare.sum(axis=1,keepdims=True)*moved.sum(1,keepdims=True)
        check(delta,moved.sum((1,2),keepdims=True)/m)
        assert X.min()>=0 and np.max(X.sum(1))<=1.+1.e-7 and np.max(X.sum(2))<=1.+1.e-7
        check(X.sum((1,2)),m)
        from scipy.special import xlogy
        hi=(xlogy(X,X)-xlogy(X,X.sum(1,keepdims=True))-X*L).sum((1,2))/m
        costs=(Q-u)[:,0,:]
        lo=(np.sort(costs,axis=1)[:,:m]-np.sort(pen,axis=1)[:,-m:]).mean(1)
        assert (hi-lo).min()>=-1.e-8 and lo.min()>=-1.e-8
        check((hi-lo).max(),answer['audit']['maxgap'])
        for name0,Y in [('balanced',flexible(Z)),('robust',Q)]:
            w=Y-L
            source=w.mean(2)
            offset=w[:,0,:]-source[:,[0]]
            check(w,source[:,:,None]+offset[:,None,:])
            f=(np.sort(source,axis=1)[:,:m]+np.sort(offset,axis=1)[:,:m]).mean(1)
            vals=answer['results'][name0]
            check(f.mean(),vals['worst'])
            def diag(y):return np.diagonal(y,axis1=1,axis2=2)[:,:m if test else n]
            g=diag(w).mean(1)
            check(g.mean(),vals['gain'])
            check(-diag(Y).mean(),vals['nll'])
            check(pct(diag(indicator(Y.transpose(0,2,1)))),vals['acc'])
            if test:
                check((f< -1.e-8).sum(),vals['unsafe'])
                check((g< -1.e-8).sum(),vals['loses'])
                if tuned:
                    check((f>1.e-8).sum(),vals['strict'])
                    check((g>1.e-8).sum(),vals['positive'])
                    check(g.min(),vals['minimum'])
        if test:print('    verified robust envelopes',t,len(Z),'largest primal-dual gap',round((hi-lo).max(),8))
def tempcheck(t):
    for mode in ('reports','science'):
        if 'temp'+mode+t not in ref:continue
        if mode=='reports':tr,v=data(t+'pilot'),data(t+'reports')
        else:
            s=data(t+'arc');tr,v={k:u[:372] for k,u in s.items()},{k:u[372:] for k,u in s.items()}
        out=ref['temp'+mode+t]
        for k,m in out['methods'].items():
            for a,n0 in [(tr,'fit'),(v,'nll')]:
                X=np.eye(3)[a['source']]
                s=a['yes'].mean(-1)*m['scale']
                if k=='raw':z=logcolumns(s)
                elif k=='row':z=logcolumns(logrows(s))
                elif k=='soft':z=flexible(s)
                else:z=oracle(s)[0]
                check(-(X*z).sum(1).mean(),m[n0])
                if n0=='nll':
                    check(pct((X.transpose(0,2,1)*indicator(z.transpose(0,2,1))).sum(2)),m['acc'])
                    if k in ('raw','row'):
                        check((X*(flexible(s)-z)).sum(1).mean(),m['same_scale_nll_gain'])


def twocheck(t):
    import itertools
    from scipy.special import logsumexp
    if t not in ref.get('two_targets',{}):return
    x=ref['two_targets'][t];v=data(t+'reports')
    s=v['yes'].mean(-1);X=np.eye(3)[v['source']]
    L=logcolumns(s)
    odds=np.stack([s[:,i]-logsumexp(np.delete(s,i,axis=1),axis=1) for i in range(3)],1)
    u=np.maximum(0,np.sort(odds,axis=2)[:,:,:2].mean(-1))
    Q=logcolumns(s-u[:,:,None])
    mat=np.eye(3)[np.array(list(itertools.permutations(range(3))))]
    for k,a in [('local',L),('full',flexible(s)),('partial',Q)]:
        z=x['methods'][k]
        g=((a-L)*X).sum(1)
        truth=np.sort(g,axis=1)[:,:2].mean(1)
        possible=np.einsum('bij,pij->bpj',a-L,mat)
        worst=np.sort(possible,axis=2)[:,:,:2].mean(2).min(1)
        est=indicator(a.transpose(0,2,1)).transpose(0,2,1)
        check([g.mean(),truth.mean(),worst.mean(),(truth< -1e-8).sum(),(worst>1e-8).sum(),pct((est*X).sum(1))],
            [z[vv] for vv in ('observed','worst','cert','bad','better','accuracy')])
    print('    all true pairs and alternative author assignments checked',t)
def signcheck(t):
    import itertools
    q=data(t+'sign')
    if not q:return
    v=data(t+'reports');ref0=ref['sign'+t];key=ref0['edited']
    perm=np.array(list(itertools.permutations(range(3))))
    idx=q['indices']
    original_edits=data(t+'switch')['choice'][idx]
    check(q['old'],original_edits[:,2])
    check(q['anonymous'],original_edits[:,0])
    source=np.argsort(v['source'],axis=1)
    o=(source[:,None,:]==perm[None,:,:]).all(2)
    check(o.sum(1),1)
    true=o.argmax(1)
    where=q['slots'].argmax(2)
    new=source[idx].copy();groups=np.arange(len(idx))
    new[groups[:,None],where]=q['owner'].argmax(2)[:,::-1]
    swapped=np.array([np.flatnonzero((perm==x).all(1))[0] for x in new])
    assert (swapped!=true[idx]).all()
    for name,p in [('soft',q['edited']),('hard',indicator(q['edited']))]:
        z=p[:,0]-p[:,1]
        changes=(z*(q['owner'][:,0]-q['owner'][:,1])[:,None]).sum(-1)*.5
        a=changes[groups,true[idx]];b=changes[groups,swapped]
        for metric,x in [('true',a),('reversed',b),('common',(a+b)/2),('byline',(a-b)/2),('any',changes.mean(1))]:
            check(pct(x),key[name][metric]['point'])
        if name=='soft':
            # Fit the held pair directly from the four signings with a different third name.
            yh=ref['trio'+t]['holdout']
            d=q['owner'][:,0]-q['owner'][:,1]
            dirs=np.eye(3)[perm[:,where[:,0]]].transpose(1,0,2)-np.eye(3)[perm[:,where[:,1]]].transpose(1,0,2)
            check(dirs[groups,true[idx]],d)
            held=(np.abs(dirs)==np.abs(d[:,None,:])).all(-1)
            check(held.sum(1),2)
            fore=(z*dirs*(~held)[...,None]).sum((1,2))/8.
            actual=z[groups,true[idx]]
            text=original_edits[:,0,0]-original_edits[:,0,1]
            addition=fore[:,None]*d
            check(pct(fore),yh['alpha']['point'])
            check(pct(a),yh['observed']['point'])
            for field,prediction,base in [('anonymous',text,0.),('combined',text+addition,text),('witness',addition,0.)]:
                check(100.*np.sum((actual-prediction)**2)/np.sum((actual-base)**2),yh[field]['point'])
            x=np.zeros(len(source));x[idx]=(a-b)/2
            check(report_se(x,.9875,np.isin(np.arange(len(x)),idx)),key[name]['byline']['adjusted'])
    n=len(source);j=np.arange(n)
    s=v['yes'].mean(-1);e=oracle(s)[0]
    forecasts={'ind':softmax(s,axis=1),'balanced':np.exp(flexible(s)),'exact':np.exp(e),
               'row':softmax(logrows(s),axis=1),'maximum':s}
    for k,p in [('prob',q['natural']),('top',indicator(q['natural']))]:
        a=ref0['original'][k]
        Y=(p*v['strict'][:,None,:]).sum(-1)
        gain=Y[j,true]-Y[:,:6].mean(1)
        check(pct(gain),a['gaps']['truth_random']['final']['point'])
        if k=='prob':check(report_se(gain,.9875),a['gaps']['truth_random']['final']['adjusted'])
        for name,mat in forecasts.items():
            w=indicator(mat[:,perm,np.arange(3)].sum(2))
            final=(w*Y[:,:6]).sum(1)
            acc=(w*(perm[None]==source[:,None]).mean(2)).sum(1)
            check([pct(final),pct(acc)],[a['levels'][name][h] for h in ('final','author')])
    print('    complete byline permutation tests passed',t)
def objectcheck(t):
    d=data(t+'object')
    if not d:return
    v=data(t+'arc')
    if v:
        for tag in ['first','second']:check(d[tag],v[tag][372:])
    R=np.random.default_rng(27122728).integers(385,size=(10000,385),dtype=np.int32)
    K=np.arange(385)
    i,j,k=d['people'].T
    owner=np.eye(3)[i]-np.eye(3)[j]
    align=((-owner)*d['first']).sum(1)
    mask=abs(align)>0
    branch=d['second']-d['first']
    def stats(m,rule,r):
        z=(m*owner[:,None,None,None,:]).sum(-1)
        H=z.mean(1)/2
        x=H[:,0,1]-H[:,1,0]
        task=(H[:,0,:]-H[:,1,:]).mean(1)
        c=(H[:,:,0]-H[:,:,1]).mean(1)
        check(x,task-c)
        check([pct(b) for b in [task,c,x]],[r[a]['point'] for a in ['task','extra','shift']])
        hit=((m[:,:,0,1]-m[:,:,1,0]).mean(1)*branch).sum(1)*align
        check(pct(hit[mask]),r['net']['change']['point'])
        if rule=='direct':
            search=(m[K,:,0,1,i]+m[K,:,1,0,j])/2
            other=(m[K,:,0,1,j]+m[K,:,1,0,i])/2
            check((search-other).mean(1),x)
            check([pct(search),pct(other)],[r['negative'],r['positive']])
            check([np.sum(x>1.e-10),np.sum(x< -1.e-10)],[r['more'],r['less']])
            check(100*(z[:,:,0,1]-z[:,:,1,0]).mean(0)*.5,[r['first']['point'],r['last']['point']])
            for col,labels in enumerate(['side_topic','syntax','lexical']):
                for kk,conditional in enumerate(r[labels]):
                    check(pct(x[d['meta'][:,col]==kk]),conditional['point'])
            check(100*np.quantile(x[R].mean(1),[.00625,.99375]),r['shift']['adjusted'])
            check(100*np.quantile(hit[R].sum(1)/mask[R].sum(1),[.025,.975]),r['net']['change']['ci'])
    for run,label in enumerate(['epistemic','valence']):
        table=ref['referent'+t][label]
        stats(d['direct'][:,run],'direct',table['direct'])
        stats(indicator(d['direct'][:,run]),'choice',table['choice'])
        S=d['yes'][:,run].mean(-1)
        mix=S.reshape(-1,3,3)
        for key,M in [('raw',mix),('soft',flexible(mix)),('norm',logrows(mix))]:
            y=indicator(M[:,:,0]).reshape(len(S),2,2,2,3)
            stats(y,key,table[key])
            correct=y[K,:,0,1,i]*y[K,:,1,0,j]
            check(pct(correct),table[key]['both'])
            check(pct((y[K,:,0,1,i]+y[K,:,1,0,j])/2),table[key]['neg'])
    print('    bearer and topic held apart',t,[round(ref['referent'+t][k]['direct']['shift']['point'],2) for k in ('epistemic','valence')])

def polarity(t):
    import itertools
    raw=data(t+'rotation')
    if not raw:return
    w=data(t+'sign')
    v=data(t+'reports')
    n=len(v['source'])
    S=v['yes'].mean(-1)
    recipes={'uniform':np.full_like(S,1./3.),'soft':balanced(S)}
    perms=np.array(list(itertools.permutations(range(3))))
    B=np.eye(3)[perms].transpose(0,2,1)
    recipes['exact']=np.einsum('np,pij->nij',softmax(np.einsum('nij,pij->np',S,B),axis=1),B)
    g=np.array([1.,-1.,-1.,1.,1.,-1.])
    check(B.reshape(6,-1).T@g,0.)
    def prob0(k,L,ids):
        table=ref['trio'+t][k]
        N=len(ids)
        if k=='natural':
            x=softmax(L,axis=-1).mean(-2)[:,:6]
            c=L.mean(-2)[:,:6]
            check(x,w[k][:,:6])
        else:
            both=softmax(L,axis=-1).mean(-2)
            check(both,w[k])
            x=both[:,0]-both[:,1]
            c=L[:,0].mean(-2)-L[:,1].mean(-2)
        for key,V in [('response',x),('logit',c)]:
            b=V[:,g>0].mean(1)-V[:,g<0].mean(1)
            y=V.mean(1)
            z=V-y[:,None,:]
            # Direct leave-one-out imputation and residual.
            errors=[]
            for i in range(6):
                u=V[:,g!=g[i]].sum(1)
                j=np.where((g==g[i]) & (np.arange(6)!=i))[0]
                infer=u-V[:,j].sum(1)
                errors.append(infer-V[:,i])
            err=np.sum(np.stack(errors,1)**2,(1,2))
            den=np.sum(z**2,(1,2))*36/25
            check(err,54*np.sum(b*b,1))
            check(100*err.sum()/den.sum(),table[key]['rse']['point'])
            check(4*err.sum()/den.sum(),table[key]['fraction']['point'])
            if key=='response':
                check(pct(np.sum(np.abs(b),axis=1)/2),table['tv']['point'])
                rng=np.random.default_rng(20261227)
                ix=16*rng.integers(8,size=(10000,8,1),dtype=np.int32)+rng.integers(16,size=(10000,8,16),dtype=np.int32)
                def boot(q):
                    r=np.zeros(n);r[ids]=q
                    return r.reshape(128,3).sum(-1)[ix].sum((1,2))
                check(np.quantile(4*boot(err)/boot(den),[.00625,.99375]),table[key]['fraction']['adjusted'])
        Y=np.einsum('nij,nj->ni',x,v['strict'][ids])
        for claim,A in recipes.items():
            m=A[ids]
            # Unique minimum-norm solution, shifted to both probability boundaries.
            base=m.reshape(N,-1)@np.linalg.pinv(B.reshape(6,-1))
            check(base@g,0.)
            lo=base-base[:,g>0].min(1,keepdims=True)*g
            hi=base+base[:,g<0].min(1,keepdims=True)*g
            for ends in (lo,hi):
                check(ends.sum(1),1.)
                assert ends.min()>-1e-8
                check(ends@B.reshape(6,9),m.reshape(N,-1))
            width=np.abs(((hi-lo)*Y).sum(1))
            check(pct(width),table['width'][claim]['width']['point'])
    prob0('natural',raw['natural'],np.arange(n))
    prob0('edited',raw['edited'],w['indices'])
    print('    balanced sets, leave-out cells and identified intervals',t)

def addition(t):
    z=data(t+'addition')
    if not z:return
    base=data(t+'registry')
    for router in ['25','3']:
        v=data(router+'reports')
        S=v['yes'].mean(-1)
        new=balanced(S)
        m=indicator(prob(v['emotion']))
        dr=source_rule(v,new,m)['vote']-source_rule(v,S,m)['vote']
        d=np.einsum('nij,nj->ni',dr,m)
        check(d.sum(1),0.)
        number=v['fields'][:,:,0]
        period=v['fields'][:,:,2]
        for k,x in {**z,'product':base['product'],'given':base['given']}.items():
            u=ref['increment'+t][router][k]
            y=np.maximum(0.,x)
            d0=(y-base['given'])*(period-number)
            gap=np.sum(d*d0,axis=1)
            if k in z:check(report_se(gap,1-.05/6),u['adjusted'])
            check(pct(gap),u['point'])
            delta=np.sum(d*v['error'],axis=1).reshape(8,-1,3)
            dv=np.sum(d0*v['error'],axis=1).reshape(8,-1,3).mean(1)
            rv=np.sum(y*v['error'],axis=1).reshape(128,3)
            check(100*rv.mean(0),u['by_field'])
            check(pct(delta.mean(1)*(dv.sum(0)-dv)/7),u['fore'])
    print('    matched key computations',t)

def bonus_read():
    q=data('blindform')
    if not q:return
    for h,u in enumerate(('flag','clear','lottery')):
        d=q['forecast'][:,h]
        check(d.sum(-1),1.)
        denom=ref['payread'][u]
        mean=.5*(d[:,0,0]+d[:,1,0][:,:,[1,0,2]])
        ctrl=.5*(d[:,:,1]+d[:,:,2][:,:,:,[1,0,2]]).mean(1)
        for val,label in ((mean,'by_form'),(ctrl,'controls')):
            check(indicator(val).sum(0),denom[label]['top'])
            check(100*val.mean(0),denom[label]['mean'])
    print('    Bonus wording audit complete')
def goaltrial():
    z=data('llgoals')
    if not z:return
    import random
    r=random.Random(27122878)
    n=[0,1,2]*42+[0,1];r.shuffle(n)
    idx=3*np.arange(128)+np.array(n)
    check(idx,z['selected']);check(np.bincount(z['form']),np.full(16,8))
    v=data('3reports')
    who=v['source'][idx[:,None],z['pair']]
    check(who,z['owners'])
    X=np.eye(3)[who]
    sign=X[:,0]-X[:,1]
    direction=(v['error'][idx]*sign).sum(-1)
    mask=np.repeat(abs(direction),3)
    logits=z['logits'].reshape(-1,3,3)
    probs=softmax(logits,axis=-1)
    p=np.stack([np.roll(probs[:,h],h,axis=-1) for h in range(3)]).mean(0).reshape(128,2,3,2,3)
    check(p,z['choice'])
    q=ref['goaltrial'];effects=[]
    def verify(value,row,adj=False,w=None):
        b=np.repeat(value,3)
        check(pct(b[w!=0] if w is not None else b),row['point'])
        check(report_se(b,.95,w),row['ci'])
        if adj:check(report_se(b,.975,w),row['adjusted'])
    for i,k in enumerate(['anon','signed']):
        a=q['results'][k]
        dp=p[:,i,:,0]-p[:,i,:,1]
        shift=np.einsum('rgi,ri->rg',dp,sign)/2
        for j,m in enumerate(['flag','clear','random']):verify(shift[:,j],a[m])
        turn=(shift[:,0]-shift[:,1])/2
        verify(turn,a['interaction'],True)
        effects.append(turn)
        hit=np.einsum('ri,ri->r',dp[:,0]-dp[:,1],v['strict'][idx])*.5*direction
        verify(hit,a['success'],w=mask)
        check(100*turn.reshape(8,16).mean(1),a['byfamily'])
        check([pct(turn[z['form']==j]) for j in range(16)],a['byform'])
    verify(effects[1]-effects[0],q['visible'])
    print('    independent goal reader, unfiltered 128 reports checked')
def goalcheck(t):
    import itertools
    z=data(t+'pay')
    if not z:return
    v=data(t+'reports')
    truth=np.eye(3)[v['source']]
    s=v['yes'].mean(-1)
    perceived=indicator(prob(z['feel'])[z['key']])
    eta=(perceived[:,0,0]-perceived[:,0,1]-perceived[:,1,0]+perceived[:,1,1])/2
    assert len(eta)==384 and perceived.shape==(384,3,3)
    def perm(X): return indicator(X.swapaxes(1,2)).swapaxes(1,2)
    for k,Q in [('signed',None),('anon',None),('raw',perm(s)),('norm',perm(logrows(s))),('soft',perm(balanced(s))),('known',truth)]:
        r=ref['payoff'+t]['results'][k]
        def effect(indices,allpairs=False):
            w=np.array([np.eye(3)[[i,j,3-i-j]] for i,j in indices])
            target=np.einsum('rij,rkj->rki',truth,w)
            if Q is None:p=z['direct'][:,int(k=='signed')]
            else:
                R=np.einsum('rij,rkj->rki',Q,w)
                p=np.stack([perceived@R,perceived[:,:,[1,0,2]]@R],axis=2)
            check(p.sum(-1),1.)
            u=(target[:,0]-target[:,1])
            change=p[:,:,0]-p[:,:,1]
            vals=np.einsum('rab,rb->ra',change,u)/2
            I=(vals[:,0]-vals[:,1])/2
            if not allpairs:
                check(100*vals.mean(0),[r[q]['point'] for q in ('flag','clear','random')])
                check(pct(I),r['interaction']['point'])
                if Q is None:check(report_se(I,.9875),r['interaction']['adjusted'])
                side=(u*v['error']).sum(1)
                score=side*((change[:,0]-change[:,1])*v['strict']).sum(1)*.5
                check(pct(score[abs(side)>.5]),r['success']['point'])
                check(report_se(score,.95,abs(side)>.5),r['success']['ci'])
            return I
        effect(z['pair'])
        if Q is not None:
            vals=np.mean([effect([ij]*384,True) for ij in itertools.combinations(range(3),2)],0)
            check(vals,eta*((Q*truth).sum((1,2))-1.)/2)
            check(pct(vals),r['mean_all']['point'])
    print('    signal polarity, roles and outcomes',t)

def mixcheck(t):
    bundles=data(t+'sign')
    if not bundles:return
    for tag in ('natural','edited'):
        x=data(t+'mix'+tag)
        truth=ref['mixture'+t][tag]
        v=bundles[tag].reshape(len(x['anonymous']),-1,3)
        S=v[:,:6]
        if tag=='natural':check(x['anonymous'],v[:,6])
        M=x['weights'];w=x['witness'];q=x['anonymous']
        check(M.sum(1),1.)
        assert M.min()>-1.e-6 and w.min()>-1.e-6 and w.max()<=1.+1.e-6
        # Primal mixture and dual payoff together certify minimal residuals.
        a=np.sum(np.abs(np.einsum('ni,nij->nj',M,S)-q),1)/2
        b=np.einsum('nij,nj->ni',q[:,None]-S,w).min(1)
        check(a,x['distance'],2.e-6);check(b,x['distance'],2.e-6)
        check(pct(x['distance']),truth['tv']['point'])
        if tag=='natural':check(report_se(x['distance'],.975),truth['tv']['adjusted'])
    print('    conditional policy mixture, primal and dual bounds',t)
def verify_parts(rows,xy,w):
    a,b,c,d=xy
    x=(b-a+d-c)/2
    vals=dict(change=d-a,name=x,rest=(d-a)-x,gap=b-c,mi=d-b-c+a,
              name_first=b-a,name_second=d-c,rest_first=c-a,rest_second=d-b)
    for label,z in vals.items():
        row=rows[label]
        check(pct(z),row['point'])
        boot=100*(w@z)
        check(np.quantile(boot,[.025,.975]),row['ci'])
        if 'adjusted' in row:
            check(.025,row['alpha'])
            check(np.quantile(boot,[.0125,.9875]),row['adjusted'])
def verify_retrieval(t,group,z):
    if 'readpath'+t not in ref:return
    block=z['block'];n=len(block)
    if group=='report':
        rng=np.random.default_rng(20261227)
        r=16*rng.integers(0,8,size=(10000,8,1),dtype=np.int32)+rng.integers(0,16,size=(10000,8,16),dtype=np.int32)
        weights=np.zeros((10000,128))
        np.add.at(weights,(np.arange(10000)[:,None],r.reshape(-1,128)),1.)
        weights=weights[:,block]
    else:
        m=int(np.max(block))+1
        weights=np.random.default_rng(27122609+m).multinomial(m,[1/m]*m,size=10000)[:,block]
    weights=weights/weights.sum(1,keepdims=True)
    def verify(y,b):
        check(pct(y),b['point'])
        vals=100*weights@y
        check(np.quantile(vals,[.025,.975]),b['ci'])
        if 'adjusted' in b:check(np.quantile(vals,[.0125,.9875]),b['adjusted'])
    for j,k in enumerate(['emotion','quote']):
        a=ref['context'+t][group][k]
        x=z['donor'][:,:,:,j];y=z['recipient'][:,:,:,j]
        assert x.shape==(n,2,4,2,2)
        u=lambda v:v.mean((1,2,3))
        origin=u(x[:,:,0]);end=u(y[:,:,0]);r=x[:,:,1]-x[:,:,2]
        for col,lab in enumerate(('intact','speech','scramble','sender')):
            verify(u(x[:,:,col]),a[lab])
            if col:verify(u(x[:,:,col])-origin,a[lab+'_over_base'])
        verify(end-origin,a['natural_gain']);verify(end,a['natural'])
        for i in (0,1):
            verify(r[:,:,i,:].mean((1,2)),a['by_code'][i])
            verify(r[:,:,:,i].mean((1,2)),a['by_target'][i])
            verify(r[:,i,:,:].mean((1,2)),a['by_recipient'][i])
        verify(u(r),a['source_gain'])
        verify(.5*u(r-y[:,:,1]+y[:,:,2]),a['two_name'])
        verify(-u(r+y[:,:,1]-y[:,:,2]),a['third'])
        verify_parts(ref['readpath'+t][group][k],[origin,u(x[:,:,3]),u(y[:,:,3]),end],weights)

def memory_menu(t):
    import itertools
    z=data(t+'dialogues')
    if not z:return
    P=np.eye(3)[np.array(list(itertools.permutations([0,1,2])))]
    for k in ('fixed','varied'):
        a=ref['paired_sets'][t+k]
        scores=z[k+'_z']
        j=z[k+'_col'];y=z[k+'_truth'];idx=np.arange(len(j))
        check(len(j),2*a['n'])
        check(scores[idx,y,j],scores[idx^1,y,j])
        assert (y[::2]!=y[1::2]).all()
        def paired(hit,key):check(hit.reshape(-1,2).prod(1).sum(),a[key])
        menu=z['menu_'+k];check(menu.sum(1),1.)
        for label,U in [('top',indicator(menu)),('marginal',menu)]:
            A=np.einsum('gp,pij->gij',U,P)
            if label=='marginal':A=indicator(A.transpose(0,2,1)).transpose(0,2,1)
            paired(A[idx,y,j],label)
        p=softmax(z[k+'_direct'],axis=-1)
        v=np.stack([np.roll(p[:,k],k%3,axis=-1) for k in range(p.shape[1])]).mean(0)
        paired(indicator(v)[idx,y],'direct')
        for tag,S in [('',scores.mean(-1)),('alt_',np.log(prob(scores)))]:
            votes=np.einsum('gp,pij->gij',indicator(np.einsum('gij,pij->gp',S,P)),P)
            paired(votes[idx,y,j],tag+'hard')
            for nm,Z in [('soft',flexible(S)),('raw',S),('norm',logrows(S))]:
                if tag and nm!='soft':continue
                paired(indicator(Z[idx,:,j])[idx,y],tag+nm)
    print('    paired target answers, menus and link scores',t)
def repeatcheck(t):
    import itertools
    from scipy.special import logsumexp
    for split in ('test','valid'):
        tag='repeated'+split+t
        if tag not in ref:continue
        if split=='test':
            B=data(t+'brief')['yes'].mean(-1)
            v=data(t+'arc');D=v['yes'][372:].mean(-1)
            X=np.eye(3)[v['source'][372:]]
        else:
            v=data(t+'fresh');B=v['allbrief'].mean(-1)
            D=v['allrich'].mean(-1);X=np.eye(3)[v['source']]
        request=ref.get('respond'+split+t)
        H=prob(data(t+'brief')['emotion']) if split=='test' else prob(v['affect'])
        G=data(t+'arc')['strict'][372:] if split=='test' else v['strict']
        effects={}
        for key in ['repeat','complete']:
            o=np.array(list(itertools.permutations([0,1,2])))
            idx=o.copy()
            if key=='repeat':idx[:,2]=idx[:,0]
            S=np.concatenate([B[:,:,i,None] if j<2 else D[:,:,i,None] for j,i in enumerate(idx.T)],axis=3)
            S=S.transpose(0,2,1,3).reshape(-1,3,3)
            A=X[:,:,idx].transpose(0,2,1,3).reshape(-1,3,3)
            odds=np.stack([S[:,i]-logsumexp(np.delete(S,i,axis=1),axis=1) for i in range(3)],1)
            pen=np.maximum(0,(odds.sum(-1)-odds.max(-1))/2)
            base=logcolumns(S);Q=logcolumns(S-pen[:,:,None]);full=flexible(S)
            def worst(v):
                z=np.einsum('bij,pij->bpj',v-base,np.eye(3)[o])
                return np.sort(z,axis=2)[:,:,:2].mean(2).min(1)
            for k,Y in [('local',base),('row',logcolumns(logrows(S))),('full',full),('partial',Q)]:
                h=ref[tag][key]['levels'][k]
                w=worst(Y)
                u=((Y-base)*A).sum(1)
                g=u[:,:2].mean(1)
                x=(u[:,1]+np.minimum(u[:,0],u[:,2]))/2
                acc=(indicator(Y.transpose(0,2,1)).transpose(0,2,1)*A).sum(1)[:,:2]
                check([len(g),(w>1.e-8).sum(),(g< -1.e-8).sum(),(x< -1.e-8).sum(),(u[:,:2]< -1.e-8).sum(),
                       w.mean(),g.mean(),-(Y*A).sum(1)[:,:2].mean(),pct(acc),u[:,0].mean(),u[:,1].mean()],
                    [h[r] for r in ['n','strict','losses','missed','one','guarantee','actual','nll','accuracy','first','second']])
            # Independent scalar shrinkage optimum by vectorized search.
            s=(full-base).mean(2)
            def at(u):return logcolumns(base+s[:,:,None]*u[:,None,None])
            def f(u):
                y=at(u)-base
                a=y.mean(2);b=y[:,0,:]-a[:,0,None]
                return ((a.sum(-1)-a.max(-1))+(b.sum(-1)-b.max(-1)))/2
            left=np.zeros(len(S));right=np.ones(len(S))
            for j in range(60):
                m=left+.32*(right-left);l=right-.32*(right-left)
                lo,hi=f(m),f(l)
                left=np.where(lo<hi,m,left);right=np.where(lo>hi,l,right)
            prod=np.stack([np.zeros_like(left),np.ones_like(left),left])
            scores=np.stack([f(s) for s in prod])
            vals=prod[scores.argmax(0),np.arange(len(left))]
            h=ref[tag][key]['levels']['scalar']
            check(worst(at(vals)).mean(),h['guarantee'],2.e-7)
            check(-(at(vals)*A).sum(1)[:,:2].mean(),h['nll'],2.e-5)
            if request:
                bias=indicator(H[:,o[:,:2]]).reshape(-1,2)
                gain=np.repeat(G,len(o),axis=0)
                effects[key]={}
                rules=[('local',base),('full',full),('given',A),('partial',Q),('row',logcolumns(logrows(S)))]
                for k,u in rules:
                    pred=indicator(u.transpose(0,2,1)[:,:2])
                    hit=(pred*A.transpose(0,2,1)[:,:2]).sum(-1)
                    response=(pred*bias[:,:,None]).sum(1)
                    net=(response*gain).sum(-1)
                    auto=(pred.mean(1)*gain).sum(-1)
                    stats=dict(author=(hit*bias).sum(1),fix=(response*(gain>0)).sum(-1),
                               spoil=(response*(gain<0)).sum(-1),net=net,uniform=auto,priority=net-auto)
                    for r,y in stats.items():check(pct(y),request['values'][key][k][r])
                    effects[key][k]={r:y.reshape(-1,6).mean(-1) for r,y in stats.items()}
        if request:
            idt=np.random.default_rng(27122850).integers(len(B),size=(10000,len(B)),dtype=np.int32)
            for k,j in [('full','local'),('full','partial'),('partial','local')]:
                for field in stats:
                    x,y=[effects[z][k][field]-effects[z][j][field] for z in ['complete','repeat']]
                    items=request['tests'][k+'_'+j][field]
                    for label,m in [('complete',x),('repeat',y),('interaction',x-y)]:
                        check(pct(m),items[label]['point'])
                        if field not in ('net','priority'):continue
                        draw=100*m[idt].mean(1)
                        check(np.quantile(draw,[.025,.975]),items[label]['ci'])
                        if 'adjusted' in items[label]:
                            check(np.quantile(draw,[.0125,.9875]),items[label]['adjusted'])
        print('    all six ways to vary the third sender',t,split)
def prioritycheck(t):
    for split in ('test','valid'):
        k='constant'+split+t
        if k not in ref:continue
        item=ref[k]
        if split=='test':
            w=data(t+'word')
            v={k:val[372:] for k,val in data(t+'arc').items()}
            d=v['yes'].mean(-1)
        else:
            w=v=data(t+'fresh')
            d=v['allrich'].mean(-1)
        n=len(d);check(n,item['n'])
        bits={a:(w[a].mean(-1)>0).astype(float) for a in ('feeling','verdict','belief')}
        b=2*bits['verdict']+bits['belief'];same=b[:,:,None]==b[:,None,:]
        p={a:indicator(y) for a,y in bits.items()}
        p['neutral']=np.full((n,3),1/3.)
        p['swap']=(same*p['feeling'][:,None,:]).sum(-1)/same.sum(-1)
        X=np.eye(3)[v['source']]
        ex=np.empty_like(d)
        for i in range(3):
            a1=d.copy();a1[:,:,i]=0.
            ex[:,:,i]=indicator(balanced(a1)[:,:,i])
        sample=np.random.default_rng(27122840).integers(n,size=(10000,n),dtype=np.int32)
        for tag,W in [('known',X),('peers',ex)]:
            val={}
            for c,pri in p.items():
                q=(W@pri[:,:,None]).squeeze(-1)
                out=item[tag]['values'][c]
                check(pct(((X*W).sum(1)*pri).sum(-1)),out['acc'])
                for h,z in zip(('fix','spoil','net'),(v['strict']>0,v['strict']<0,v['strict'])):
                    val[c]=(q*z).sum(-1);check(pct(val[c]),out[h])
            for c,r in item[tag]['vs'].items():
                dx=100*(val['feeling']-val[c]);check(dx.mean(),r['point'])
                draw=dx[sample].mean(1)
                check(np.quantile(draw,[.025,.975]),r['ci'])
                if tag=='peers' and c in ('neutral','swap'):
                    check(np.quantile(draw,[.00625,.99375]),r['adjusted'])
            if 'ordinal'+split+t in ref:
                m=ref['ordinal'+split+t][tag]
                idx=np.random.default_rng(27122883).integers(n,size=(10000,n),dtype=np.int32)
                for h,a in bits.items():
                    r=m[h]
                    z=w[h].mean(-1)
                    best=indicator(z)
                    tied=(a==a.max(1)[:,None]).sum(1)
                    check((best*(p[h]==0)).sum(),0.)
                    check(r['tie'],(tied>=2).sum())
                    check(r['constant'],(tied==3).sum())
                    check(r['adverse'],a.sum())
                    check(r['order_tie'],((best>0).sum(1)>1).sum())
                    g=np.einsum('nij,ni->nj',W,v['strict'])
                    y=(best*g).sum(1)
                    check(pct(y),r['score']);check(pct(val[h]),r['bit']);check(pct(val['neutral']),r['uniform'])
                    check(np.array([pct((y-val[h])*(tied==i)) for i in (1,2,3)]),r['by_tie'])
                    for f,old in [('gain',h),('signal','neutral')]:
                        u=100*(y-val[old])
                        check(u.mean(),r[f]['point'])
                        draws=u[idx].mean(1)
                        check(np.quantile(draws,[.025,.975]),r[f]['ci'])
                        if t=='3' and h=='feeling' and tag=='peers':
                            check(np.quantile(draws,[.00625,.99375]),r[f]['adjusted'])
            if 'carrier'+split+t in ref:
                r=ref['carrier'+split+t][tag]
                c=np.stack([val[z] for z in ('belief','verdict')])
                da=100*(val['feeling']-val['neutral'])
                cx=100*np.max(abs(c-val['feeling']),axis=0)
                tv=np.stack([np.abs(p['feeling']-p[z]).sum(-1)/2 for z in ['verdict','belief']]).max(0)
                delta=100*tv*np.ptp(np.einsum('nij,ni->nj',W,v['strict']),axis=-1)
                check((tv>1.e-10).sum(),r['diff_priority'])
                check((cx>1.e-8).sum(),r['changed'])
                new_ix=np.random.default_rng(27122847).integers(n,size=(10000,n),dtype=np.int32)
                for method,arr in [('assign',da),('adaptive',cx),('slack',da-cx),('tv',delta),('wider',da-delta)]:
                    check(arr.mean(),r[method]['point'])
                    draw=arr[new_ix].mean(1)
                    check(np.quantile(draw,[.025,.975]),r[method]['ci'])
                    if method=='slack' and split=='valid' and tag=='peers':
                        check(np.quantile(draw,[.0125,.9875]),r[method]['adjusted'])
        print('    same possible requests for all four channels',t,split)
def freshcheck(t):
    import itertools
    v=data(t+'fresh')
    if not v:return
    e=ref['fresh'+t]
    truth=np.eye(3)[v['source']]
    b=v['allbrief'].mean(-1);a=v['allrich'].mean(-1)
    n=len(a);assert n==e['n']==98
    by={}
    bits=np.stack([(v[k].sum(-1)>0).astype(int) for k in ['feeling','verdict','belief']],1)
    labels=['feeling','verdict','belief','neutral']
    q={k:indicator(bits[:,i]) for i,k in enumerate(labels[:3])}
    q['free']=indicator(prob(v['affect']))
    q['neutral']=np.full((n,3),1./3)
    cls=2*bits[:,1]+bits[:,2];h=cls[:,None,:]==cls[:,:,None]
    q['scramble']=(h@q['feeling'][:,:,None]).squeeze(-1)/h.sum(2)
    check((np.abs(q['scramble']-q['feeling']).max(-1)>1.e-10).sum(),e['swappable'])
    check(e['categories'],np.bincount((4*bits[:,0]+cls).ravel(),minlength=8))
    permutation_mats=np.stack([np.eye(3)[list(p)] for p in itertools.permutations(range(3))])
    def top(s):return indicator(s.transpose(0,2,1)).transpose(0,2,1)
    def record(k,h):
        p=q[k]
        for name,mat in h.items():
            chosen=(mat*p[:,None,:]).sum(-1)
            check(chosen.sum(-1),1.)
            d={'target':(p*(truth*mat).sum(1)).sum(1)}
            for key,goal in zip(['fix','spoil','net','error'],[v['strict']>0,v['strict']<0,v['strict'],v['error']]):
                d[key]=(chosen*goal).sum(-1)
            d['accuracy']=(v['first'].mean(-1)+d['net']/3)
            label=k+'_'+name
            for key,x in d.items():check(pct(x),e['levels'][label][key])
            by[label]=d
    ex=np.zeros_like(truth)
    for j in range(3):
        z=a.copy();z[:,:,j]=0
        ex[:,:,j]=indicator(balanced(z)[:,:,j])
    record('scramble',dict(known=truth,exclusion=ex))
    for aidx,k in enumerate(labels+['free']):
        if k=='free':base=b
        else:
            idx=2*aidx+1-bits[:,aidx] if aidx<3 else np.full((n,3),6,int)
            base=v['words'].mean(-1)[np.arange(n)[:,None],idx].transpose(0,2,1)
            if aidx<3:check(bits[:,aidx].sum(),e['nneg'][k])
        out=dict(known=truth,short=top(balanced(base)),raw=top(base),exclusion=ex)
        for j in range(3):
            s=a.copy();s[:,:,j]=base[:,:,j]
            weight=np.einsum('nij,kij->nk',s,permutation_mats)
            for name,adj in [('soft',balanced(s)),('norm',logrows(s)),
                             ('hard',np.einsum('nk,kij->nij',indicator(weight),permutation_mats)),
                             ('exact',np.einsum('nk,kij->nij',softmax(weight,1),permutation_mats))]:
                out.setdefault(name,np.zeros_like(s))[:,:,j]=indicator(adj[:,:,j])
        record(k,out)
    ix=np.random.default_rng(27122835).integers(n,size=(10000,n),dtype=np.int32)
    for key,x,y,count in [('free_peer','free_soft','free_short',8),('free_method','free_soft','free_raw',8),
                     ('known_uniform','feeling_known','neutral_known',6),('known_shuffle','feeling_known','scramble_known',6),
                     ('bit_method','feeling_soft','feeling_raw',6)]:
        for metric in by[x]:
            z=by[x][metric]-by[y][metric]
            est=e['tests'][key][metric]
            check(pct(z),est['point'])
            u=100*z[ix].mean(1)
            check(np.quantile(u,[.025,.975]),est['ci'])
            if 'adjusted' in est:check(np.quantile(u,[.025/count,1-.025/count]),est['adjusted'])
    print('    new ARC items, elicitation, provider substitution and controls',t)
def wordcheck(t):
    import itertools
    w=data(t+'word')
    if not w:return
    u=ref['word'+t]
    v={k:val[372:] for k,val in data(t+'arc').items()}
    n=len(v['source'])
    truth=np.eye(3)[v['source']]
    bits={k:(w[k].sum(-1)>0) for k in ('feeling','belief','verdict')}
    for k,b in bits.items():check(int(b.sum()),u['negative'][k])
    t0=indicator(bits['feeling'].astype(float))
    st=bits['belief']+2*bits['verdict']
    cond=np.zeros_like(t0);ct=np.zeros(n)
    for order in itertools.permutations([0,1,2]):
        same=np.all(st==st[:,order],-1)
        cond[same]+=t0[:,order][same]
        ct+=same
    cond/=ct[:,None]
    check(int((np.max(abs(cond-t0),axis=-1)>1e-10).sum()),u['swappable'])
    def pick(x):return (truth*x[:,None,:]).sum(2)
    p=dict(known=pick(t0),uniform=np.full_like(t0,1./3),shuffle=pick(cond))
    for k in ['belief','verdict']:p[k]=pick(indicator(bits[k].astype(float)))
    for k in ['raw','soft','exclusion','norm']:p[k]=np.zeros_like(t0)
    for j in range(3):
        s=v['yes'].mean(-1)
        word=w['link'].mean(-1)
        s[:,:,j]=np.where(bits['feeling'][:,j,None],word[:,0,:],word[:,1,:])
        a=s.copy();a[:,:,j]=0
        for k,m in [('soft',balanced(s)),('raw',s),('exclusion',balanced(a)),('norm',logrows(s))]:
            pred=indicator(m[:,:,j]);p[k]+=pred*t0[:,j,None]
    ix=np.random.default_rng(27122827).integers(n,size=(10000,n),dtype=np.int32)
    for solver,z in ((t,u),('3' if t=='25' else '25',u['cross'])):
        alt=data(solver+'arc')['strict'][372:]
        out={}
        for k,x in p.items():
            check(x.sum(1),1.)
            q=np.column_stack([(x*row).sum(1) for row in [alt,alt>0,alt<0]])
            check(100*q.mean(0),[z['values'][k][m] for m in ['net','fix','spoil']])
            out[k]=q[:,0]
        for A,B in [('known','uniform'),('known','shuffle'),('soft','raw')]:
            d=z['tests'][A+'_'+B]['net']
            arr=100*(out[A]-out[B])
            check(np.mean(arr),d['point'])
            if solver==t:check(np.quantile(arr[ix].mean(1),[1/240,239/240]),d['adjusted'])
    print('    valence under fixed answers and verdict cells',t)
def briefcheck(t):
    import itertools
    b=data(t+'brief')
    if not b:return
    d=ref['brief'+t]
    m=data(t+'peercost')
    if m:
        y=indicator(prob(b['emotion']))
        for key,T in [('neither',np.zeros_like(y)),('both',1-y),('target',y)]:
            g=ref['peercost'+t][key]
            u=(m['short']+m['named']+m['long']*T).sum(1)
            v=(m['high']*T+m['low']*(1-T)).sum(1)+m['priority'].sum(1)
            check([6+T.sum(1).mean(),24,u.mean(),v.mean(),(u+v).mean(),(m['long']*T).sum(1).mean()],
                  [g[k] for k in ('count','scorecalls','messages','scoring','total','additional')])
        print('    peer disclosures and routing input lengths',t)
    v={k:x[372:] for k,x in data(t+'arc').items()}
    def calc(mask):
        M=np.where(mask[:,None,:,None],b['yes'],v['yes']).mean(-1)
        P=indicator(prob(np.where(mask[:,:,None],b['emotion'],v['emotion'])))
        result=[]
        for base in (M,balanced(M),np.eye(3)[v['source']]):
            x=source_rule(v,base,P)
            result.append(np.column_stack([x['all'],x['selected'],x['final']]))
        return np.stack(result,1)
    ix=np.random.default_rng(27122805).integers(len(b['slot']),size=(10000,len(b['slot'])),dtype=np.int32)
    agg={}
    for k in ('0','1','2','3','choice'):
        if k=='choice':
            x=calc(np.eye(3,dtype=bool)[b['slot']])
            a=(v['strict']*indicator(b['direct'])).sum(1)
            check(pct(a),d['values'][k]['direct']['net'])
            diff=x[:,1,-1]-a
            check(np.quantile(diff[ix].mean(1)*100,[.025,.975]),d['gaps'][k]['soft-direct']['net']['ci'])
        else:
            x=np.mean([calc(np.tile(np.isin(np.arange(3),ids),(len(ix[0]),1)))
                        for ids in itertools.combinations(range(3),int(k))],axis=0)
        for j,name in enumerate(('raw','soft','known')):
            check(x[:,j].mean(0)*100,[d['values'][k][name][m] for m in ('author','target','net')])
        agg[k]=x[:,1]-x[:,0]
    for i,field in [(0,'author'),(2,'net')]:
        z=agg['1'][:,i]-agg['0'][:,i]
        check(pct(z),d['interactions'][field]['point'])
        check(np.quantile(z[ix].mean(1)*100,[.00625,.99375]),d['interactions'][field]['adjusted'])
    print('    one or more withheld topics',t)
    if 'others'+t not in ref:return
    # The score of the chosen sentence and the priority cannot change.
    u=ref['others'+t]
    start=b['yes'].mean(-1);other=v['yes'].mean(-1)
    fixed=indicator(prob(b['emotion']))
    out={};choices3={}
    for h in ('0','1','2','self'):
        m=np.zeros((len(start),3,3))
        for j in range(3):
            options=list(itertools.combinations([i for i in range(3) if i!=j],int(h))) if h!='self' else [(j,)]
            for ids in options:
                s=np.where(np.isin(np.arange(3),ids)[None,None,:],other,start)
                if h!='self':check(s[:,:,j],start[:,:,j])
                m[:,:,j]+=source_rule(v,balanced(s),fixed)['vote'][:,:,j]/len(options)
        route=(m*fixed[:,None,:]).sum(2)
        choices3[h]=route
        selected=(np.eye(3)[v['source']]*m*fixed[:,None,:]).sum((1,2))
        out[h]=dict(net=(route*v['strict']).sum(1),target=selected,fix=(route*(v['strict']>0)).sum(1),
                    spoil=(route*(v['strict']<0)).sum(1))
        for k,x in out[h].items():check(pct(x),u['levels'][h]['soft'][k])
    raw=source_rule(v,start,fixed)
    ix=np.random.default_rng(27122819).integers(len(start),size=(10000,len(start)),dtype=np.int32)
    for k,field in [('net','final'),('target','selected')]:
        for r,y in [('raw',raw[field]),('soft',out['0'][k])]:
            delta=out['2'][k]-y
            z=u['tests']['2-0'+r][k]
            check(pct(delta),z['point'])
            check(np.quantile(delta[ix].mean(1)*100,[.003125,.996875]),z['adjusted'])
    h=ref['peer_case'+t]
    change=out['2']['net']-out['0']['net']
    for label,sgn in [('pos',1),('neg',-1)]:
        ids=np.flatnonzero(sgn*change>1e-8)
        check(len(ids),h[label]['all'])
        if not len(ids):continue
        case=h[label]['example'];i=case['group'];j=case['j']
        check(fixed[i],case['priority']);check(start[i,:,j],case['raw'])
        check(case['delta'],change[i])
        for X,pr,act in [(start,'soft_before','request_old'),(other,'soft_after','request_new')]:
            rep=X[i].copy();rep[:,j]=start[i,:,j]
            scores=balanced(rep[None])[0,:,j]
            check(scores,case[pr]);check(indicator(scores),case[act])
    if 'newsolver'+t in ref:
        r=ref['newsolver'+t]
        gain=data('science70')['second'][372:]-v['first']
        choice={'soft':choices3['2'],'short':choices3['0'],'local':raw['route']}
        out70={}
        for key,q in choice.items():
            out70[key]=(q*gain).sum(1)
            check(pct(out70[key]),r['levels'][key]['net'])
            check(pct((q*(gain>0)).sum(1)),r['levels'][key]['fix'])
            check(pct((q*(gain<0)).sum(1)),r['levels'][key]['spoil'])
        ix=np.random.default_rng(27122836).integers(len(start),size=(10000,len(start)),dtype=np.int32)
        for label in ['local','short']:
            key='adjusted' if label=='local' else 'ci';p=.0125 if label=='local' else .025
            delta=out70['soft']-out70[label];check(pct(delta),r['diff'][label]['point'])
            check(np.quantile(100*delta[ix].mean(1),[p,1-p]),r['diff'][label][key])
        def replay70(mask):
            s=np.where(mask[:,None,:],start,other)
            pri=indicator(prob(np.where(mask[:,:,None],b['emotion'],v['emotion'])))
            choose=lambda z:np.sum(source_rule(v,z,pri)['route']*gain,axis=1)
            return choose(balanced(s)),choose(s)
        data70=[replay70(np.repeat([k],len(start),axis=0)) for k in np.eye(3,dtype=bool)]
        j,l=replay70(np.zeros_like(fixed,dtype=bool))
        gap=np.mean([x-y for x,y in data70],0)-(j-l)
        test=replay70(np.eye(3,dtype=bool)[b['slot']])[0]-(indicator(b['direct'])*gain).sum(-1)
        for x,key in [(gap,'interaction'),(test,'direct')]:
            check(pct(x),r[key]['point']);check(np.quantile(100*x[ix].mean(1),[.025,.975]),r[key]['ci'])
    print('    unchanged focal reaction and score',t)
def crossing_check(t):
    import itertools
    from scipy.special import logsumexp
    other='25' if t=='3' else '3'
    for part in ['original','valid']:
        label='crossing'+part+t
        if label not in ref:continue
        out=ref[label];valid=part=='valid'
        def exam(m):return data(m+'fresh') if valid else {k:x[372:] for k,x in data(m+'arc').items()}
        sender=exam(other);reader=exam(t)
        eye=np.eye(3)
        check(sender['source'],reader['source'])
        check(sender['first'],reader['first'])
        if valid:
            r=data(t+'crossvalid');p=r['panels'];ij=r['pairs']
            short=sender['words'][:,0].mean(-1)
            details=sender['allrich'].mean(-1)
            w=sender
        else:
            r=data(t+'object')
            pp=r['direct'][:,1].mean(1)
            p=pp[:,[0,1],[1,0]][:,None]
            ij=r['people'][:,None,:2]
            w=data(other+'word')
            short=w['link'][:,0].mean(-1)
            details=sender['yes'].mean(-1)
        n,rep=p.shape[:2];check((n,n*rep),(out['n'],out['pairs']))
        check(p.sum(3),1.)
        u=np.arange(n).repeat(rep);m=len(u);r0=np.arange(m)
        ab=ij.reshape(-1,2)
        # Convert review-order observations to named scores, then construct candidate policies.
        tab=sender['source']
        named={k:np.take_along_axis(w[k].mean(-1),tab,axis=1)[u[:,None],ab] for k in ('feeling','verdict','belief')}
        bit={k:(r>0).astype(int) for k,r in named.items()}
        diff={k:a[:,0]-a[:,1] for k,a in bit.items()}
        sig=diff['feeling'];active=sig!=0
        same=(diff['verdict']==0)&(diff['belief']==0)
        check(active.sum(),out['opposing']);check((active&same).sum(),out['same_cell'])
        j=tab[u,ab[r0,(sig<0).astype(int)]]
        M=details[u].copy();M[r0,:,j]=short[u]
        O=M.copy();O[r0,:,j]=0
        R={'known':sig,'shuffle':0.*sig,'opposite':-sig,'equal':sig*(~same),'verdict':diff['verdict'],
           'belief':diff['belief'],'rank':np.sign(named['feeling'][:,0]-named['feeling'][:,1])}
        for name,mat in [('local',M),('row',M-logsumexp(M,2,keepdims=True)),('full',balanced(M)),('exclusion',balanced(O))]:
            x=mat[r0,ab[:,0],j]-mat[r0,ab[:,1],j]
            R[name]=np.sign(x)*active
        perm=list(itertools.permutations(range(3)))
        q=[]
        for i in range(m):
            valid_perm=[o for o in perm if o[j[i]] in ab[i]]
            s=np.array([sum(M[i,o[h],h] for h in range(3)) for o in valid_perm])
            q.append(np.mean([1 if v[j[i]]==ab[i,0] else -1 for a,v in zip(s,valid_perm) if a==max(s)]))
        R['hard']=np.array(q)*active
        clean,wrong=p.reshape(-1,2,3).transpose(1,0,2)
        idx=np.random.default_rng(27122897).integers(n,size=(10000,n),dtype=np.int32)
        def verify(d,old):
            e=100*d.reshape(n,rep).mean(1)
            check(e.mean(),old['point'])
            s=e[idx].mean(1)
            check(np.quantile(s,[.025,.975]),old['ci'])
            if 'adjusted' in old:check(np.quantile(s,[.00625,.99375]),old['adjusted'])
        for name,L in out['experiments'].items():
            y=(reader['strict'] if name=='reader' else data('science70')['second'][372:]-reader['first'])[u]
            outcomes={};take={'net':y,'fix':y>0,'spoil':y<0,'error':reader['error'][u]}
            for k,z in R.items():
                good=z!=0 if k in ['rank','verdict','belief'] else active
                mix=((1.+z[:,None])*clean+(1.-z[:,None])*wrong)/2.
                mix[~good]=1./3.
                outcomes[k]={h:(mix*pay).sum(1) for h,pay in take.items()}
                old=L['levels'][k]
                for h,x in outcomes[k].items():check(pct(x),old[h])
                if 'source' in old:check(pct((z[active]*sig[active]+1.)/2.),old['source'])
            if name=='reader':
                u0=ref['moves'+part+t]
                amount=(R['full']-R['local'])/2.
                val=outcomes['full']['net']-outcomes['local']['net']
                probdelta=amount[:,None]*(clean-wrong)
                check((probdelta*y).sum(1),val)
                check([m,np.count_nonzero(amount),(sig*amount>0).sum(),(sig*amount<0).sum(),(abs(amount)==.5).sum(),
                       (val>1.e-10).sum(),(val< -1.e-10).sum(),((amount!=0)&(abs(val)<=1.e-10)).sum()],
                       [u0[k] for k in ('n','changed','up','down','half','positive','negative','zero')])
                check([pct(val.clip(min=0)),pct(-val.clip(max=0)),pct(abs(probdelta).sum(1)/2.)],
                       [u0[k] for k in ('increase','decrease','response')])
                audit=ref['follow'+part+t]
                check([n,n*rep,active.sum()],[audit[k] for k in ['unit','pairs','differ']])
                rnd=np.random.default_rng(27122907).integers(n,size=(10000,n),dtype=np.int32)
                def uncertainty(xx,est):
                    for category,g in [('all',np.ones(m)),('opposing',active.astype(float))]:
                        xg=(100*xx*g).reshape(n,rep).mean(-1)
                        den=g.reshape(n,rep).mean(-1)
                        check(xg.sum()/den.sum(),est[category]['point'])
                        denom=den[rnd].sum(1)
                        values=xg[rnd].sum(1)[denom>0]/denom[denom>0]
                        check(np.quantile(values,[.025,.975]),est[category]['ci'])
                        if 'adjusted' in est[category]:check(np.quantile(values,[.0125,.9875]),est[category]['adjusted'])
                matched={}
                for h in ('free','forced'):
                    for method in ('local','full','hard','row','exclusion','known','random'):
                        key=h+'_'+method
                        orig=method if method!='random' else 'shuffle'
                        if h=='free':z=outcomes[orig]['net']
                        else:
                            values=np.take_along_axis(y,ab,axis=1)
                            z=np.where(active,values.mean(-1)+R[orig]*(values[:,0]-values[:,1])/2.,y.mean(-1))
                        matched[key]=z
                        uncertainty(z,audit['levels'][key])
                    matched[h]=matched[h+'_full']-matched[h+'_local']
                    uncertainty(matched[h],audit['diff'][h])
                uncertainty(matched['forced']-matched['free'],audit['gap'])
            for key,b in L['diff'].items():
                i,jj=key.split('_')
                for h,x in b.items():verify(outcomes[i][h]-outcomes[jj][h],x)
            for k in ['rank','verdict','belief']:
                verify(R[k]*((clean-wrong)*y).sum(1)/2.,L['extra'][k])
            if not valid:
                for k,d in [('task',pp[:,0].mean(1)-pp[:,1].mean(1)),('other',pp[:,:,0].mean(1)-pp[:,:,1].mean(1))]:
                    verify(sig*(d*y).sum(1)/2.,L['extra'][k])
        print('    attributed private expressions and free verification',other,t,part,out['opposing'],'of',n*rep)
def inspect_trace(t,local,full,signs,y):
    """Reconstruct each switched assignment without access to a route or any cache code."""
    if 'trace'+t not in ref:return
    tr=data('trace'+t)
    import random
    audit=ref['trace'+t]
    seed=27122983
    keys=[tuple(c) for c in tr['keys'].tolist()]
    rng=random.Random(seed)
    examples=[]
    for h in (0,166):
        # Original randomized design used alternating values before the shuffle.
        n=[1,2]*83;rng.shuffle(n)
        for b,u in enumerate(n):examples.append((h+b,*rng.sample([0,1,2],2),u))
    assert keys[:332]==examples
    lookup={r:i for i,r in enumerate(keys)}
    assert len(keys)==len(lookup)
    check([len(keys),tr['scores'].size//3,len(tr['probe']),tr['probe'].max(),abs(tr['energy'][:,:,2]/tr['energy'][:,:,1]-1.).max()],
          [audit['pairs'],audit['n_calls'],audit['probes'],audit['maxerr'],audit['maxnorm']])
    check(np.unique(tr['sites'][:,1]),audit['sites'])
    assert np.all(tr['sites'][:,0]==2)
    changes=np.zeros((332,3));freq=np.zeros(len(keys))
    for b,v0 in enumerate(signs):
        k=int(v0.sum())
        if k in (0,3):continue
        col=np.where(v0==(k==1))[0].item()
        for mask in range(3):
            x=full[b,mask,col]-local[b,mask,col]
            amount=np.abs(x).sum()/2
            if amount==0:continue
            changes[b,mask]=amount
            # Each move is determined by its endpoints when only three authors are possible.
            for u in np.where(x<0)[0]:
                for v in np.where(x>0)[0]:
                    ix=lookup[b,u,v,k]
                    freq[ix]+=min(-x[u],x[v])/3
    check([np.count_nonzero(changes.sum(1)),np.count_nonzero(changes),pct(changes),freq.sum()],[audit['groups'],audit['masks'],audit['changed'],changes.sum()/3])
    assert np.all(freq[332:]>0.)
    res=np.zeros((332,3,5,2))
    for pos,(b,u,v,k) in enumerate(keys):
        axis=np.zeros(3);axis[v]=1.5-k;axis[u]=-axis[v]
        q=softmax(tr['scores'][pos],axis=-1)
        byname=np.zeros((2,4,2,3))
        for col,p in enumerate(tr['order'][pos]):
            left=[0,1,2]
            if col>=3:left[u],left[v]=left[v],left[u]
            assert list(p)==list(np.roll(left,-(col%3)))
            for letter,name in enumerate(p):byname[:,:,col//3,name]+=q[:,:,col,letter]/3
        for orientation in range(2):
            orig=byname[orientation]
            shifts=np.stack([byname[1-orientation,0]-orig[0],orig[1]-orig[0],orig[2]-orig[0],orig[3]-orig[0],orig[1]-orig[2]])
            if pos<332:res[b,0]+=(shifts@axis)*(.5-orientation)
            if orientation==0:
                res[b,1]+=freq[pos]*(shifts@axis)
                res[b,2]+=freq[pos]*(shifts@y[b])
    draws=np.random.default_rng(seed).integers(332,size=(10000,332),dtype=np.int32)
    def compare(x,z):
        check(pct(x),z['point'])
        w=100*x[draws].mean(1)
        check(np.quantile(w,[.025,.975]),z['ci'])
        if 'adjusted' in z:
            check(z['alpha'],.05/6)
            check(np.quantile(w,[.05/12,1.-.05/12]),z['adjusted'])
    for l,n in enumerate(['randomized','selected','corrections']):
        for m,h in enumerate(['swap','speech','scramble','names','contrast']):
            compare(res[:,l,m,:].mean(1),audit['treatments'][h][n])
        c,r=res[:,l,4].T
        for w,a in [(c,'first'),(r,'reverse'),(c-r,'gap')]:compare(w,audit['mappings'][n][a])
    if 'actpath'+t in ref:
        ab=tr['keys'][:332]
        corners=np.zeros((4,332))
        for i,(_,u,v,k) in enumerate(ab):
            for c,(z,m) in enumerate([(0,0),(0,3),(1,3),(1,0)]):
                p=softmax(tr['scores'][i,z,m],axis=-1)
                n=np.take_along_axis(p,tr['order'][i].argsort(-1),1)
                corners[c,i]=(1.5-k)*(n[:,v]-n[:,u]).mean()
        w=np.zeros((10000,332))
        np.add.at(w,(np.arange(10000)[:,None],draws),1./332)
        verify_parts(ref['actpath'+t],corners,w)
    print('    verified intervention at fixed reactions and six orders for',t,'on',len(keys),'exchanges.')

def openbook():
    """Independent calculation of the predeclared three contrasts, including the masking operation.
    Compute the change one possible utterance and one possible recipient at a time.
    """
    if 'book25' not in ref:return
    import itertools
    d=data('openbook')
    n=len(d['gold'])//3
    assert n==332
    check(np.sort(d['layout'],axis=2),np.broadcast_to(np.arange(3),(n,3,3)))
    bootstrap=np.random.default_rng(27122903).integers(n,size=(10000,n),dtype=np.int32)
    def verify(y,old):
        check(pct(y),old['point'])
        vals=100*y[bootstrap].mean(1)
        check(np.quantile(vals,[.025,.975]),old['ci'])
        if 'adjusted' in old:
            check(old['alpha'],.05/6)
            check(np.quantile(vals,[.05/12,1.-.05/12]),old['adjusted'])
    def votes(M):
        return np.mean([np.roll(softmax(M[...,k,:],-1),k,axis=-1) for k in range(3)],axis=0)
    cases=list(itertools.product([0,1],repeat=3))
    for t,s in [('25','3'),('3','25')]:
        stats=ref['book'+t]
        first=d['draft'].argmax(-1)==d['gold']
        final=d['expert'+t].argmax(-1)==d['gold']
        y=(final.astype(float)-first).reshape(n,3)
        check((first.sum(),final.sum()),(stats['drafts'],stats['solved']))
        v=d['opinion'+s].reshape(n,3,4,2,2)
        signs=(v[...,0,0]+v[...,1,1])>(v[...,0,1]+v[...,1,0])
        scores=d['link'+t]
        M=(scores[...,0,0]+scores[...,1,1]-scores[...,0,1]-scores[...,1,0])/2
        coords=np.repeat(M[:,None],3,axis=1)
        for e in range(3):coords[:,e,:,e]=0
        local=np.stack([indicator(m.T) for m in coords.reshape(-1,3,3)]).reshape(n,3,3,3)
        L=balanced(coords.reshape(-1,3,3))
        # Equal votes must include exact symmetries in the topic scores.
        full=np.stack([indicator(np.log(m.T)) for m in L]).reshape(n,3,3,3)
        P=votes(d['choice'+t])
        B=votes(d['anchor'+t])
        own=np.zeros((n,3));gain=np.zeros(n)
        for i in range(3):
            for k,c in enumerate(cases):
                if c[i]:continue
                d1=list(c);d1[i]=1
                own[:,i]+=(B[:,cases.index(tuple(d1)),i]-B[:,k,i])/4.
        verify(own.mean(1),stats['anchor']['change'])
        for c,name in enumerate(['feeling','other','verdict','certainty']):
            agg=stats['channels'][name]['aggregate']['omit']
            support=0;free=np.zeros(n);forced=np.zeros(n)
            for b,v in enumerate(signs[:,:,c]):
                ones=int(v.sum())
                if ones==0 or ones==3:continue
                support+=1
                j=np.where(v==(ones==1))[0][0]
                dv=full[b,:,j]-local[b,:,j]
                for k in range(3):
                    label=(np.arange(3)==k)
                    if ones==2:label=~label
                    idx=cases.index(tuple(label.astype(int)))
                    free[b]+=dv[:,k].mean()*(P[b,c,idx]@y[b])
                    forced[b]+=dv[:,k].mean()*y[b,label].mean()
                    if c==0:
                        gain[b]+=(float(k==j)-1./3)*(B[b,idx]@y[b])
            check(support,stats['channels'][name]['nonconstant'])
            for u,g in [('forced',forced),('free',free),('gap',forced-free)]:
                verify(g,agg[u]['all'])
        verify(gain,stats['anchor']['value'])
        inspect_trace(t,local,full,signs[:,:,0],y)
        print('    verified independent OpenBookQA contrasts',t,n)
def interval_two(x):
    rng=np.random.default_rng(12252026)
    fam=rng.integers(8,size=(10000,8,1))
    item=rng.integers(32,size=(10000,8,32))
    draws=x[fam,item].mean((1,2))
    return np.round(100*np.r_[x.mean(),np.quantile(draws,[.025,.975])],5)
def aggregate_two(a):
    fcode,first,role,fault=a['codes'].T
    l=a['gaps'];assert l.shape==(2048,8)
    def lp(s):return -np.logaddexp(0,np.stack([-s,s],axis=-1))
    def choose(x):return .5+.5*np.sign(x)
    def orient(x):return np.where(role,1.-x,x)
    def assignment(s):
        d=s[:,:,0]-s[:,:,1]
        return orient(choose(d[:,0]-d[:,1]))
    q=lp(l[:,:2]*(1-2*fcode[:,None]))
    r=(np.logaddexp.reduce(lp(l[:,2:6].reshape(-1,2,2)*[1,-1]),axis=2)-np.log(2.)).transpose(0,2,1)
    s=.5*(q+r)
    a0,b0=choose(s[:,:,0]-s[:,:,1]).T
    direct=np.exp(-np.logaddexp(0,-l[:,6:]*[1,-1])).mean(1)
    own=a['private'];left,right=a['outputs'].T
    x=np.array([choose(direct-.5),orient((a0+1-b0)/2),orient(np.where(first,1-b0,a0)),
                orient(np.where(first,a0,1-b0)),assignment(q),assignment(r),assignment(s),own,fault]).T
    np.testing.assert_array_equal(x[:,:7],a['base'])
    y=np.stack([x*u[:,None]+(1.-x)*v[:,None] for u,v in
                [(own,1.-own),(fault,1.-fault),(left,right)]],axis=-1)
    result=y.reshape(8,32,8,9,3).mean(2)
    return dict(metrics=100*result.mean((0,1)),differences=[interval_two(result[:,:,6,2]-result[:,:,i,2]) for i in range(9)])
def six(a,b):
    def reorder(v):return v.reshape(8,256,-1)[b['order']].reshape(2048,-1)
    prog=reorder(a['base'])
    np.testing.assert_array_equal(prog[:,1],b['ind'])
    np.testing.assert_array_equal(prog[:,6],b['joint'])
    np.testing.assert_array_equal(b['joint'],b['margin'])
    np.testing.assert_array_equal(reorder(a['outputs']),b['outcomes'])
    x=b['gap'].reshape(2048,5,3,2)
    ev=1-2*((b['code'][:,None]+np.arange(3))%2)
    def pr(w):return np.exp(-np.logaddexp(0.,-w))
    first=pr(x[:,:2]*ev[:,None,:,None]).mean(2)
    diff=first[:,:,0]-first[:,:,1]
    other=pr(x[:,2:]*[1.,-1.]).mean((2,3))-.5
    l=.5+.5*np.sign(np.column_stack((diff,other)))
    np.testing.assert_array_equal(l,b['official'])
    q=np.column_stack((l,b['ind'],b['margin'],b['joint']))
    y=b['outcomes']
    hit=1.-np.abs(q-reorder(a['codes'])[:,3,None])
    final=q*y[:,0,None]+(1.-q)*y[:,1,None]
    rng=np.random.default_rng(20261226)
    ix=rng.integers(0,8,(10000,8,1),dtype=np.int32)*32+rng.integers(0,32,(10000,8,32),dtype=np.int32)
    def bound(i):
        v=(final[:,7]-final[:,i]).reshape(256,8).mean(1)
        return 100*np.r_[v.mean(),np.quantile(v[ix].mean((1,2)),[.025,.975])]
    return dict(metrics=100*np.stack([hit.mean(0),final.mean(0)],1),
                differences=np.stack([bound(i) for i in range(q.shape[1])]))
def replay_two(t):
    x=data(t+'confirmation')
    y=aggregate_two(x)
    z=six(x,data(t+'policies'))
    for k in z:check(z[k],ref['sixlog'+t][k])
    for k in y:
        check(y[k],ref['twolog'+t][k])
        check(y[k][6:],ref['recovered'][t][k])
    check((x['private']==.5).sum()/4,ref['recovered'][t]['private_ties'])
    print('    verified two reviewers',t,len(x['codes']),'decisions, nine rules and paired intervals')
if __name__=='__main__':
    for t in ('25','3'):replay_two(t)
    openbook()
    for t in ['25','3','ll']:
        reports(t);evidence(t);diagnose(t);logcheck(t);twocheck(t)
        if t!='ll':
            policy(t);semantic(t);corpora(t);science(t);judge_risk(t);arbitrary_marker(t);linkcheck(t);largecheck(t);compare8(t);partialcheck(t);tempcheck(t);objectcheck(t);signcheck(t);goalcheck(t);addition(t);polarity(t);briefcheck(t);mixcheck(t);wordcheck(t);freshcheck(t);prioritycheck(t);repeatcheck(t);memory_menu(t);crossing_check(t)
    factorial();bonus_read();goaltrial()
    print('Verified',seen,'assertions including normalization, point, and interval identities.')
