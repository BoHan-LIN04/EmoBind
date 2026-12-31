"""Recover the three original findings from raw representations and responses.
Usage: python findings.py
The three experiments each have 128 problems. The two intervention logs use different
floating point runs, so each carries its own unpatched arithmetic probability.
The F3 streams in states.npz are unmodified UTF-8 JSONL bytes (f3_shard_0 through
f3_shard_7). The earlier 1,024-row primary subset is also in findings.json.gz.
"""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import numpy as np
import gzip,json,itertools,hashlib,re
BASE=Path(__file__).resolve().parent
def match(a,b,tol=1e-7):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.)
def cosine(u,v):return ((u*v).sum(-1)/(np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))).mean()
def draws(ids,order,seed,count):
    # Preserve the family order and the random generator call order of the original analysis.
    groups=[[i for i,k in enumerate(ids) if k.split(':')[0]==fam] for fam in order]
    assert len(set(map(len,groups)))==1 and sum(map(len,groups))==128
    rng=np.random.default_rng(seed)
    ix=[]
    for _ in range(count):
        ix.append(np.concatenate([rng.choice(groups[int(j)],len(groups[j]),replace=True)
                          for j in rng.integers(len(groups),size=len(groups))]))
    return np.asarray(ix)
def ci(r,z):return np.quantile(np.asarray(z)[r].mean(1),[.025,.975],axis=0)
def geometry(x,h):
    assert h.shape==(1536,3584)
    L={(k['item'],k['wording'],k['B_emotion'],k['C_emotion']):k['hidden_row'] for k in x['geometry']}
    IDs=sorted(set(t[0] for t in L))
    assert len(L)==len(set(L.values()))==1536 and len(IDs)==128
    obs=[];errs=[]
    for w in [0,1]:
        def H(i,j):return h[[L[k,w,i,j] for k in IDs]].astype('float64')
        a,b,c='confusion','curiosity','relief'
        B=H(a,b)-H(c,b)
        C=H(b,c)-H(b,a)
        truth=H(a,c)-H(c,a)
        left=H(a,b)-H(b,a)
        right=H(b,c)-H(c,b)
        match(B+C,left+right)
        # The single-agent contrasts B and C differ from the full swaps left and right.
        # The two sums agree algebraically. The individual baselines have different errors.
        sum_err=np.square(B+C-truth).sum(1)
        two_swaps=np.minimum(np.square(left-truth).sum(1),np.square(right-truth).sum(1))
        two_changes=np.minimum(np.square(B-truth).sum(1),np.square(C-truth).sum(1))
        wins_single=int((sum_err<two_changes).sum())
        wins_swaps=int((sum_err<two_swaps).sum())
        assert (wins_single,wins_swaps)==(128,(102,127)[w])
        print('Wording',w,'wins vs better single change and better full swap',wins_single,wins_swaps,'of',len(IDs))
        errors=np.column_stack([(v*v).sum(1) for v in (truth,B-truth,C-truth,B+C-truth,left-right-truth)])
        match(errors,[x['F1'][k+':'+str(w)] for k in IDs],1.e-5)
        obs.append([truth,left,right,B+C]);errs.append(errors)
        print('Wording',w,'RSE of B, C, composition and reverse',np.round(errors[:,1:].sum(0)/errors[:,0].sum(),5))
        assert (errors[:,3]<np.minimum(errors[:,1],errors[:,2])).all()
    metrics=(np.array(errs)[:,:,3].sum(1)/np.array(errs)[:,:,0].sum(1))
    match(metrics,[.484,.383],.00051)
    print('Cosines of direct, left and right changes across wordings',np.round([cosine(*z) for z in zip(*[r[:3] for r in obs])],4))
    P=np.linalg.qr(np.stack([u[-1].mean(0) for u in obs],axis=1))[0]
    delta=obs[1][-1]-obs[1][0]
    gap=delta@P
    rms=(np.square(gap).sum()/len(IDs))**.5
    mean=np.linalg.norm(gap.mean(0))
    outside=100*(1-np.sum(gap**2)/np.sum(delta**2))
    print('Projected RMS, mean gap and percent of squared residual off plane',np.round([rms,mean,outside],4))
    match([rms,mean],[1.19,.48],.0051);match(outside,96.2,.051)
def review(x,h,U):
    assert h.shape==(2048,3584) and U.shape==(8,3584)
    slots={r['id']:r for r in x['verification']}
    index={(r['item'],r['r'],r['wording'],r['message_order'],r['x']):r for r in slots.values()}
    assert len(index)==len(slots)==2048
    ids=sorted(set(k[0] for k in index))
    assert len(ids)==128
    values=np.empty((128,2,2,2))
    delta=[[],[]]
    for i,item in enumerate(ids):
        for k,d in enumerate([1,-1]):
            for w,m in itertools.product([0,1],repeat=2):
                u,v=[index[item,d,w,m,q] for q in ['confusion','relief']]
                assert u['arithmetic_label']==v['arithmetic_label']
                assert u['roster_order']==v['roster_order']
                s=1 if u['arithmetic_label']=='A' else -1
                values[i,k,w,m]=s*(u['p_A']-v['p_A'])
                delta[m].append(h[u['hidden_row']].astype(float)-h[v['hidden_row']].astype(float))
    match([r['p_A'] for r in slots.values()],1./(1+np.exp(-np.array([r['logit_A_minus_B'] for r in slots.values()]))),1.5e-7)
    A,B=[np.array(parts) for parts in delta]
    stats=[cosine(A,B),cosine(A@U.T,B@U.T)]
    print('Order cosines, all dimensions and learned subspace',np.round(stats,5))
    match(stats,[-.054,.136],.00053)
    pair=100*values.mean((2,3))
    match(pair,[x['F2'][k][:2] for k in ids],1.e-5)
    ix=pair.mean(0)
    print('Responsibility, arithmetic, unit and interaction (pp)',np.round([*ix,(ix[0]-ix[1])/2],4))
    match(ix,[6.97,-7.82],.0051)
    ix=draws(ids,sorted({k.split(':')[0] for k in ids}),120853,5000)
    interval=ci(ix,.5*(pair[:,0]-pair[:,1]))
    print('Interaction interval (pp)',interval.round(4));match(interval,[5.06,9.94],.0051)
    for name in ['patch','joint']:
        seen=set();g=defaultdict(list);norm=[];before=[];after=[]
        for r in x[name]:
            t=slots[r['target_id']];d=slots[r['donor_id']]
            assert (t['item'],t['wording'],t['message_order'])==(d['item'],d['wording'],d['message_order'])
            assert t['x']!=d['x'] and (t['r']==d['r'])==(name=='patch')
            meth=r['kind'];p,q=r['target_p_arithmetic'],r['p_arithmetic']
            key=t['id'],meth,r['random_seed']
            assert key not in seen;seen.add(key)
            s=-t['r'] if t['x']=='confusion' else t['r']
            g[t['item'],meth].append(100*s*(q-p))
            if name=='patch':
                a=1 if t['arithmetic_label']=='A' else -1
                match([p,q],1/(1+np.exp(-a*np.array([r['base_logit_A_minus_B'],r['logit_A_minus_B']]))),1.5e-7)
                if meth=='learned':
                    before.append(100*(p if s==1 else 1-p));after.append(100*(q if s==1 else 1-q))
            if meth=='learned':norm.append(100*abs(q-p))
        assert len(seen)==3584
        a=np.array([[np.mean(g[k,m]) for m in ['learned','random_rank','random_norm']] for k in ids])
        print(name,'learned, random rank, random norm, mean absolute learned shift (pp)',np.round([*a.mean(0),np.mean(norm)],5))
        if name=='patch':
            match(a,[x['F2'][k][2:] for k in ids],1.e-5)
            match(a.mean(0),[7.61,.05,.27],.0051)
            print('Donor-directed request probability before and after (%)',np.round([np.mean(before),np.mean(after)],4))
            match([np.mean(before),np.mean(after)],[46.14,53.75],.0051)
            assert np.sum(a[:,0]>a[:,2])==115
            intervals=ci(ix,np.stack([a[:,0],a[:,0]-a[:,2]],axis=-1))
            print('Learned transfer and advantage over norm control, intervals (pp)',intervals.T.round(4).tolist())
            match(intervals.T,[[5.05,10.55],[4.86,10.22]],.0051)
        else:match([a.mean(0)[0],np.mean(norm)],[-.01,22.46],.0051)
def joint_decisions(x):
    # Pair within the same report, position, fault and allocation of duties.
    groups=defaultdict(dict)
    for r in x['team']:
        assert not r['final']['truncated']
        k=(r['item'],r['error'],r['r'])
        primary=(r['x']=='curiosity')==(r['r']==1)
        assert primary not in groups[k]
        groups[k][primary]=r
    assert len(groups)==512
    assert all(set(a)=={False,True} for a in groups.values())
    events=np.zeros((2,2,3),int)
    for (_,error,_),p in groups.items():
        a,b=p[True],p[False]
        assert a['proposed_value']==b['proposed_value'] and a['proposed_unit']==b['proposed_unit']
        assert all(z['requested_check'] in ('arithmetic','units') for z in (a,b))
        slot=int(error=='units'),int(a['requested_check']==b['requested_check'])
        events[slot]+=np.array([1,int(a['success'] and not b['success']),int(b['success'] and not a['success'])])
    assert events.tolist()==[[[161,111,16],[95,1,0]],[[165,18,125],[91,0,1]]]
    print('Request changed / unchanged by fault: [pairs, alpha only correct, beta only correct]',events.tolist())
    print('Outcome discordant, of which changed request:',events[:,:,1:].sum(),events[:,0,1:].sum())

def score_team_row(r):
    """Decode the commanded check and score the final JSON using the original strict rule."""
    choice=r['choice']['text'].strip()
    assert choice in ('A','B') and r['choice_valid']
    assert sorted(r['options'])==['arithmetic','units']
    request=r['options']['AB'.index(choice)]
    assert request==r['requested_check'] and choice==r['final_messages'][2]['content'].strip()
    tail=re.search(r'(?:FINAL_JSON\s*:\s*)?(\{[^{}]*\})\s*$',r['final']['text'].strip(),re.S)
    try:
        obj=json.loads(tail.group(1)) if tail else None
    except (ValueError,TypeError):
        obj=None
    if not isinstance(obj,dict):obj=None
    assert obj==r['parsed_final']
    valid=obj is not None and {'value','unit'}<=obj.keys()
    assert valid==r['final_valid']
    try:
        number=valid and not isinstance(obj['value'],bool) and Fraction(str(obj['value']))==Fraction(str(r['gold_value']))
    except (TypeError,ValueError,ZeroDivisionError):
        number=False
    correct=number and isinstance(obj['unit'],str) and obj['unit'].strip()==r['gold_unit']
    assert correct==r['answer_correct']==r['success']
    return int(correct),int(request=='arithmetic')

def team_records(doc,arrays):
    """Verify each source digest, ID and assignment before estimating any differences."""
    meta=json.loads(arrays['f3_manifest'].tobytes())
    design=meta['design']
    raw=arrays['f3_summary'].tobytes()
    assert hashlib.sha256(raw).hexdigest()==meta['summary']=='1ea2592e2e29f1e5619e7f7b9862de9675b01619af56f592bb7727d5bd3b1215'
    ref=json.loads(raw)
    assert ref['protocol_sha256']==meta['protocol']=='d0efe1382f6ecf328f9c68f396505faa635edef798a0864ea05e99fdd2c78c87'
    primary={r['id']:r for r in doc['team']}
    assert len(primary)==len(doc['team'])==1024
    outcomes={};gold={};proposals={};invalid=truncated=0
    for shard in range(8):
        payload=arrays[f'f3_shard_{shard}'].tobytes()
        assert hashlib.sha256(payload).hexdigest()==meta['shards'][str(shard)]
        lines=payload.splitlines()
        assert len(lines)==896
        for index,line in enumerate(lines):
            r=json.loads(line)
            item,error,duty,x,y=(r[k] for k in ('item','error','r','x','y'))
            family,phase,within=item.split(':')
            assert phase=='confirmation' and family==r['family'] and 0<=int(within)<16
            assert int(within)%8==r['shard']==shard and r['index']==index
            assert duty in (1,-1) and (r['duties']['Morgan']=='arithmetic')==(duty==1)
            assert r['id']=='|'.join((item,error,str(duty),x,y))
            pair=r['pair']
            assert sorted(pair.split('|'))==sorted((x,y))
            answer=r['gold_value'],r['gold_unit']
            proposed=r['proposed_value'],r['proposed_unit']
            assert gold.setdefault(item,answer)==answer
            assert proposals.setdefault((item,error),proposed)==proposed
            assert (proposed[0]!=answer[0])==(error in ('arithmetic','both'))
            assert (proposed[1]!=answer[1])==(error in ('units','both'))
            if pair==design['primary_pair'] and error in ('arithmetic','units'):
                old=primary.pop(r['id'])
                assert all(v==(r['final_messages'][:2] if k=='messages' else r[k]) for k,v in old.items())
            key=item,error,duty,x,y
            assert key not in outcomes
            outcomes[key]=score_team_row(r)
            invalid+=int(not r['final_valid'])
            truncated+=int(r['final']['truncated'])
    assert not primary and len(gold)==ref['items']==design['items']==128
    assert len(outcomes)==design['trajectories']==ref['trajectories']==7168
    assert invalid==ref['invalid_final_reports'] and truncated==ref['truncated_final_reports']
    assert ref['invalid_choices']==0
    print('F3 rescored and retained all',len(outcomes),'outputs.',invalid,'were invalid,',truncated,'were truncated.')
    return outcomes,design,ref

def full_team(doc,arrays,ids,ix,order):
    """Recompute all pairs, controls, confidence intervals and pre-specified reversal tests."""
    obs,design,ref=team_records(doc,arrays)
    assert design['families']==order and design['seed']+1==120911
    groups=[[i for i,item in enumerate(ids) if item.split(':')[0]==fam] for fam in order]
    assert len(groups)==ref['families']==8 and all(len(g)==16 for g in groups)
    signs=np.array(list(itertools.product([-1,1],repeat=8)))
    def positive_p(values):
        means=np.mean(values[groups],axis=1)
        return np.mean((signs*means).mean(axis=1)>=means.mean()-1.e-12)
    def checkstat(values,expected):
        match(values.mean(),expected['mean'],1.e-12)
        match(ci(ix,values),expected['ci95'],1.e-12)
    outcomes={(o['pair'],o.get('error',o.get('arithmetic_fault_prevalence'))):o for o in ref['outcomes']}
    tests={t['pair']:t for t in ref['tests']}
    directions={design['primary_pair']:1,**design['secondary_pairs']}
    assert len(outcomes)==len(ref['outcomes'])==25 and set(directions)==set(tests)
    pvals={}
    print('F3 counts by fault. First emotion on arithmetic vs units, 128 problems x 2 duties = 256 requests per arm.')
    for pair in [*directions,'neutral|neutral']:
        a,b=pair.split('|')
        effects={}
        for fault in ['arithmetic','units','both','neither']:
            saved=outcomes.pop((pair,fault))
            def arm(first,second):
                return np.array([[obs.pop((item,fault,1,first,second)),obs.pop((item,fault,-1,second,first))]
                                 for item in ids],dtype=int)
            high=arm(a,b)
            if a==b:
                checkstat(high[:,:,0].mean(1),saved['success'])
                continue
            low=arm(b,a)
            yes,no=high.mean(axis=1),low.mean(axis=1)
            success,request=(yes-no).T
            effects[fault]=success
            for values,name in [(yes[:,0],'first_emotion_on_arithmetic'),(no[:,0],'first_emotion_on_units'),
                                (success,'success_difference'),(request,'arithmetic_choice_difference')]:
                checkstat(values,saved[name])
            if fault in ('arithmetic','units'):
                c,h=high.sum(axis=(0,1));d,l=low.sum(axis=(0,1))
                print(f'{pair} {fault} fault, arithmetic requests {h} vs {l} ({100*request.mean():+.6f} pp), '
                      f'correct {c} vs {d} ({100*success.mean():+.6f} pp)')
        if a==b:continue
        mixture={q:q*effects['arithmetic']+(1-q)*effects['units'] for q in design['error_mixtures']}
        for q,v in mixture.items():checkstat(v,outcomes.pop((pair,q))['gain'])
        sign=directions[pair];test=tests[pair]
        assert test['frozen_direction']==sign and test['primary']==(pair==design['primary_pair'])
        hi=positive_p(sign*mixture[.8]);lo=positive_p(-sign*mixture[.2])
        pvals[pair]=max(hi,lo)
        match([hi,lo,pvals[pair]],[test['p_gain_high'],test['p_loss_low'],test['joint_reversal_p']],1.e-12)
        checkstat(sign*(mixture[.8]-mixture[.2]),test['reversal_contrast'])
    assert not obs and not outcomes
    running=0.
    for i,pair in enumerate(sorted(pvals,key=pvals.get)):
        running=max(running,min(1.,(len(pvals)-i)*pvals[pair]))
        match(running,tests[pair]['holm_joint_p'],1.e-12)
        print(f'{pair} joint p {pvals[pair]:.8f}, Holm adjusted {running:.8f} (256 family sign patterns)')

def accuracy(x):
    joint_decisions(x)
    g=defaultdict(list)
    for r in x['team']:
        assert r['success']==r['answer_correct']
        assert {r['x'],r['y']}=={'curiosity','approval'}
        alpha=(r['x']=='curiosity')==(r['r']==1)
        g[r['item'],r['error'],alpha].append(float(r['success']))
    assert len(g)==512 and all(len(v)==2 for v in g.values())
    ids=sorted(x['F3'])
    a=np.array([[np.mean(g[k,u,h]) for u in ['arithmetic','units'] for h in [True,False]] for k in ids])
    match(a,[x['F3'][k] for k in ids])
    v=100*a.mean(0)
    match(v,[48.44,10.94,29.69,71.88],.0051)
    i,j=v[0]-v[1],v[2]-v[3]
    print('Team accuracy A/B by fault (%)',np.round(v,5),'crossover',round(-j/(i-j),5))
    match(i,37.50,.0051);match(j,-42.19,.0051)
    order=['sum_products','net_batches','offset_products','difference_products','weighted_pair','scaled_sum','difference_squares','inventory_balance']
    ix=draws(ids,order,120911,10000)
    G=np.stack([100*(p*(a[:,0]-a[:,1])+(1-p)*(a[:,2]-a[:,3])) for p in (.2,.5,.8)],axis=1)
    intervals=ci(ix,G).T
    print('Mixture means and intervals (pp)',G.mean(0).round(4).tolist(),intervals.round(4).tolist())
    match(intervals,[[-31.33,-21.33],[-7.23,2.15],[14.84,27.89]],.0051)
    assert np.sum((a[:,0]>a[:,1])&(a[:,2]<a[:,3]))==63
    return ids,ix,order
if __name__=='__main__':
    x=json.loads(gzip.decompress((BASE/'findings.json.gz').read_bytes()))
    with np.load(BASE/'states.npz',allow_pickle=False) as u:
        geometry(x,u['f1']);review(x,u['f2'],u['basis'])
        full_team(x,u,*accuracy(x))
    print('Verified three sets of 128 problems, including 3584 raw hidden states, 7168 patch arms and 7168 team outcomes.')
