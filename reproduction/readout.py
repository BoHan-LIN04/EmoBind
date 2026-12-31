"""The paired linear contrasts for the original verification prompts and the follow-up.

Run python readout.py in the supplement. The letter study attaches both possible option
mappings to the identical problem. The signal under test is a difference of two activations
from exchanged reactions. No singleton classification result is reported.
"""
import os
for k in ['OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np,gzip,json
ROOT=Path(__file__).resolve().parent
def ck(x,y):np.testing.assert_allclose(x,y,atol=1.e-7,rtol=0.)
def test():
    original=json.load(gzip.open(ROOT/'findings.json.gz'))
    raw=np.load(ROOT/'states.npz',allow_pickle=False)
    metrics=json.loads((ROOT/'results.json').read_text())
    z=metrics['designation']
    items=original['verification']
    cmap={x['item']:1 if x['arithmetic_label']=='A' else -1 for x in items}
    ids=sorted(cmap)
    group=np.array([s.split(':')[0] for s in ids])
    code=np.array([cmap[i] for i in ids])
    ids4=np.array([e['hidden_row'] for e in sorted(items,key=lambda r:(r['item'],-r['r'],r['wording'],r['message_order'],r['x']))])
    rows=ids4.reshape(128,2,2,2,2)
    before=raw['f2'].astype(float)
    U=np.linalg.qr(raw['basis'].astype(float).T)[0]
    h=before[rows[...,0]]-before[rows[...,1]]
    sub=(h@U)@U.T
    ck(np.sum(sub*sub)/np.sum(h*h),z['fraction_inside'])
    contrasts=dict(person=np.ones((2,2)),duty=np.array([[1,1],[-1,-1]]),position=np.array([[1,-1],[1,-1]]))
    contrasts['interaction']=contrasts['position']*contrasts['duty']
    for name,H in [('all',h),('fitted',sub),('residual',h-sub)]:
        for task,m in contrasts.items():
            v=z[name][task]
            vec=(H*m[None,:,None,:,None]).mean((1,3))
            ck(400*np.square(vec).sum()/np.square(H).sum(),v['share']['point'])
            for lab,turn in [('same',1),('opposite',-1)]:
                mu=(group[:,None]!=group[None,:])&(code[:,None]==turn*code[None,:])
                train=np.einsum('ij,jwd->iwd',mu/mu.sum(1)[:,None],vec[:,::-1],optimize=True)
                dot=np.einsum('iwd,irwod->irwo',train,H)*m[None,:,None,:]
                ck(100*((dot>0)+.5*(dot==0)).mean(),v[lab]['correct']['point'])
                ck(100*(dot>0).all(-1).mean(),v[lab]['both']['point'])
        d=z[name]['duty']
        print(name,'duty percentage correct with same, then opposite option meanings',
              *(round(d[key]['correct']['point'],3) for key in ['same','opposite']))
    return ids4,U,group,contrasts,metrics
def patched(ids,U,group,contrasts,metrics):
    arrays=np.load(ROOT/'scores.npz',allow_pickle=False)
    if 'code__rows' not in arrays:return
    d=metrics['keysplit']
    ck(ids.reshape(-1,2),arrays['code__rows'])
    def tensor(name):
        return (arrays['code__'+name].astype('<u4')<<16).view('<f4').astype(float)
    pre=tensor('pre');post=tensor('post')
    assert post.shape==(1024,2,2,3584)
    # At one underlying scene, h[0] has confusion on Sloane and h[1] on Micah.
    # Codes A and B for arithmetic follow in the third dimension.
    common=post.mean(2)
    signed=(post[:,:,0]-post[:,:,1])*.5
    e=common[:,0]-common[:,1]
    o=signed[:,0]-signed[:,1]
    ck(e+o,post[:,0,0]-post[:,1,0]);ck(e-o,post[:,0,1]-post[:,1,1])
    for label,v,w in [('all',e,o),('sub',e@U,o@U),('rest',e-e@U@U.T,o-o@U@U.T)]:
        a,b=np.square(v).sum(),np.square(w).sum()
        ck(100*a/(a+b),d['geometry'][label]['even'])
    # Train on the other wording and all other templates. Evaluate both orientations.
    split=(group[:,None]!=group[None,:]).astype(float)
    split/=split.sum(1,keepdims=True)
    for label,train,test in [('before',pre[:,0]-pre[:,1],(pre[:,0]-pre[:,1])[:,None,:]),
                            ('all_even',e,post[:,0]-post[:,1]),('all_odd',o,(post[:,0]-post[:,1])*np.array([1,-1])[None,:,None])]:
        for t,M in contrasts.items():
            if t=='interaction':continue
            direction=(train.reshape(128,2,2,2,-1)*M[None,:,None,:,None]).mean((1,3))
            f=(split@direction.reshape(128,-1)).reshape(128,2,-1)[:,::-1]
            dot=np.einsum('iwd,irwokd->irwok',f,test.reshape(128,2,2,2,-1,3584))*M[None,:,None,:,None]
            obs=d['transfers'][label]['order' if t=='position' else t]
            ck(100*((dot>0)+.5*(dot==0)).mean(),obs['individual']['point'])
            ck(100*(dot>0).all(3).mean(),obs['both']['point'])
    labels=['clean','sub_even','sub_odd','sub_both','rest_even','rest_odd','rest_both',
          'all_even','all_odd','all_both','sub_other','random_even','random_odd','random_both','duplicate']
    logits=arrays['code__logits'].reshape(128,2,2,2,2,2,len(labels),2)
    ck(logits[...,0,:],logits[...,-1,:])
    prob_A=np.exp(-np.logaddexp(0.,logits[...,1]-logits[...,0]))
    sign=np.array([1.,-1.])
    direction=-sign[None,:,None,None,None,None,None]*sign[None,None,None,None,:,None,None]*sign[None,None,None,None,None,:,None]
    p=np.where(direction>0,prob_A,1.-prob_A)
    shifts=100*(p-p[...,:1]).mean((1,2,3,4,5))
    for j,label in enumerate(labels):ck(shifts[:,j].mean(),d['measured'][label]['point'])
    gen=np.random.default_rng(27122806)
    ix=(4*gen.integers(32,size=(10000,32,1))+gen.integers(4,size=(10000,32,4))).reshape(10000,128)
    for k in ['sub','rest','all','random']:
        a,b,y=[shifts[:,labels.index(k+'_'+t)] for t in ['even','odd','both']]
        u=(y+a-b)*.5;w=(y+b-a)*.5
        ck(u+w,y)
        for key,c in [('even',u),('odd',w)]:
            ck(c.mean(),d['credit'][k][key]['point'])
            ck(np.quantile(c[ix].mean(1),[.0125,.9875]),d['credit'][k][key]['adjusted'])
        print(k,'mean common, code-specific and total effects',np.round([u.mean(),w.mean(),y.mean()],4).tolist())
    print('Verified 4096 conditions with 15 intervention arms per condition.')

    if 'nolookup__logits' in arrays:
        independent(arrays,metrics['nocache'],U,e,group,ix)
def independent(arrays,d,U,e,group,ix):
    names=['base','repeat','common','specific','both','full_common','signs','role','reverse','role_proj','name','order','control','held','held_control']
    x=(arrays['nolookup__post'].astype('<u4')<<16).view('<f4').astype(float)
    logits=arrays['nolookup__logits']
    assert x.shape==(1024,2,2,3584) and logits.shape==(1024,2,2,15,2)
    assert np.array_equal(logits[...,0,:],logits[...,1,:])
    lengths=arrays['nolookup__length']
    assert len(np.unique(group))==32 and np.array_equal(np.unique(group,return_inverse=True)[1],np.repeat(np.arange(32),4))
    # Independently reconstruct the held-out role vector without using decisions.
    h=np.array([1.,-1.]);z=e.reshape(128,2,2,2,-1)
    bank=(z*h[None,:,None,None,None]).mean((1,3))
    fixed=bank[:64].mean(0)
    def cast(t):
        a=t.astype('<f4').view('<u4')
        u=a+32767+((a>>16)&1)
        return ((u>>16)<<16).view('<f4').astype(float)
    diff=[]
    for i in range(1024):
        p,r,w,o=np.unravel_index(i,(128,2,2,2))
        train=group!=group[p]
        y=x[i];delta=y[::-1]-y
        E=delta.mean(1,keepdims=True)
        D=-h[:,None,None]*h[r]*bank[train,1-w].mean(0)
        B=-h[:,None,None]*h[r]*fixed[1-w] if p>=64 else D*0
        signs=np.random.default_rng(27122841+i).integers(0,2,size=y.shape[-1],dtype=np.int8)*2-1
        for v,ind in [(D,7),(-D,8),(D*signs,12),(E,5),(B,13),(B*signs,14)]:
            sq=np.square(cast(y+v)-y).sum(-1)
            diff.append(abs(sq-lengths[i,...,ind]))
    assert np.max(diff)<1.e-5
    p=np.exp(-np.logaddexp(0,logits[...,1]-logits[...,0]))
    a=p.reshape(128,2,2,2,2,2,15)
    oriented=-h[None,:,None,None,None,None,None]*h[None,None,None,None,:,None,None]*h[None,None,None,None,None,:,None]
    delta=100.*oriented*(a-a[...,:1])
    per=delta.mean((1,2,3,4,5))
    t=d['changes']
    def agree(y,key,units=ix,adjusted=False):
        ck(y.mean(),t[key]['point'])
        ck(np.quantile(y[units].mean(1),[.025,.975]),t[key]['ci'])
        if adjusted:ck(np.quantile(y[units].mean(1),[.0125,.9875]),t[key]['adjusted'])
    for i,n in enumerate(names[:13]):agree(per[:,i],n)
    agree((per[:,4]+per[:,2]-per[:,3])/2,'common_credit',adjusted=True)
    agree((per[:,4]+per[:,3]-per[:,2])/2,'specific_credit',adjusted=True)
    agree(per[:,7]-per[:,12],'role_control')
    for i,n in enumerate(['roleA','roleB']):agree((delta[...,i,7]-delta[...,i,12]).mean((1,2,3,4)),n)
    rng=np.random.default_rng(27122806)
    sj=(4*rng.integers(16,size=(10000,16,1))+rng.integers(4,size=(10000,16,4))).reshape(10000,-1)
    agree(per[64:,13]-per[64:,14],'held_difference',sj)
    print('Verified all uncached intervention scores, independent split and realized transfer lengths.')
if __name__=='__main__':
    patched(*test())
    print('Verified original contrasts for both orders, assignments, wordings and responsibilities.')

def modal_replay(original,arrays):
    """Return all rates in percent and differences in percentage points."""
    rows=original['verification']
    assert len(rows)==2048
    ids=sorted(original['F2'])
    groups=sorted({i.split(':')[0] for i in ids})
    assert len(ids)==128 and len(groups)==32
    strata=[[k for k,i in enumerate(ids) if i.split(':')[0]==g] for g in groups]
    assert set(map(len,strata))=={4}
    rng=np.random.default_rng(120853)
    # Reproduce the exact nested bootstrap that yielded the archived 7.39 pp.
    ix=np.asarray([np.concatenate([rng.choice(strata[int(j)],4,replace=True)
           for j in rng.integers(32,size=32)]) for _ in range(5000)])
    wt=np.zeros((5000,128))
    np.add.at(wt,(np.arange(5000)[:,None],ix),1./128)
    def summary(h,counts=False):
        h=np.asarray(h,dtype=float)
        assert h.shape[0]==128 and np.isfinite(h).all()
        x=h.reshape(128,-1).mean(1)*100.
        g=dict(point=float(x.mean()),ci=np.quantile(wt@x,[.025,.975]).tolist())
        if counts:
            assert ((h==0)|(h==1)).all()
            g.update(count=int(np.sum(h)),n=int(h.size))
        return g
    def classify(aa,uu):
        # aa and uu are probabilities of the same decision, arithmetic.
        # The only difference here is which check belongs to the confused reviewer.
        assert aa.shape==uu.shape and (np.minimum(aa,uu)>=0).all() and (np.maximum(aa,uu)<=1).all()
        def side(q):return (q>.5+1.e-12).astype(int)-(q<.5-1.e-12).astype(int)
        a=side(aa);u=side(uu)
        plus=(a==1)&(u==-1);minus=(a==-1)&(u==1)
        same=(a==u)&(a!=0);tie=(a==0)|(u==0)
        assert (plus.astype(int)+minus+same+tie==1).all()
        return dict(positive=summary(plus,True),negative=summary(minus,True),
          same=summary(same,True),ties=summary(tie,True),noncrossing=summary(same|tie,True),
          changed=summary(plus|minus,True),net=summary(plus.astype(int)-minus),
          probability=summary(aa-uu),arithmetic=summary(aa),unit=summary(uu))
    def joint(q):
        # Figures are indexed by problem, r (B checks arithmetic first),
        # wording, message order, x (B confused first).
        assert q.shape==(128,2,2,2,2)
        ar=np.stack([q[:,0,:,:,0],q[:,1,:,:,1]],axis=1)
        un=np.stack([q[:,0,:,:,1],q[:,1,:,:,0]],axis=1)
        aa=ar.mean((2,3));uu=un.mean((2,3))
        pos=(aa>.5+1.e-12)&(uu<.5-1.e-12)
        neg=(aa<.5-1.e-12)&(uu>.5+1.e-12)
        both=pos.all(1)
        toward=(ar>.5+1.e-12)&(un<.5-1.e-12)
        away=(ar<.5-1.e-12)&(un>.5+1.e-12)
        hit=toward.any((1,2,3));rev=away.any((1,2,3))
        a=classify(aa.mean(1),uu.mean(1))
        bind=classify(ar,un)
        # At fixed identity expressing confusion, swap duties.
        duty=classify(ar,un[:,::-1])
        assert abs(a['probability']['point']-bind['probability']['point'])<1.e-10
        assert abs(a['probability']['point']-duty['probability']['point'])<1.e-10
        return dict(item=a,rolepair=classify(aa,uu),arithmeticB=classify(aa[:,0],uu[:,0]),
           unitsB=classify(aa[:,1],uu[:,1]),reaction_swap=bind,duty_swap=duty,
           both_positive=summary(both,True),both_negative=summary(neg.all(1),True),
           both_cross=summary((pos|neg).all(1),True),
           any_toward_only=summary(hit&~rev,True),any_away_only=summary(rev&~hit,True),
           both_directions=summary(hit&rev,True),never=summary(~hit&~rev,True))
    ordered=sorted(rows,key=lambda x:(x['item'],-x['r'],x['wording'],x['message_order'],x['x']))
    align=np.asarray([r['hidden_row'] for r in ordered])
    assert np.array_equal(align.reshape(-1,2),arrays['code__rows'])
    assert np.array_equal(np.sort(align),np.arange(2048))
    layout=(128,2,2,2,2)
    code=np.empty(layout,int);p=np.empty(layout)
    for i,r in enumerate(ordered):
        n,j,w,o,h=np.unravel_index(i,layout)
        assert (r['item'],r['r'],r['wording'],r['message_order'],r['x'])==(ids[n],1-2*j,w,o,('confusion','relief')[h])
        c=int(r['arithmetic_label']=='B')
        assert r['option_order']==c
        body=r['messages'][-1]['content']
        assert ('A: arithmetic' in body)==(c==0)
        assert ('Sloane: responsible for the arithmetic check.' in body)==(j==0)
        assert body.split('Reviewer messages:')[1].strip().startswith(('Sloane','Micah')[o])
        code[n,j,w,o,h]=c
        p[n,j,w,o,h]=(1.-r['p_A']) if c else r['p_A']
    mask=code[:,0,0,0,0]
    assert np.all(code==mask[:,None,None,None,None]) and mask.sum()==64
    sides=np.asarray([original['F2'][k][:2] for k in ids])
    np.testing.assert_allclose(100*(p[...,0]-p[...,1]).mean((2,3)),sides,atol=1.e-5,rtol=0)
    out=dict(original=joint(p),arithmetic_letter_counts=np.bincount(mask).tolist())
    estimate=out['original']['item']['probability']
    np.testing.assert_allclose([estimate['point'],*estimate['ci']],[7.39,5.06,9.94],atol=.0051,rtol=0)
    def binary(src,copy):
        logits=arrays[src+'__logits']
        assert logits.shape==(1024,2,2,15,2)
        assert np.array_equal(logits[...,0,:],logits[...,copy,:])
        base=logits[...,0,:]
        a=np.exp(-np.logaddexp(0.,base[...,1]-base[...,0]))
        a[...,1]=1-a[...,1]
        return a.reshape(*layout,2)
    full=binary('nolookup',1);cache=binary('code',-1)
    single=np.take_along_axis(full,code[...,None],axis=-1)[...,0]
    out.update(full=joint(full.mean(-1)),cache=joint(cache.mean(-1)),matched=joint(single),
               A=joint(full[...,0]),B=joint(full[...,1]))
    for mode in ['item','reaction_swap','duty_swap']:
        for k in ['full','cache','matched','A','B']:
            a=out[k][mode]
            assert a['changed']['count']+a['noncrossing']['count']==a['changed']['n']
            assert abs(a['net']['point']-a['positive']['point']+a['negative']['point'])<1.e-9
    return out

def modal_check(folder):
    import pathlib,json,gzip
    folder=pathlib.Path(folder)
    raw=json.load(gzip.open(folder/'findings.json.gz'))
    expected=json.loads((folder/'results.json').read_text())['modaltest']
    with np.load(folder/'scores.npz',allow_pickle=False) as a:got=modal_replay(raw,a)
    def audit(g,w):
        if isinstance(g,dict):
            assert set(g)==set(w)
            for key in g:audit(g[key],w[key])
        else:np.testing.assert_allclose(g,w,atol=1.e-9,rtol=0.)
    audit(got,expected)
    print('Verified all modal responses, duties, code reversals and intervals over 128 reports.')

if __name__=='__main__':modal_check(ROOT)
