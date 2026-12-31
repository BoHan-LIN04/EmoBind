"""Offline replay of the controls on generated reviews, from literal calls to the arrays.
python contrasts.py
python contrasts.py --worker lexedit25 --phase request --row 0
python contrasts.py --worker signatures3 --phase edited --row 0
Rows index the expanded experimental design. Identical prompts share one entry.
"""
import json,gzip,argparse,hashlib,sys
from pathlib import Path
import numpy as np
from reports import decode
D=Path(__file__).resolve().parent
def hashed(z):return hashlib.sha256(json.dumps(z,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def raw(worker,k):
    row=worker['phases'][k];choices=worker['alphabet'][k]
    for h,p,y,n in row['calls']:
        assert h==hashed(p) and len(y)==len(n)==len(p)
        assert all(len(v)==len(choices) for v in y) and min(n)>0
    m=np.array([r[2] for r in row['calls']],dtype=float)
    assert np.isfinite(m).all()
    assert sorted(set(row['indices']))==list(range(len(m)))
    return m[row['indices']]
def prior(x):
    m=x.reshape(-1,2,2)
    return np.stack([m[:,0,0]-m[:,0,1],m[:,1,1]-m[:,1,0]],axis=1)
def realign(x):
    m=x.reshape(-1,3,3)
    u=np.stack([np.roll(m[:,r],r,axis=1) for r in range(3)],1)
    a=u-u.mean(2,keepdims=True)
    z=np.exp(a-a.max(2,keepdims=True))
    return a,(z/z.sum(-1,keepdims=True)).mean(1)
def compare(u,z):
    np.testing.assert_allclose(u,z,atol=1.e-10,rtol=0.)
def verify(file):
    cases=json.loads(gzip.decompress((D/'reports.json.gz').read_bytes()))
    A=np.load(D/'scores.npz',allow_pickle=False)
    seen=0
    for k,node in file.items():
        tag='25' if k.endswith('25') else ('3' if k.endswith('3') else 'll')
        if k.startswith('increments'):
            result={m:np.full((384,3),-1) for m in ('hundred','round','free')}
            for i,f,g,o,nums,p,cap,t,y in node:
                assert p[-1]['content']==cases['header'] and cap>0 and t>0
                assert ('the sum of %s and %s.'%tuple(nums)) in p[1]['content']
                assert str(sum(nums)) in p[1]['content']
                pred=decode(cases['header']+y)
                for h in g:
                    v=i*3+h;e=cases['cases'][v];j=cases['names'].index(e['names'][f])
                    assert result[o][v,j]==-1
                    result[o][v,j]=-2 if pred is None else float(pred==e['gold'])
            for m,a in result.items():compare(a,A[tag+'addition__'+m])
            seen+=len(node);continue
        ans={m:raw(node,m) for m in node['phases']}
        seen+=sum(len(b) for r in node['phases'].values() for _,b,_,_ in r['calls'])
        index=node['order']
        def test(m,u):
            true=A[tag+m]
            compare(u.reshape(true.shape),true)
        if k.startswith('payread'):
            _,b=realign(ans['audit'])
            a=A['blindform__forecast']
            compare(b.reshape(a.shape),a)
        elif k.startswith('goaltrial'):
            test('goals__choice',realign(ans['ask'])[1])
            test('goals__logits',ans['ask'])
            for name in ('pair','form','selected'):test('goals__'+name,np.array(index[name]))
        elif k.startswith('payoff'):
            test('pay__direct',realign(ans['ask'])[1]);test('pay__feel',prior(ans['read']))
            test('pay__pair',np.array(index['pair']));test('pay__key',np.array(index['form']))
        elif k.startswith('lexedit'):
            eligible=np.array([len(z)>0 for z in index['pair']])
            test('switch__eligible',eligible)
            y=A[tag+'switch__choice'][eligible]
            compare(realign(ans['request'])[1].reshape(y.shape),y)
            sender=np.argsort(A[tag+'reports__source'],axis=1)
            expected=np.zeros((384,2,3))
            for i,jj in enumerate(index['pair']):
                if jj:expected[i]=np.eye(3)[sender[i,jj]]
            test('switch__owner',expected)
        elif k.startswith('lexnatural'):
            test('tone__yes',prior(ans['match']));test('tone__emotion',prior(ans['judge']))
        elif k.startswith('lexlink'):
            test('lexlink__yes',prior(ans['pair']));test('lexlink__emotion',prior(ans['rank']))
        elif k.startswith('signatures'):
            for m in ('edited','natural'):
                u,y=realign(ans[m])
                test('rotation__'+m,u)
                test('sign__'+m,y)
        elif k.startswith('lexjudge'):
            L=prior(ans['verify']).mean(1).reshape(-1,5)
            shift=np.array(index['kind'])=='switch'
            agree=(L[:,0]>0)&(L[:,1]<0)&(L[:,2]>0)
            implied=L[:,3]>0
            print('Adjectives',shift.sum(),'stable fact/advice/confidence',(agree&shift).sum(),
                  'inferred certainty shift',(implied&shift).sum())
        else:raise ValueError(k)
    print('Verified',seen,'control calls in',len(file),'experiments')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker')
    ap.add_argument('--phase')
    ap.add_argument('--row',type=int,default=0)
    args=ap.parse_args()
    file=json.loads(gzip.decompress((D/'contrasts.json.gz').read_bytes()))
    if not args.worker:verify(file)
    elif args.worker not in file:print('Available workers',sorted(file))
    elif args.worker.startswith('increments'):print(json.dumps(file[args.worker][args.row],indent=2))
    elif not args.phase:print('Phases',list(file[args.worker]['phases']))
    else:
        phase=file[args.worker]['phases'][args.phase]
        print(json.dumps(phase['calls'][phase['indices'][args.row]],indent=2))
