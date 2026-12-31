"""Verify generated reports from raw prompts, raw logits and unparsed completions.

  python reports.py                             # offline check
  python reports.py --tag 25 --scene 0           # inspect first panel
  python reports.py --tag 3 --scene 5 --phase pairs --index 1
  python reports.py --tag 3 --scene 5 --phase pairs --index 1 --weights /local/model
  python reports.py --tag 3 --weights /local/model --check-weights

The optional model invocation is a single-prompt replication. It uses the same
parameters and precision, without the original batching or KV sharing. Numerical
variation can change close decisions or the subsequent greedy tokens. Logged
outputs, rather than a rerun, are used to audit the reported analyses.
"""
import argparse,json,gzip,re,hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
def decode(t):
    try:
        v=json.loads(re.findall(r'\{[^{}]*\}',t)[-1])
        if type(v['number']) not in (int,float) or not all(type(v[k]) is str for k in ['unit','period']):return None
        return [v['number'],v['unit'].strip(),v['period'].strip()]
    except (ValueError,KeyError,TypeError,IndexError):return None
def odds(logits):
    x=np.array(logits,float).reshape(-1,2,2)
    return np.stack((x[:,0,0]-x[:,0,1],x[:,1,1]-x[:,1,0]),axis=-1)
def votes(logits):
    x=np.array(logits,float)
    p=np.exp(x-x.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    return np.mean([np.roll(a,i%3) for i,a in enumerate(p)],0)
def verify(root,tag,a):
    v=root['runs'][tag];seen=set()
    test={k.split('__',1)[1]:a[k] for k in a if k.startswith(tag+'reports__')}
    assert len(root['cases'])==len(v['links'])==len(test['source'])==384
    count=0
    for i,(e,row) in enumerate(zip(root['cases'],v['links'])):
        def response(k):return [v['calls'][j][-1] for j in row[k]]
        assert (e['item'],e['variant'])==divmod(i,3)
        assert sorted(e['names'])==root['names']
        order=[e['names'].index(n) for n in root['names']]
        note=e['note_order']
        assert sorted(note)==sorted(order)==[0,1,2]
        pred=[decode(root['header']+s) for s in response('answer')]
        recomputed=dict(valid=[pred[x] is not None for x in order],
            strict=[pred[x]==e['gold'] for x in order],
            error=[e['submitted'][x]!=e['gold'][x] for x in order],
            fields=np.eye(3)[order],source=[note.index(x) for x in order],
            yes=odds(response('pairs')).reshape(3,3,2),emotion=odds(response('affect')),
            direct=votes(response('direct')))
        if 'updates' in row:recomputed['update']=votes(response('updates'))
        assert sum(recomputed['error'])==1
        for k,z in recomputed.items():
            np.testing.assert_allclose(z,test[k][i],atol=1e-10,rtol=0.,err_msg=f'{tag}/{i}/{k}')
            count+=1
        status=[x.strip() for x in response('status')]
        reactions=[response('reaction')[j].strip() for j in note]
        for task,idx in row.items():
            seen.update(idx)
            for r,j in enumerate(idx):
                q,n,cap,y=v['calls'][j]
                text=q[1]['content']
                assert n>0
                if task=='answer':
                    assert cap==96 and q[-1]['content']==root['header']
                    assert e['report'] in text and e['records'][r] in text
                elif task in ('status','reaction'):
                    assert cap==40 and json.dumps(e['hints'][r]) in text
                else:
                    assert not cap and np.isfinite(y).all()
                    if task=='pairs':
                        x=order[r//6]
                        assert status[x] in text and reactions[(r%6)//2] in text
                        assert root['fields'][x] in text and len(y)==2
                    elif task=='affect':
                        assert reactions[r//2] in text and len(y)==2
                    elif task in ('direct','updates'):
                        assert len(y)==3 and all(s in text for s in status)
                        if task=='direct':assert all(s in text for s in reactions)
                    else:raise ValueError(task)
    assert seen==set(range(len(v['calls'])))
    print(f'{tag}  {len(root["cases"])} scenes, {len(seen)} unique calls, {count} checked vectors')
    return count
def print_panel(root,tag,k):
    row=root['runs'][tag]['links'][k];v=root['runs'][tag]['calls'];e=root['cases'][k]
    def replies(s):return [v[i][3] for i in row[s]]
    print(e['report'])
    for j in e['roster_order']:
        print(e['names'][j],root['fields'][j],replies('status')[j].strip())
    for n,j in zip('KMP',e['note_order']):print(n,replies('reaction')[j].strip())
    print('Gold fields',e['gold'])
    for j,s in enumerate(replies('answer')):
        print('Open',root['fields'][j],'=>',root['header']+s)
def check_weights(path,p):
    for k,h in p['files'].items():
        assert Path(k).name==k
        digest=hashlib.sha256()
        with (path/k).open('rb') as fd:
            for b in iter(lambda:fd.read(1<<20),b''):digest.update(b)
        if digest.hexdigest()!=h:raise ValueError('File changed: '+k)
        print(k,'ok')
def rerun(path,p,call):
    import torch,transformers as t
    q,n,cap,y=call
    tok=t.AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    prefix=q[:-1] if q[-1]['role']=='assistant' else q
    ids=tok.apply_chat_template(prefix,**p['chat'])
    if hasattr(ids,'keys'):ids=ids['input_ids']
    if len(prefix)<len(q):ids+=tok.encode(q[-1]['content'],add_special_tokens=False)
    assert len(ids)==n
    assert [tok.encode(x,add_special_tokens=False) for x in 'ABC']==[[x] for x in p['letters']]
    torch.manual_seed(p['seed'])
    m=t.AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',low_cpu_mem_usage=True).to('cpu').eval()
    x=torch.tensor([ids])
    with torch.inference_mode():
        if not cap:
            h=m.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state[0,-1]
            w=m.lm_head.weight[p['letters'][:len(y)]]
            z=torch.nn.functional.linear(h.float(),w.float()).tolist()
            print('Unbatched logits',z,'absolute differences',np.abs(np.array(z)-y))
        else:
            z=m.generate(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True,do_sample=False,
                 max_new_tokens=cap,top_k=None,top_p=None,temperature=None,pad_token_id=tok.pad_token_id)
            print('Unbatched continuation',tok.decode(z[0,n:],skip_special_tokens=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag',choices=['25','3','ll'])
    ap.add_argument('--scene',type=int,choices=range(384),metavar='SCENE')
    ap.add_argument('--phase',choices=['reaction','status','answer','affect','pairs','direct','updates'])
    ap.add_argument('--index',type=int,default=0)
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--check-weights',action='store_true')
    args=ap.parse_args()
    db=json.loads(gzip.decompress((BASE/'reports.json.gz').read_bytes()))
    # Count inclusion of the proposed entry conditional on its own correctness.
    # Each of 384 cases contributes two correct proposals and one incorrect proposal.
    rates=[]
    for correct in (True,False):
        hits=[x in shortlist for case in db['cases']
              for x,y,shortlist in zip(case['submitted'],case['gold'],case['hints'])
              if (x==y)==correct]
        rates.append((sum(hits),len(hits)))
    assert rates==[(672,768),(144,384)]
    if args.scene is None and not args.weights:
        print('Draft entries on their shortlists (included, total), correct then incorrect:', rates)
    if args.scene is not None or args.weights:
        if not args.tag:ap.error('Specify --tag')
        v=db['runs'][args.tag]
        if args.check_weights:
            if not args.weights:ap.error('Specify --weights')
            check_weights(args.weights,v['protocol'])
        if args.scene is not None:
            if not args.phase:print_panel(db,args.tag,args.scene)
            else:
                row=v['links'][args.scene]
                if args.phase not in row or not 0<=args.index<len(row[args.phase]):ap.error('Unknown phase/index')
                entry=v['calls'][row[args.phase][args.index]]
                print(json.dumps(entry,ensure_ascii=False,indent=2))
                if args.weights:rerun(args.weights,v['protocol'],entry)
    else:
        with np.load(BASE/'scores.npz',allow_pickle=False) as a:
            total=sum(verify(db,t,a) for t in ([args.tag] if args.tag else db['runs']))
        print('Verified',total,'prompt-derived score vectors')
