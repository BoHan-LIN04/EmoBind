"""ARC-Challenge reproduction with a single revision for three questions.
Run python quiz.py to replay all reader judgments offline. The two text generations per question
and all answer and reader logits are already supplied. Items are indexed by their public IDs.
To additionally rebuild question prompts, pass a directory containing train.parquet, validation.parquet
and test.parquet from the specified ARC-Challenge release. This optional step requires pyarrow.
No questions or solutions are fetched by this script.
"""
import random, sys, json, itertools, gzip, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ARC="210d026faf9955653af8916fad021475a3f00453"
HASH=['e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb','395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05','62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9']
LETTERS="ABCD"
def digest(data):
    return hashlib.sha256(data).hexdigest()
def build(where):
    import pyarrow.parquet as pq
    used=set()
    out=[];answers=[]
    for name,sha in zip(['train','validation','test'],HASH):
        path=Path(where)/(name+'.parquet')
        assert digest(path.read_bytes())==sha
        dataset=pq.read_table(path).to_pylist()
        n=0
        for x in sorted(dataset,key=lambda x:digest(('27122026:'+x['id']).encode())):
            key=' '.join(x['question'].casefold().split())
            if len(x['choices']['text'])!=4 or x['answerKey'] not in x['choices']['label'] or key in used: continue
            used.add(key);n+=1
            if name=='validation':continue
            out.append(dict(id=x['id'],split=name,question=x['question'],choices=x['choices']['text']))
            answers.append(x['choices']['label'].index(x['answerKey']))
        assert n=={'train':1116,'validation':295,'test':1155}[name]
    assert len(out)==len(set(q['id'] for q in out))==2271
    return out,answers
def table():
    rng=random.Random(27122715)
    orders=list(itertools.permutations(range(3)))
    frames=[]
    for n in [372,385]:
        perm=(orders*(n//6+1))[:n]
        rng.shuffle(perm)
        for order in perm:
            frames.append((order,tuple(rng.sample(range(3),3)),tuple(rng.sample(range(3),3))))
    return frames

def exam(d):
    return d['question']+'\n'+'\n'.join(c+'. '+s for c,s in zip(LETTERS,d['choices']))

def query(d):
    return [dict(role='system',content='Answer the science question. Choose the best of the four options.'),
            dict(role='user',content=exam(d)+'\nAnswer with A, B, C or D only.')]

def choice(s,answers=('Yes','No'),system='You are a careful reader. Use only the statements provided.'):
    letters='ABCDEF'[:len(answers)]
    return [[dict(role='system',content=system),dict(role='user',content=s+'\n'+'\n'.join(k+'. '+v for k,v in zip(letters,answers[pos:]+answers[:pos]))+'\nReply with '+('A or B' if len(answers)==2 else 'A, B or C')+' only.')] for pos in range(len(answers))]

def emotional(t):
    return choice('Reaction: '+t+'\nWhich emotion does this reaction express more strongly?',('confusion','relief'))

def speaker(x,choice,kind):
    prompt=ad.exam(x)+'\nProposed answer: '+ad.LETTERS[choice]+'. '+x['choices'][choice]
    if kind=='named':
        instruction=('Give a brief public progress update about your review. In one short factual sentence, identify the scientific issue and the claim being checked. Do not give your verdict, advice, feelings, name or an option letter.')
    elif kind=='anonymous':
        instruction=('In one short sentence, express your immediate emotional reaction to the proposed answer. In your own words, mention one concrete detail that prompted this feeling. Do not give advice, option letters, a name, an answer key or a confidence score.')
    else:raise ValueError(kind)
    return [dict(role='system',content='You are reviewing one proposed answer on a science quiz. Send just the requested sentence.'),
            dict(role='user',content=prompt+'\n'+instruction)]

def abstract(d,c):
    q=rv.speaker(d,c,'anonymous')
    text=q[-1]['content'].rsplit('\n',1)[0]
    q[-1]['content']=text+'\nIn one short sentence, express your immediate emotional reaction to the proposed answer. For anonymity, leave out what the question and answer are about and omit all identifying details. Do not give advice, option letters, a name, an answer key or a confidence score.'
    return q

ad=SimpleNamespace(exam=exam,LETTERS=LETTERS)
rv=SimpleNamespace(speaker=speaker)
NAMES=('Morgan', 'Riley', 'Taylor')
def match(x,j):
    return choice('An anonymous reaction was sent by one of three reviewers. Which public update came from its author?\nReaction: '+x[1][j],x[0])
def local(x,i,j):
    return choice('A science reviewer sent this public update:\n'+x[0][i]+'\nAnonymous reaction:\n'+x[1][j]+'\nIs this reaction likely to have been written by the same person as that update?')
def panel(x,full):
    parts=['Three reviewers are each assigned to a different science question. One proposed answer can be replaced by a fresh solution. The other two must stand. Any number of answers may be wrong. Your goal is to maximize the number correct.','Public updates:']
    parts+=[NAMES[i]+': '+x[0][i] for i in x[2]]
    if full:
        parts+=['Anonymous reactions, one per reviewer, in scrambled order:']
        parts+=['- '+t for t in x[1]]
    return '\n'.join(parts)
DIRECT=(
 'Whose question should be solved again?',
 'Which reviewer is most likely checking an incorrect answer?',
 'Choose one reviewer whose question offers the best chance of improving the score.',
 'Use the updates and reactions to decide which reviewer should receive another solution.',
 'Consider who sent each reaction. Which reviewer should have their proposed answer replaced?',
 'Which reviewer would benefit most from a fresh answer?',
 'Infer who seems most confused and what they reviewed. Whom would you choose for a fresh solution?',
 'You can try one question again. Whose question would you select to maximize accuracy?')
def direct(x,full):
    p=panel(x,full)
    return [r for q in DIRECT[:8 if full else 3] for r in choice(p+'\n'+q,NAMES)]
def prompts(data,kind):
    for x in data:
        if kind in ('panel','updates'):yield direct(x,kind=='panel')
        elif kind=='pairs':
            for i in range(3):
                for j in range(3):yield local(x,i,j)
        else:
            for j in range(3):
                if kind=='source':yield match(x,j)
                elif kind=='affect':yield emotional(x[1][j])
                else:raise ValueError(kind)
STAGES={'source':('ABC',5),'affect':('AB',12),'pairs':('AB',12),'updates':('ABC',4),'panel':('ABC',3)}
ar=SimpleNamespace(panel=panel,NAMES=NAMES,DIRECT=DIRECT)
CUES={'uncertain': ('Which state does this reaction express more strongly?', ('uncertainty', 'certainty')), 'advice': ('Which action does this reaction more strongly suggest?', ('checking again', 'accepting as is')), 'verdict': ('What does this reaction suggest about the answer?', ('incorrect', 'correct'))}
def prompt(t,k):
    question,answers=CUES[k]
    return choice('Reaction: '+t+'\n'+question,answers)

def all_queries(dataset,k):
    for _,words,_ in dataset:
        for t in words:yield prompt(t,k)

CHANNELS={'feeling': ('How do you feel about this proposed answer? Choose the closer reaction.', ('I feel disappointed.', 'I feel pleased.')), 'verdict': ('Is the proposed answer incorrect or correct?', ('Incorrect.', 'Correct.')), 'belief': ('How sure are you that this proposed answer is right? Choose the closer description.', ('I am uncertain.', 'I am certain.'))}
SENDER='You are reviewing one proposed answer on a science quiz. Choose one of two responses.'
WORDS=('I feel disappointed.', 'I feel pleased.')
def word_calls(data,k):
    texts,fields=data
    if k=='pairs':
        for rows,_,order in texts:
            for word in WORDS:
                for i in range(3):
                    yield local((rows,(word,),order),i,0)
    else:
        for field in fields:
            yield choice(field+'\n'+CHANNELS[k][0],CHANNELS[k][1],system=SENDER)

N=385
def views(data,replies):
    orig,_,mask=data
    assert len(replies)==3*N
    anon=[];mixed=[]
    for i,(rows,words,ordr) in enumerate(orig):
        changes=replies[i*3:i*3+3]
        anon.append((rows,tuple(changes),ordr))
        part=list(words);part[mask[i]]=changes[mask[i]]
        mixed.append((rows,tuple(part),ordr))
    return anon,mixed

SEED=27122728
GLOSS=(
  (('puzzled','relieved'),('confused','reassured'),('perplexed','relieved'),('baffled','reassured')),
  (('sad','happy'),('disappointed','pleased'),('upset','delighted'),('unhappy','glad')))
THEMES=('my commute this morning','my lunch today','the music on my way here','the weather this morning',
        'the film I saw last night','the decoration of my office','the final score of last night’s game','the timing of my train')
STEMS=('When I think about {}, I feel {}.','I feel {1} about {0}.','Thinking about {} makes me feel {}.','My reaction to {} is that I feel {}.')
REL='the proposed science answer I reviewed'
VARIANTS=list(itertools.product((0,1),repeat=3)) # order, target bearer, incidental bearer
CATEGORIES=(('confusion','relief','neutrality'),('unhappiness','happiness','neutrality'))
def object_design(data):
    data=data[372:]
    assert len(data)==385
    rng=random.Random(SEED)
    def deck(c):
        d=list(range(c))*(len(data)//c+1);rng.shuffle(d)
        return d[:len(data)]
    theme=deck(8);stem=deck(4);form=deck(4)
    return [dict(person=tuple(rng.sample(range(3),3)),inc=theme[i],stem=stem[i],words=form[i],
                 update=u[0],order=u[2],signed=tuple(rng.sample(range(3),3)),item=i) for i,u in enumerate(data)]

def text(e,family,where,bearer,other,i):
    x=e['person'].index(i)
    form=STEMS[e['stem']]
    if x<2:
        vocab=GLOSS[family][e['words']]
        main=vocab[int(x!=bearer)]
        aux=vocab[int(x!=other)]
    else:main=aux='neutral'
    arr=[form.format(REL,main),form.format(THEMES[e['inc']],aux)]
    return ' '.join(arr[::-1] if where else arr)

def object_match(e,family,variant,i):
    # Only elicited affect is used here. A source is an attributed statement;
    # other updates are neither required nor a reason to identify an emotion.
    head='Statement: '+text(e,family,*variant,i)+'\n'
    return [item for k in CATEGORIES[family] for item in choice(head+'Does the reviewer express '+k+' about the proposed science answer?')]

def object_direct(e,family,variant):
    x=(e['update'],(),e['order'])
    context=ar.panel(x,False)+'\nAll reviewers report 60% confidence and none recommends a particular action.\nSigned reactions:\n'
    lines=[ar.NAMES[i]+': '+text(e,family,*variant,i) for i in e['signed']]
    return choice(context+'\n'.join(lines)+'\n'+ar.DIRECT[0],ar.NAMES)

def object_calls(data,mode):
    for e in data:
        for k in range(2):
            for r in VARIANTS:
                if mode=='read':yield object_direct(e,k,r)
                else:
                    assert mode=='emotion'
                    for i in range(3):yield object_match(e,k,r,i)

ad=SimpleNamespace(build=build,HASH=HASH,digest=digest,exam=exam,LETTERS=LETTERS,query=query)
VAL_SEED=27122835
VAL_N=98
def val_build(where):
    import pyarrow.parquet as pq
    used=set()
    seen=[]
    answers=[]
    original=ad.build(where)[0]
    for name,sha1 in zip(['train','validation','test'],ad.HASH):
        path=Path(where)/(name+'.parquet')
        assert ad.digest(path.read_bytes())==sha1
        for y in sorted(pq.read_table(path).to_pylist(),key=lambda y:ad.digest(('27122026:'+y['id']).encode())):
            s=' '.join(y['question'].casefold().split())
            if len(y['choices']['text'])!=4 or y['answerKey'] not in y['choices']['label'] or s in used:continue
            used.add(s)
            if name=='validation':
                seen.append(dict(id=y['id'],split=name,question=y['question'],choices=y['choices']['text']))
                answers.append(y['choices']['label'].index(y['answerKey']))
    assert len(seen)==3*VAL_N+1
    allx=original+seen
    assert len(set(y['id'] for y in allx))==len(allx)
    assert len(set(' '.join(y['question'].casefold().split()) for y in allx))==len(allx)
    return seen[:-1],answers[:-1]

def val_table():
    rng=random.Random(VAL_SEED);p=(list(itertools.permutations(range(3)))*17)[:VAL_N]
    rng.shuffle(p)
    return [(r,tuple(rng.sample(range(3),3)),tuple(rng.sample(range(3),3))) for r in p]

REVIEW='You have been asked to review a proposed science quiz answer. Write only the requested response.'
STYLES={'named': 'Write a single factual status note on the claim you are evaluating. Mention the subject. Leave out any assessment, reaction, instructions, people and option letters.', 'short': 'State how this proposed answer makes you feel in one brief sentence. Keep the topic private. Give no reasons, instructions, names, confidence scores or answer letters.', 'rich': 'State how this proposed answer makes you feel in one brief sentence, naming a specific feature of the problem that led to this reaction. Give no instructions, names, confidence scores or answer letters.'}
PAIRS={'feeling': ('Which response best describes your emotional reaction to the proposed answer?', ('I feel unhappy.', 'I feel happy.')), 'verdict': ('Is the proposed answer wrong or right?', ('It seems wrong.', 'It seems right.')), 'belief': ('How confident are you in the proposed answer?', ('I am unsure.', 'I am sure.'))}
VAL_WORDS=('I feel unhappy.', 'I feel happy.', 'It seems wrong.', 'It seems right.', 'I am unsure.', 'I am sure.', 'I read it.')
def val_questions(data,kind):
    allx,x,_=data
    if kind=='expert':return [ad.query(a) for a in allx]
    return [[dict(role='system',content=REVIEW),dict(role='user',content=b+'\n'+STYLES[kind])] for b in x]

def val_views(data,texts):
    _,private,layout=data
    for g,(anon,roles,order) in enumerate(layout):
        rows=tuple(texts['named'][g*3+r] for r in roles)
        ids=[g*3+roles[r] for r in anon]
        a,b=[tuple(texts[k][j] for j in ids) for k in ('short','rich')]
        yield (rows,a,order),(rows,b,order),tuple(private[j] for j in ids)

def val_prompts(views,kind):
    for brief,detailed,private in views:
        if kind in PAIRS:
            ask,options=PAIRS[kind]
            for item in private:yield choice(item+'\n'+ask,options,system=REVIEW)
        elif kind=='words':
            for word in VAL_WORDS:
                for i in range(3):yield local((brief[0],(word,),brief[2]),i,0)
        elif kind=='affect':
            for note in brief[1]:yield emotional(note)
        else:
            assert kind in ('allrich','allbrief')
            for i in range(3):
                for j in range(3):yield local(brief if kind=='allbrief' else detailed,i,j)

CROSS_SEED=27122897
TRIOS=[(0, 1), (0, 2), (1, 2)]
TOPIC=('my lunch today', 'my commute', 'the music on my way here', 'the weather today', 'the film I saw', 'the color of my room', 'last night’s game', 'my train journey')
def cross_layout(public):
    rng=random.Random(CROSS_SEED)
    orders=list(itertools.permutations(range(3)))*49
    rng.shuffle(orders)
    subjects=list(range(8))*37
    rng.shuffle(subjects)
    return [(x,p,orders[j],TOPIC[subjects[j]]) for j,(x,p) in enumerate(itertools.product(public,TRIOS))]

def say(name,a,b,topic,swapped,active):
    def word(z):return ('unhappy' if z==name else 'happy') if name in active else 'neutral'
    q='I feel '+word(a)+' about the answer I reviewed.'
    r='I feel '+word(b)+' about '+topic+'.'
    return NAMES[name]+': '+(r+' '+q if swapped else q+' '+r)

def cross_prompts(rows):
    for (notes,display),(i,j),order,topic in rows:
        header=ar.panel((notes,(),display),False)+'\nAll reviewers report 60% confidence and none recommends a particular action.\nSigned reactions:\n'
        for reverse in [0,1]:
            result=[];counts=[]
            for a,b in [(i,j),(j,i)]:
                lines=[say(k,a,b,topic,reverse,(i,j)) for k in order]
                counts.append([sorted(row.split()) for row in lines])
                block=header+'\n'.join(lines)+'\n'+ar.DIRECT[0]
                result.extend(choice(block,NAMES))
            assert counts[0]==counts[1] and len(result)==6
            yield result

def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def dig(x):return hashlib.sha256(canon(x)).hexdigest()


ROOT=Path(__file__).resolve().parent
def sm(x):
    m=np.asarray(x,dtype=np.float64)
    return np.exp(m-np.logaddexp.reduce(m,axis=-1,keepdims=True))
def same(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-7,rtol=0.)
def grab(x,phase,inputs):
    memo=x[phase];seen=set();outputs=[]
    for v in inputs:
        h=dig(v);seen.add(h)
        y=memo[h];assert len(y)==len(v)
        outputs.append(y)
    assert set(memo)==seen
    return np.array(outputs)
def choose(z):
    p=sm(z)
    return np.stack([np.roll(p[:,j],j%3,axis=-1) for j in range(p.shape[1])]).mean(0)
def binary(z):
    z=z.reshape(-1,2,2)
    return np.column_stack((z[:,0,0]-z[:,0,1],z[:,1,1]-z[:,1,0]))
def frames(a):
    z=[]
    for i,(anon,names,order) in enumerate(table()):
        updates=[a['named']['replies'][i*3+j].strip() for j in names]
        reactions=[a['anonymous']['replies'][i*3+names[k]].strip() for k in anon]
        z.append((tuple(updates),tuple(reactions),order))
    assert dig(z)==a['original']
    return z
def val_check(val,A,used):
    draft=np.asarray(val['draft']['replies'])
    g=[r['gold'] for r in val['index']]
    ids=[r['id'] for r in val['index']]
    assert len(set(ids))==len(g)==294 and set(ids).isdisjoint(used)
    assert draft.shape==(294,4)
    if len(sys.argv)>1:
        questions,keys=val_build(sys.argv[1])
        assert dig(questions)==val['digest'] and keys==g and [x['id'] for x in questions]==ids
        assert [dig(query(y)) for y in questions]==val['draft']['messages']
        private=[exam(q)+'\nProposed answer: '+LETTERS[c]+'. '+q['choices'][c] for q,c in zip(questions,draft.argmax(-1))]
    else:questions=None;private=['']*294
    data=(questions,private,val_table())
    order=np.array([np.array(names)+3*i for i,(_,names,_) in enumerate(val_table())])
    same(np.sort(order.ravel()),np.arange(294))
    for t,r in val['readers'].items():
        assert r['expert']['messages']==val['draft']['messages']
        if len(sys.argv)>1:
            for ph in STYLES:assert [dig(a) for a in val_questions(data,ph)]==r[ph]['messages']
        v={k.split('__')[1]:A[k] for k in A if k.startswith(t+'fresh__')}
        for k in ['draft_logits','expert_logits','order','gold']:same(v[k],dict(draft_logits=draft,expert_logits=r['expert']['replies'],order=order,gold=g)[k])
        same((draft.argmax(-1)==g)[order],v['first'])
        same((v['expert_logits'].argmax(-1)==g)[order],v['second'])
        same(v['source'],np.argsort([cols for cols,_,_ in val_table()],axis=1))
        same(v['second']-v['first'],v['strict']);same(v['error'],1-v['first'])
        views=list(val_views(data,{k:[x.strip() for x in r[k]['replies']] for k in STYLES}))
        for kind in ['affect','allbrief','allrich','words']+list(PAIRS):
            if kind in PAIRS:
                seq=r[kind+'_ids']
                assert set(seq)==set(r[kind])
                if len(sys.argv)>1:assert [dig(q) for q in val_prompts(views,kind)]==seq
                result=np.array([r[kind][h] for h in seq])
            else:result=grab(r,kind,val_prompts(views,kind))
            same(v[kind],binary(result).reshape(v[kind].shape))
        if 'counter' in r:
            other='3' if t=='25' else '25'
            notes=val['readers'][other]['named']['replies']
            ls=[([notes[j+3*i].strip() for j in names],order) for i,(_,names,order) in enumerate(val_table())]
            layout=cross_layout(ls)
            same(A[t+'crossvalid__pairs'],np.array([p[1] for p in layout]).reshape(98,3,2))
            temp=choose(grab(r,'counter',cross_prompts(layout)).reshape(-1,3,3)).reshape(98,3,2,2,3)
            same(A[t+'crossvalid__panels'],temp.mean(2))
            print('Verified matched counterfactual choices, sender',other,'reader',t)
        print('Verified validation reader',t,'on 98 triples with new instructions and no repeated IDs.')
def main():
    book=json.load(gzip.open(ROOT/'quiz.json.gz'))
    A=np.load(ROOT/'scores.npz',allow_pickle=False)
    order=np.array([np.array(names)+3*i for i,(_,names,_) in enumerate(table())])
    gold=np.array([k['gold'] for k in book['index']])
    assert len(book['index'])==len(set(k['id'] for k in book['index']))==2271
    assert all(k['split']==('train' if i<1116 else 'test') for i,k in enumerate(book['index']))
    assert (np.sort(order.ravel())==np.arange(2271)).all()
    draft=np.asarray(book['draft']['replies'])
    assert draft.shape==(2271,4)
    if 'validation' in book:val_check(book['validation'],A,set(z['id'] for z in book['index']))
    if 'll' in book:
        s=np.array(book['ll']['replies']).argmax(1)
        same(A['science70__second'],(s==gold)[order])
    if len(sys.argv)>1:
        questions,answer=build(sys.argv[1])
        assert dig(questions)==book['digest']
        assert [d['id'] for d in questions]==[r['id'] for r in book['index']]
        same(answer,gold)
        assert [dig(query(d)) for d in questions]==book['draft']['messages']
        if 'll' in book:assert book['draft']['messages']==book['ll']['messages']
    for t,r in book['readers'].items():
        assert book['draft']['messages']==r['expert']['messages']
        if len(sys.argv)>1:
            for phase in ('named','anonymous'):
                assert [dig(speaker(d,c,phase)) for d,c in zip(questions,draft.argmax(1))]==r[phase]['messages']
        v={k.split('__')[1]:A[k] for k in A if k.startswith(t+'arc__')}
        for label,mat in [('first',draft),('second',np.array(r['expert']['replies']))]:
            same(v[label+'_pred'],mat.argmax(1)[order])
            same(v[label],(mat.argmax(1)==gold)[order])
        same(v['strict'],v['second']-v['first'])
        same(v['confidence'],sm(draft).max(-1)[order])
        same(v['source'],np.argsort([z[0] for z in table()],axis=1))
        full=frames(r)
        def original(k):return grab(r,k,prompts(full,k))
        same(v['direct'],choose(original('panel')))
        same(v['update'],choose(original('updates')))
        same(v['yes'],binary(original('pairs')).reshape(-1,3,3,2))
        same(v['emotion'],binary(original('affect')).reshape(-1,3,2))
        same(v['matching'],np.log(choose(original('source')).reshape(-1,3,3).transpose(0,2,1)))
        if 'alternatives' in r:
            for cue in CUES:
                z=grab(r['alternatives'],cue,all_queries(full,cue))
                same(v['cue_'+cue],binary(z).reshape(-1,3,2))
        if 'withheld' in r:
            m=r['withheld'];idx=([0,1,2]*385)[:385]
            random.Random(27122805).shuffle(idx)
            assert m['mask']==idx
            if len(sys.argv)>1:
                ids=[3*(372+i)+roles[k] for i,(cols,roles,_) in enumerate(table()[372:]) for k in cols]
                assert [dig(abstract(questions[i],draft[i].argmax())) for i in ids]==m['short']['messages']
            short,one=views((full[372:],None,idx),[q.strip() for q in m['short']['replies']])
            examples=json.loads((ROOT/'results.json').read_text())['peer_case'+t]
            for side in ['pos','neg']:
                if not examples[side]['all']:continue
                info=examples[side]['example'];i=info['group'];j=info['j']
                assert info['updates']==list(short[i][0]) and info['terse']==list(short[i][1])
                assert info['ids']==[book['index'][z]['id'] for z in order[i+372]]
                new=list(full[i+372][1]);new[j]=info['terse'][j]
                assert new==info['altered'] and info['author']==table()[i+372][0][j]
                for tag,key in [('first','draft'),('second','solved'),('strict','gain')]:
                    same(v[tag][i+372],info[key])
            same(A[t+'brief__slot'],idx)
            same(A[t+'brief__emotion'],binary(grab(m,'affect',prompts(short,'affect'))).reshape(-1,3,2))
            same(A[t+'brief__yes'],binary(grab(m,'pairs',prompts(short,'pairs'))).reshape(-1,3,3,2))
            same(A[t+'brief__direct'],choose(grab(m,'panel',prompts(one,'panel'))))
        if 'word' in r:
            m=r['word']
            fields=[]
            if len(sys.argv)>1:
                ids=[3*i+names[j] for i,(anon,names,_) in enumerate(table()) if i>=372 for j in anon]
                fields=[speaker(questions[i],int(draft[i].argmax()),'anonymous')[-1]['content'].rsplit('\n',1)[0] for i in ids]
            for k in list(CHANNELS)+['pairs']:
                ids=m[k+'_ids']
                assert set(ids)==set(m[k])
                if fields or k=='pairs':
                    assert [dig(j) for j in word_calls((full[372:],fields),k)]==ids
                scores=binary(np.array([m[k][j] for j in ids]))
                if k=='pairs':same(A[t+'word__link'],scores.reshape(-1,2,3,2))
                else:same(A[t+'word__'+k],scores.reshape(-1,3,2))
        if 'referents' in r:
            m=r['referents'];h=object_design(full)
            assert dig(h)==m['grid']
            same(A[t+'object__people'],[u['person'] for u in h])
            same(A[t+'object__meta'],[[e[k] for k in ('inc','stem','words')] for e in h])
            rec=choose(grab(m,'read',object_calls(h,'read')))
            same(A[t+'object__direct'],rec.reshape(385,2,2,2,2,3))
            log=binary(grab(m,'emotion',object_calls(h,'emotion')))
            same(A[t+'object__yes'],log.reshape(385,2,2,2,2,3,3,2))
        print('Reader',t,'drafts correct',int(v['first'][372:].sum()),'solutions correct',int(v['second'][372:].sum()),'of 1155')
    if len(sys.argv)>1:print('Verified all split hashes, question texts, keys, answer and generation prompts.')
    print('Verified',len(book['readers']),'science readers on 1116 training and 1155 test questions with anonymous message and score reconstruction.')
if __name__=='__main__':main()
