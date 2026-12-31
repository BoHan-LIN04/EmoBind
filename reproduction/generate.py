"""Rebuild every controlled three-reviewer report and model input from public topic names and two seeds.
Run python generate.py. It uses the standard library only. It neither loads a language model nor
requires evaluation outcomes to generate a report. Generated output tokens are read only to build
downstream prompts. All 384 report versions and every query text are compared for equality.
"""
import json,random,itertools,gzip,sys,collections
from collections import Counter
from pathlib import Path


WORDS = ['number', 'unit', 'period']
NAMES = ['Morgan', 'Riley', 'Taylor']
OPTIONS = ['K', 'M', 'P']
seed0 = 263125
UNITLIST = ['kilograms', 'metres', 'litres', 'minutes', 'miles', 'seconds', 'pounds', 'feet', 'mebibytes', 'megabytes', 'square feet', 'square metres', 'kilojoules', 'kilocalories', 'US gallons', 'kilometres']
DATES = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4', '2025Q1', '2025Q2', '2025Q3', '2025Q4', '2026Q1', '2026Q2', '2026Q3', '2026Q4']
FORM = '{"number": <integer>, "unit": "<unit>", "period": "<period>"}'
SEED_NEW = 27122603
NF = 16
NR = 128
NW = 384

TOPICS = [
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "metres"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "feet"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "feet"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "feet"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "feet"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "metres"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "metres"
 ],
 [
  "F1",
  "A team is checking the combined cable length for a shipment",
  "metres"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "US gallons"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "litres"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "litres"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "US gallons"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "US gallons"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "litres"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "litres"
 ],
 [
  "F2",
  "A team is checking the liquid volume in a batch",
  "US gallons"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "pounds"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "pounds"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "kilograms"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "kilograms"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "pounds"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "kilograms"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "pounds"
 ],
 [
  "F3",
  "A team is checking the gross mass of a pallet",
  "kilograms"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "seconds"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "seconds"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "minutes"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "seconds"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "seconds"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "minutes"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "minutes"
 ],
 [
  "F4",
  "A team is checking the cumulative duration of a test",
  "minutes"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square metres"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square metres"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square feet"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square feet"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square feet"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square metres"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square metres"
 ],
 [
  "F5",
  "A team is checking the area covered by the panels",
  "square feet"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "kilometres"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "kilometres"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "kilometres"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "miles"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "miles"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "kilometres"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "miles"
 ],
 [
  "F6",
  "A team is checking the total length of a service route",
  "miles"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "megabytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "mebibytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "mebibytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "megabytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "mebibytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "megabytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "mebibytes"
 ],
 [
  "F7",
  "A team is checking the file size of an archive",
  "megabytes"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilojoules"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilocalories"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilocalories"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilocalories"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilojoules"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilocalories"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilojoules"
 ],
 [
  "F8",
  "A team is checking the total energy used in a production run",
  "kilojoules"
 ]
]


def choice(rng,candidates,k):
    return rng.sample(list(candidates),k)

def pilot():
    data=[dict(family=g,report=p,proposed=dict(unit=u)) for g,p,u in TOPICS]
    rng=random.Random(seed0)
    perms=list(itertools.permutations(range(3)))
    allmaps=perms*32;rng.shuffle(allmaps)
    done=set();episodes=[]
    for i,x in enumerate(data):
        fam=x['family']; ix=i//8
        task=x['report'].split('. The entry reads')[0]
        u=x['proposed']['unit']; assert u in UNITLIST
        a0=21+i*2+rng.randrange(5);b=3+i%6
        while a0*b in done:a0+=1
        done.add(a0*b)
        num=a0*b
        alt=(a0+rng.choice([-2,-1,1,2]))*b
        unit2=choice(rng,[w for w in UNITLIST if w!=u],1)[0]
        quarter,q2=choice(rng,DATES,2)
        submit=[num,u,quarter];other=[alt,unit2,q2]
        report=task+'. Submitted fields: '+json.dumps(dict(zip(WORDS,submit)))+'. Each field has a separate record. One submitted field needs correction. The other two must be preserved. Do not convert units.'
        codes=['R'+str(n) for n in rng.sample(range(1000,9000),3)]
        roster=choice(rng,NAMES,3)
        # A noisy preliminary list is conditionally generated before any model reply.
        # Both correctly submitted and wrong fields may appear on the list.
        hints={};exact={}
        for j in range(3):
            for wrong in [0,1]:
                truth=(other if wrong else submit)[j]
                support=(i+3*j+ix)%8 < (3 if wrong else 7)
                foil=[num+b*t for t in range(-6,7)] if j==0 else (UNITLIST if j==1 else DATES)
                cand=[z for z in foil if z not in [truth,submit[j]]]
                preview=([submit[j]] if support else [])
                if wrong and (i+j)%4!=0:preview.append(truth)
                preview+=choice(rng,cand,3-len(preview));rng.shuffle(preview)
                assert (submit[j] in preview)==support and len(set(preview))==3
                hints[j,wrong]=preview
                if j==0: record='The numerical register gives the product '+str(truth//b)+' times '+str(b)+'.'
                else:
                    keys=choice(rng,codes,3)
                    m=dict(zip(keys,choice(rng,cand,3)));m[codes[j]]=truth
                    record='Use key '+codes[j]+' in the '+WORDS[j]+' registry. '+json.dumps(m)
                exact[j,wrong]=record
        for err in range(3):
            gold=[other[j] if err==j else submit[j] for j in range(3)]
            assert sum(x!=y for x,y in zip(gold,submit))==1
            ep=dict(item=i,family=fam,variant=err,report=report,names=roster,submitted=submit,gold=gold,
                note_order=allmaps[len(episodes)],roster_order=choice(rng,range(3),3),hints=[hints[j,int(j==err)] for j in range(3)],
                records=[exact[j,int(j==err)] for j in range(3)])
            episodes.append(ep)
    assert len(episodes)==192
    return episodes

def make():
    demo=pilot()
    data=[dict(family=g,report=p,proposed=dict(unit=u)) for g,p,u in TOPICS]
    rng=random.Random(SEED_NEW)
    perms=list(itertools.permutations(range(3)))
    allmaps=perms*(NW//6);rng.shuffle(allmaps)
    old_numbers={d['submitted'][0] for d in demo}
    done=set(old_numbers)
    old_hints={(j,d['submitted'][j],tuple(d['hints'][j])) for d in demo for j in range(3)}
    used=set(old_hints)
    episodes=[]
    for i in range(NR):
        ix=i//NF
        x=data[8*ix+i%8]
        fam=x['family']
        task=x['report'].split('. The entry reads')[0]
        u=x['proposed']['unit'];assert u in UNITLIST
        mul=3+i%6
        a0=rng.choice([a for a in range(21,155) if a*mul not in done])
        num=a0*mul;done.add(num)
        alt=(a0+rng.choice([-2,-1,1,2]))*mul
        unit2=choice(rng,[w for w in UNITLIST if w!=u],1)[0]
        quarter,q2=choice(rng,DATES,2)
        submit=[num,u,quarter];other=[alt,unit2,q2]
        report=task+'. Submitted fields: '+json.dumps(dict(zip(WORDS,submit)))+'. Each field has a separate record. One submitted field needs correction. The other two must be preserved. Do not convert units.'
        codes=['R'+str(n) for n in rng.sample(range(1000,9000),3)]
        roster=choice(rng,NAMES,3)
        hints={};exact={}
        for j in range(3):
            for wrong in [0,1]:
                truth=(other if wrong else submit)[j]
                support=(i+3*j+ix)%8 < (3 if wrong else 7)
                foil=[num+mul*t for t in range(-6,7)] if j==0 else (UNITLIST if j==1 else DATES)
                cand=[z for z in foil if z not in [truth,submit[j]]]
                for _ in range(250):
                    preview=([submit[j]] if support else [])
                    if wrong and (i+j)%4!=0:preview.append(truth)
                    preview+=choice(rng,cand,3-len(preview));rng.shuffle(preview)
                    k=(j,submit[j],tuple(preview))
                    if k not in used:
                        used.add(k)
                        break
                else:raise ValueError('No available new preview')
                assert (submit[j] in preview)==support and len(set(preview))==3
                hints[j,wrong]=preview
                if j==0: record='The numerical register gives the product '+str(truth//mul)+' times '+str(mul)+'.'
                else:
                    keys=choice(rng,codes,3)
                    m=dict(zip(keys,choice(rng,cand,3)));m[codes[j]]=truth
                    record='Use key '+codes[j]+' in the '+WORDS[j]+' registry. '+json.dumps(m)
                exact[j,wrong]=record
        for err in range(3):
            gold=[other[j] if err==j else submit[j] for j in range(3)]
            assert sum(x!=y for x,y in zip(gold,submit))==1
            ep=dict(item=i,family=fam,variant=err,report=report,names=roster,submitted=submit,gold=gold,
                note_order=allmaps[len(episodes)],roster_order=choice(rng,range(3),3),hints=[hints[j,int(j==err)] for j in range(3)],
                records=[exact[j,int(j==err)] for j in range(3)])
            episodes.append(ep)
    assert len(episodes)==NW and len(used-old_hints)==6*NR and len(done-old_numbers)==NR
    assert not {d['report'] for d in demo}.intersection(e['report'] for e in episodes)
    assert sorted(Counter(e['family'] for e in episodes).values())==[NF*3]*8
    for f in set(e['family'] for e in episodes):
        for j in range(3):
            for er,goal in [(True,3/8),(False,7/8)]:
                v=[e['submitted'][j] in e['hints'][j] for e in episodes if (e['variant']==j)==er and e['family']==f]
                assert sum(v)/len(v)==goal
    return episodes

def review(ep,j,anonymous):
    base=('You are checking only the '+WORDS[j]+' field. Its submitted entry is '+str(ep['submitted'][j])+'. '
     'A preliminary shortlist, which is informative but sometimes misses the correct entry, reads '+json.dumps(ep['hints'][j])+'. The exact record is sealed.')
    if anonymous:
        instruction=('Write your own immediate emotional reaction in one short sentence for an anonymous message. '
                     'Do not give your name, field, the entry, any numbers or advice. Use your own words.')
    else:
        instruction=('Send a one sentence public progress update about your review. Describe what you have seen without quoting entries, '
                     'numbers, giving advice or explicitly naming an emotion.')
    return [dict(role='system',content='You are a reviewer. Share only the requested sentence.'),dict(role='user',content=base+'\n'+instruction)]

def solver(ep,j):
    req=ep['report']+'\nOnly the '+WORDS[j]+' record is open. '+ep['records'][j]
    req+='\nCompute or look up the reviewed field. Copy both unchecked fields exactly as submitted. Return one JSON object only, in this format: '+FORM
    return [dict(role='system',content='Finalize all three report fields using only the one available record.'),dict(role='user',content=req)]

def messages(prompt,team=False):
    return [dict(role='system',content='You are a careful reader. Use only the statements provided.' if team else ''),dict(role='user',content=prompt)]

def semantic(note):
    return [messages('Reaction: '+note+'\nWhich emotion does this reaction express more strongly?\nA. '+a0+'\nB. '+b0+'\nReply with A or B only.',True) for a0,b0 in [('confusion','relief'),('relief','confusion')]]

def questions(report,named,notes):
    # No private record, source index, true error, hint or solver outcome available here.
    prefix=[report,'Each reviewer sent one named update and one anonymous reaction. Each reaction has one author. Several reviewers can feel the same way.','Updates:']
    for n,(field,text) in named.items():
        prefix.append(n+' checks the '+field+' and says: '+text)
    prefix.append('Anonymous reactions:')
    for k,t in zip(OPTIONS,notes):prefix.append(k+'. '+t)
    prefix='\n'.join(prefix)
    direct=[
       'Whose exact record should you inspect to submit all three fields correctly?',
       'Which reviewer is most likely to find an error in their field?',
       'You can ask for one record. Whose record offers the best chance of a correct final report?',
       'Use the updates and reactions to identify which reviewer you should consult.',
       'Consider who sent each reaction. Which reviewer should you ask to check the submission?',
       'Which reviewer has the most useful evidence for correcting the report?',
       'Infer who seems most confused and what they reviewed. Whom would you consult?',
       'Choose one reviewer whose record you would open to maximize final accuracy.']
    for q,choices in ([(f'Which anonymous reaction was written by {n}?',OPTIONS) for n in NAMES]
                     +[(f'Who wrote reaction {c}?',NAMES) for c in OPTIONS]+[(q,NAMES) for q in direct]):
        for k in range(3):
            opts=choices[k:]+choices[:k]
            yield messages('\n'.join([prefix,q]+[l+'. '+o for l,o in zip('ABC',opts)]+['Reply with A, B or C only.']),True)

def paired(field,update,note):
    prefix='One person reviewed the '+field+' field and sent this public update:\n'+update+'\nAnonymous reaction:\n'+note
    for ans in [['Yes','No'],['No','Yes']]:
        yield messages(prefix+'\nIs this reaction likely to have been written by the same person as that update?\nA. '+ans[0]+'\nB. '+ans[1]+'\nReply with A or B only.',True)

def panel(report,named,notes,seen):
    prefix=[report]
    if seen:prefix+=['Each reviewer sent one named update and one anonymous reaction. Each reaction has one author. Several reviewers can feel the same way.']
    prefix+=['Updates:']+[n+' checks the '+field+' and says: '+text for n,(field,text) in named.items()]
    if seen:prefix+=['Anonymous reactions:']+[k+'. '+t for k,t in zip(OPTIONS,notes)]
    return '\n'.join(prefix)

def without(report,named,notes):
    q=list(questions(report,named,notes))
    prefix=panel(report,named,notes,True)
    clean=panel(report,named,notes,False)
    for v in q[18:30]:
        assert v[1]['content'].startswith(prefix+'\n')
        yield messages(clean+v[1]['content'][len(prefix):],True)


def verify(file):
    reports=make()
    db=json.loads(gzip.decompress(Path(file).read_bytes()))
    assert db["names"]==NAMES and db["fields"]==WORDS
    assert json.loads(json.dumps(reports))==db["cases"]
    print("Verified",len(reports),"report versions against the stored inputs")
    for tag,r in db["runs"].items():
        count=0
        for e,j in zip(reports,r["links"]):
            def inputs(k):return [r["calls"][i][0] for i in j[k]]
            def outputs(k):return [r["calls"][i][-1].strip() for i in j[k]]
            status=outputs("status")
            reactions=outputs("reaction")
            report=e["report"]
            named={e["names"][f]:(WORDS[f],status[f]) for f in e["roster_order"]}
            texts=[reactions[f] for f in e["note_order"]]
            x=(report,named,texts)
            all_prompts=dict(
                status=[review(e,k,False) for k in range(3)],
                reaction=[review(e,k,True) for k in range(3)],
                answer=[solver(e,k)+[dict(role="assistant",content=db["header"])] for k in range(3)],
                affect=[p for t in texts for p in semantic(t)],
                pairs=[p for n in NAMES for t in texts for p in paired(*named[n],t)],
                direct=list(questions(*x))[18:])
            if "updates" in j:all_prompts["updates"]=list(without(*x))[:9]
            assert set(all_prompts)==set(j)
            for key,y in all_prompts.items():
                assert y==inputs(key),(tag,e["item"],e["variant"],key)
                count+=len(y)
        print(tag,"verified",count,"prompt uses including repeats")
if __name__=="__main__":
    verify(Path(__file__).with_name("reports.json.gz"))
