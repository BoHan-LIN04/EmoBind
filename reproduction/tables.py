"""Render reported numbers from the audited results. Avoid accidental changes of sign,
denominator, multiplicity adjustment, direction, baseline or independent unit.
"""
import json,hashlib,sys
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
# No inference, no import-time access to changed reports or models.
def arnum(a,d=2,plus=False):
    b=Decimal(str(round(float(a),9))).quantize(Decimal(1)/(10**d),rounding=ROUND_HALF_UP)
    if abs(b)==0:b=abs(b)
    return ('+' if b>0 and plus else '')+f'{b:.{d}f}'
def f(x):return arnum(x)
def sig(x):return '$'+arnum(x['point'] if isinstance(x,dict) else x,2,True)+'$'
def interval(x,key='ci'):
    return '$'+arnum(x['point'],2,True)+r'\, ['+','.join(map(f,x[key]))+']$'
def endpoints(x,key='ci'):
    return '$['+','.join(map(f,x[key]))+']$'
def row(*fields):return ' & '.join(map(str,fields))+r'\\'
MODELS=[('25','Qwen2.5'),('3','Qwen3')]
def distinct(d):
    a={**d['distinction_legacy'],**d.get('distinction_new',{})}
    ans=[]
    for ds,name in [('go','GoEmotions'),('meld','MELD'),('report','Reports'),('deli','DeliData'),('arc','ARC')]:
        if ds+'25' not in a:continue
        if ans:ans.append(r'\addlinespace[1.5pt]')
        for t,model in MODELS+[('ll','Llama')]:
            if ds+t not in a:continue
            info=a[ds+t];acc=info['accuracy']
            ans.append(row(name if t=='25' else '',model,info['n'],*[f(acc[k]) for k in ['raw','center','exact','soft']],
                f(info['flattened_to_exact']['point']),interval(info['margins']['exact-center'])))
    return ans
def PanelBudgetRows(d):
    a=d['curve']
    rows=[]
    for n in range(3,25,3):
        ra,rb=[a[t][str(n)] for t,_ in MODELS]
        rows.append(row(n,ra['n'],*[z for info in [ra,rb] for z in (round(info['avg_tokens']),f(info['check']),f(info['direct']),'$['+','.join(map(f,info['template_range']))+']$')]))
    return rows
def UnitSensitivityRows(d):
    rows=[]
    for a,l in [('no_unit','Number or period'),('unit','Unit')]:
        for t,m in MODELS:
            z=d['dimensions'][t]['estimates'][a]
            rows.append(row(l if t=='25' else '',m,z['final']['n'],interval(z['priority']),interval(z['final']),interval(z['delta'])))
    return rows
def CrossSystemRows(d):
    cross=d.get('cross_all',d.get('cross_key',d['cross_old']))
    rows=[]
    for t,m in MODELS+[('ll','Llama')]:
        if t+'_25' not in cross['grid']:continue
        if rows:rows.append(r'\addlinespace[1.5pt]')
        for u,h in MODELS+[('ll','Llama')]:
            z=cross['grid'].get(t+'_'+u)
            if not z or 'standard' not in z['gaps']:continue
            r=z['gaps'];q=['number','period']
            rows.append(row(m if u=='25' else '',h,interval(r['standard']),sig(r['given']),sig(r['number']),sig(r['period']),interval(r['move'])))
    return rows
def SystemDifferenceRows(d):
    s=d['cross_old']['factorial']
    return [row(l,*[interval(s[k][key]) for key in ['observed','requests','solver','interaction']]) for k,l in [('standard','Original'),('move','Relocation')]]
TABLES={'SystemDifferenceRows':SystemDifferenceRows,'CrossSystemRows':CrossSystemRows,'UnitSensitivityRows':UnitSensitivityRows,'PanelBudgetRows':PanelBudgetRows,'InformationRows':distinct}
"""Additional table definitions. Loaded from paperfacts only if the required checks passed."""
def tables_extra_add(ns,d):
    t={}
    def q(run):return run in d
    M=ns['MODELS'];R=ns['row'];F=ns['f'];G=ns['sig'];I=ns['interval'];C=ns['endpoints']
    if q('transfer'):
        def HeadlineMove(d):
            out=[]
            for a,label in M:
                if out:out.append(r'\addlinespace[1pt]')
                for b,m in M+[('ll','Llama')]:
                    z=d['cross_key']['grid'][a+'_'+b]['gaps']
                    out.append(R(label if b=='25' else '',m,*[G(z[v]) for v in ('number','period','move')]))
            return out
        t['MainMoveRows']=HeadlineMove
        def Fore(d):
            out=[]
            for j,m in M:
                if out:out.append(r'\addlinespace[1.5pt]')
                z=d['transfer'][j]['modes']
                for k,n in [('given','Given'),('number','Number'),('unit','Unit'),('period','Period'),('product','All')]:
                    info=z[k];a=info['rates']
                    out.append(R(m if k=='given' else '',n,*[F(a[k0]) for k0 in ['raw','soft','known','direct']],G(info['predicted']),I(info['gap'])))
            return out
        def Shift(d):
            out=[]
            for j,m in M:
                z=d['transfer'][j]['relocation']
                out.append(R(m,G(z['prediction']),I(z['actual'],'adjusted'),I(z['residual']),G(z['invalid_correct'])))
            return out
        t.update(PredictionRows=Fore,RelocationRows=Shift)
    if all(q('risk_ll'+j) and q('risk_original'+j) for j,m in M):
        def metric(d):
            methods=[('raw','Independent',24),('soft','EmoBind',24),('menu_raw','Menu alone',15),('menu_soft','Balanced menu',15),
                ('direct','Direct',24),('update','Updates',9),('rate_alone','Repair rate only',0),
                ('uncosted_full','Risk only',24),('weighted_full','Risk and repair',24),('weighted_direct','Direct and repair',24),
                ('weighted_updates','Updates and repair',9),('weighted_no_update','Reactions and repair',15),('weighted_row','Row normalization',24),
                ('weighted_hard','Best permutation',24),('weighted_exact','Exact marginals',24)]
            out=[]
            for k,n,c in methods:
                if k in ['direct','uncosted_full','weighted_row']:out.append(r'\addlinespace[1pt]')
                a=[F(y) for goal,mode in [('original','ordinary'),('ll','mixed')] for j,_ in M
                   for y in d['risk_'+goal+j]['results'][mode]['metrics'][k]]
                out.append(R(n,c,*a))
            return out
        def Contrast(d):
            out=[]
            for k,n in [('direct','Direct'),('uncosted_full','Risk only'),('weighted_direct','Direct and repair'),('weighted_updates','Updates and repair'),('weighted_row','Row normalization')]:
                mode='adjusted' if k in ['direct','uncosted_full'] else 'ci'
                out.append(R(n,*[I(d['risk_ll'+j]['results']['mixed']['diff'][k],mode) for j,_ in M]))
            return out
        def Params(d):
            out=[]
            for j,m in M:
                z=d['risk_ll'+j]['models']['full']
                a=[F(z['intercept']),*[F(k) for k in z['weights']]]
                out.append(R(m,*a,*[F(i) for i in z['center']],*[F(i) for i in z['scale']]))
            return out
        t.update(RiskPolicyRows=metric,RiskDiffRows=Contrast,CoefRows=Params)
    if all(q('teamdialog'+j) for j,_ in M):
        def Human(d):
            h=[]
            for k,n in [('random','Uniform'),('raw','Independent'),('norm','Row normalization'),('hard','Best permutation'),('exact','Exact marginals'),('soft','EmoBind'),('menu_raw','Menu alone'),('menu_soft','Balanced menu'),('known','Known source'),('known_low','Least confusion, known')]:
                h.append(R(n,*[F(d['teamdialog'+j]['metrics'][k][stat]) for j,m in M for stat in ['all','priority','any_mistake','fraction']]))
            return h
        def Deltas(d):
            return [R(m,*[I(d['teamdialog'+j]['gaps']['soft-raw'][stat],'adjusted' if stat=='all' else 'ci') for stat in ['all','priority','fraction']]) for j,m in M]
        t.update(DeliberationRows=Human,DialogGaps=Deltas)
    if all(q('time'+j) for j,_ in M):
        def Revisions(d):
            rows=[]
            for a,k in [('Probing','probing'),('Question mark','questions'),('Any later vote','any'),('Different vote','change'),('All resubmit','complete'),('Card gain','gain')]:
                ar=[d['time'+j]['results'][k] for j,_ in M]
                rows.append(R(a,ar[0]['n'],F(ar[0]['route']['uniform']),*[k0 for z in ar for k0 in [F(z['route']['known']),I(z['gaps']['known-uniform'],'adjusted' if k=='change' else 'ci')]]))
            return rows
        t.update(Revisions=Revisions)
    if all(q('risk_ll'+j) for j,_ in M):
        def MainRisk(d):
            return [R(n,*[F(d['risk_ll'+t]['results']['mixed']['metrics'][k][1]) for t,_ in M]) for k,n in [
                 ('direct','Direct request'),('uncosted_full','Estimated risk'),('weighted_full','Risk and repair'),
                 ('weighted_direct','Direct and repair'),('weighted_updates','Updates and repair')]]
        t.update(HeadlinePolicy=MainRisk)
    if all(q('link_original'+j) and q('link_ll'+j) for j,_ in M):
        def Link(d):
            r=[]
            for goal,name in [('original','Reports'),('ll','Llama'),('science','ARC')]:
                if not all('link_'+goal+j in d for j,_ in M):continue
                for j,m in M:
                    a=d['link_'+goal+j]['full'];g=a['decisions']['net']
                    key='adjusted' if goal=='science' else 'ci'
                    r.append(R(name if j=='25' else '',m,F(g['aligned']),F(g['uniform']),I(g['benefit'],key),
                            I(a['prediction']['benefit100'],key)))
            return r
        def Additional(d):
            r=[]
            for goal,name in [('original','Reports'),('ll','Llama'),('science','ARC')]:
                if not all('link_'+goal+j in d for j,_ in M):continue
                for j,m in M:
                    a=d['link_'+goal+j]
                    r.append(R(name if j=='25' else '',m,I(a['row']['decisions']['net']['benefit']),
                            I(a['given']['decisions']['net']['benefit']),I(a['full']['prediction']['vs_updates'])))
            return r
        t.update(SignalRows=Link,SignalAltRows=Additional)
    if q('quiz_branches'):
        def Arcade(d):
            r=[]
            for ds,name in [('train','Train'),('test','Test')]:
                for j,m in M:
                    a=d['quiz_branches'][j][ds]
                    r.append(R(name if j=='25' else '',m,a['groups'],F(a['draft']),a['repairs'],a['damages'],a['can_repair'],a['can_spoil'],F(a['uniform_final']),F(a['max_final'])))
            return r
        t.update(BranchTable=Arcade)
    if all(q('arc'+j) for j,_ in M):
        def ArcTest(d):
            out=[]
            for label,title in [('draft_only','Keep drafts'),('uniform','Uniform'),('confidence','Draft confidence'),('update','Updates'),('direct','Direct'),('known','Known author'),('raw','Independent'),('norm','Row normalization'),('hard','Best permutation'),('exact','Exact marginals'),('soft','EmoBind'),('menu_raw','Menu alone'),('menu_soft','Balanced menu'),('uncosted_full','Estimated risk'),('uncosted_updates','Risk from updates')]:
                if label in ['known','uncosted_full']:out.append(r'\addlinespace[1pt]')
                out.append(R(title,*[F(d['arc'+t]['methods'][label][k]) for t,_ in M for k in ['repair','damage','net','accuracy']]))
            return out
        def ArcEffect(d):
            out=[]
            for a,c in [('known-uniform','Known author vs.\\ uniform'),('soft-raw','EmoBind vs.\\ independent'),('soft-direct','EmoBind vs.\\ direct'),('menu_soft-menu_raw','Balanced vs.\\ single menu'),('uncosted_full-direct','Risk vs.\\ direct'),('uncosted_full-uncosted_updates','Risk vs.\\ updates'),('uncosted_full-confidence','Risk vs.\\ draft confidence')]:
                out.append(R(c,*[I(d['arc'+t]['gaps'][a]['net'],'adjusted' if a in ['known-uniform','soft-raw'] else 'ci') for t,_ in M]))
            return out
        t.update(QuizTable=ArcTest,QuizDiff=ArcEffect)
    return t

"""TeX tables for the follow-up contrasts. The policy, target and affected outcome remain distinct."""
def contrast_tables_add(ns,d):
    z={}
    if not ('worlds' in d and 'criteria' in d):return z
    M=ns['MODELS'];R=ns['row'];F=ns['f'];G=ns['sig'];I=ns['interval'];C=ns['endpoints']
    p=d.get('criteria_all',d['criteria']);w=d.get('worlds_all',d['worlds'])
    m=M+[('ll','Llama')] if 'll' in w else M
    def main(d):
        allrows=[]
        for t,n in m:
            if allrows:allrows.append(r'\addlinespace[1pt]')
            for u,h in M+[('ll','Llama')]:
                q=p[t+'_'+u];a=q['move'];e=a['uniform']
                allrows.append(R(n if u=='25' else '',h,*[G(x) for x in [q['number']['gap']['confusion'],q['period']['gap']['confusion'],
                  a['gap']['confusion'],e['constant'],e['within'],a['priority']]]))
        return allrows
    def source(d):
        out=[]
        for t,n in m:
            if out:out.append(r'\addlinespace[1pt]')
            for k,key in [('raw','Independent'),('soft','EmoBind'),('known','Known author'),('gap','EmoBind $-$ independent')]:
                a=w[t]['final']['confusion'][k]
                a0=a['scores']
                change=w[t]['fault']['confusion'][k]['case']
                key_ci='adjusted' if k in ['soft','known'] else 'ci'
                fmt=G if k=='gap' else F
                out.append(R(n if k=='raw' else '',key,*map(fmt,[a0[i] for i in ['actual','same_report','uniform']]),I(a['case'],key_ci),G(a['baseline']),I(change,key_ci)))
        return out
    def alternatives(d):
        rows=[]
        for t,n in m:
            q=w[t]['final']
            for k,kh in [('confusion','Confusion'),('precise','Precise order'),('margin','Mean log odds'),('mistake','Error'),('uncertainty','Uncertainty'),('stance','Stance')]:
                if k not in q:continue
                rows.append(R(n if k=='confusion' else '',kh,*[I(q[k][r]['case']) for r in ['raw','soft','known','gap']]))
        return rows
    def within(d):
        rows=[]
        for t,n in m:
            q=p[t+'_'+t]['standard']
            if rows:rows.append(r'\addlinespace[1pt]')
            for k,kh in [('raw','Independent'),('norm','Row normalization'),('hard','Best permutation'),('exact','Exact marginals'),('soft','EmoBind'),('sample','Sample from balanced'),('known','Known author')]:
                f=q['policies'][k]
                rows.append(R(n if k=='raw' else '',kh,F(f['aligned']['point']),F(f['shuffled']['point']),I(f['priority']),
                      G(q['policies'][k]['total']),I(p[t+'_'+t]['move']['policies'][k]['total'])))
        return rows
    def shifts(d):
        # Only the two Qwen requesters produced routing decisions on the original pilot.
        out=[]
        for t,n in M:
            for u,h in m+([('ll','Llama')] if len(m)==2 else []):
                a=p[t+'_'+u];b=a['move'];rows=a['number'],a['period']
                out.append(R(n if u=='25' else '',h,*[G(x['gap']['uniform']) for x in rows],G(b['uniform']['pilot']),G(b['gap']['uniform']),G(b['gap']['confusion']),I(b['priority'],'adjusted' if t in ('25','3') and u in (t,'ll') else 'ci')))
        return out
    def compared(d):
        out=[]
        for t,n in M:
            for u,h in M+[('ll','Llama')]:
                b=p[t+'_'+u]['move']
                out.append(R(n if u=='25' else '',h,*[G(b['gap'][k]) for k in ['confusion','precise','uncertainty','mistake','stance']],
                      I(b['difference']['mistake'],'adjusted' if u in (t,'ll') else 'ci'),I(b['difference']['stance'])))
        return out
    def breakdown(d):
        out=[]
        for t,n in m:
            for key,name in [('standard','Original'),('move','Calculation'),('imove','Index')]:
                if key not in p[t+'_'+t]:continue
                h=p[t+'_'+t][key];a=h['uniform']
                out.append(R(n if key=='standard' else '',name,*[G(u) for u in a['constant_fields']],I(a['constant']),I(a['within']),I(h['priority']),G(h['gap']['confusion'])))
        return out
    def fieldshares(d):
        return [R(h,*[G(a) for a in p[t+'_'+t]['standard']['uniform']['mean']],
               G(p[t+'_'+t]['standard']['gap']['uniform']),G(p[t+'_'+t]['standard']['priority']),G(p[t+'_'+t]['standard']['gap']['confusion']))
               for t,h in m]
    z.update(MainDecomp=main,HoldReport=source,ChangeTarget=alternatives,
             SourceControl=within,FixedComparison=shifts,ChangedPriority=compared,FieldAnalysis=breakdown,FieldMeans=fieldshares)
    return z

"""Numeric manuscript entries. Use only committed, checksum-verified observations.
Never add a row for a worker that has not been scored. Main layouts require both checkpoints.
"""
def new_tables_add(ns,d):
    z={}
    M=ns['MODELS'];R=ns['row'];F=ns['f'];G=ns['sig'];I=ns['interval'];C=ns['endpoints'];D=ns['arnum']
    F3=lambda x:D(x,3)
    ok=lambda k:all(k+t in d for t,_ in M)
    if ok('guarantee'):
        def nll(d):
            rows=[]
            for typ,name in [('go','GoEmotions'),('meld','MELD'),('report','Reports'),('deli','DeliData'),('science','ARC')]:
                if not all(typ in d['guarantee'+t] for t,_ in M):continue
                for t,mod in M+([('ll','Llama')] if typ=='report' and 'guaranteell' in d else []):
                    r=d['guarantee'+t][typ];j=r['grid']['1']['all']
                    rows.append(R(name if t=='25' else '',mod,r['n'],*[F3(j[k]['nll']) for k in ['raw','row','exact','soft']],
                                  j['row']['loses'],j['exact']['loses'],j['soft']['loses']))
            return rows
        z['LogScoreRows']=nll
        def selective(d):
            rows=[]
            for t,mod in M+([('ll','Llama')] if 'guaranteell' in d else []):
                q=d['guarantee'+t]['report']['grid']['1']
                for j,k,n in [('all','soft','All'),('priority','soft','Priority'),('half','soft','Mixture'),('half','mixed','Weighted fit')]:
                    h=q[j][k]
                    rows.append(R(mod if j=='all' else '',n,*[D(h[x],3,True) for x in ['low','gain']],int(h['loses']),F(h['acc'])))
            return rows
        z['SelectiveRows']=selective
    if ok('tempreports'):
        def temperatures(d):
            rows=[]
            for k,fam in [('reports','Reports'),('science','ARC')]:
                if not ok('temp'+k):continue
                for t,mod in M:
                    a=d['temp'+k+t]['methods']
                    rows.append(R(fam if t=='25' else '',mod,*[F3(a[q]['scale']) for q in ['raw','row','exact','soft']],
                                  *[F3(a[q]['nll']) for q in ['raw','row','exact','soft']]))
            return rows
        z['CalibratedRows']=temperatures
    if ok('switch') and 'judge' in d:
        def swap(d):
            out=[]
            for t,n in M:
                a=d['switch'+t]['all']
                if out:out.append(r'\addlinespace[1pt]')
                for k,x in [('anonymous','Anonymous'),('travel','Travel cue'),('signed','Signed')]:
                    e=a[k]
                    out.append(R(n if k=='anonymous' else '',x,F(e['puzzled']),F(e['reassured']),I(e['half_change'],'adjusted' if k=='anonymous' else 'ci'),
                                 I(e['hard_choice']),I(e['final'])))
            return out
        def focused(d):
            out=[]
            for t,n in M:
                r=d['switch'+t];k=r['all'];v=r['accepted']
                out.append(R(n,k['n'],k['wrong_member'],I(k['anonymous']['half_change'],'adjusted'),
                        I(k['signed_minus_anonymous'],'adjusted'),v['n'],I(v['signed_minus_anonymous'],'adjusted')))
            return out
        z['WordRows']=swap;z['EditedRows']=focused
    if ok('lexlink'):
        def binding(d):
            rows=[]
            for t,n in M:
                a=d['lexlink'+t]['plain']
                for k,l in [('raw','Independent'),('norm','Row'),('soft','EmoBind'),('known','Given author')]:
                    b=a['methods'][k]
                    rows.append(R(n if k=='raw' else '',l,F(a['wordpick']),F(b['wordsource']),
                      *[F(x) for x in b['scores']],I(b['final'],'adjusted' if k=='soft' else 'ci'),
                      G(b['priority_term']),G(b['source_term'])))
            return rows
        z['BindingRows']=binding
        def response(d):
            rows=[]
            for t,n in M:
                for key,name in [('plain','Anon.'),('plain_stable','Precise'),('travel','Travel')]:
                    a=d['lexlink'+t][key];h=a['methods']['soft']
                    rows.append(R(n if key=='plain' else '',name,F(a['wordpick']),F(h['wordsource']),I(h['final']),
                                 I(a['versus']['raw'],'adjusted' if key=='plain' else 'ci'),I(a['versus']['norm'])))
            return rows
        z['LexSensitivityRows']=response
    if ok('context'):
        def pre(d):
            out=[]
            for family,name in [('go','GoEmotions'),('meld','MELD'),('report','Report')]:
                for t,k in M:
                    h=d['context'+t][family]['emotion']
                    out.append(R(name if t=='25' else '',k,*[F(h[x]['point']) for x in ['natural','intact','sender','scramble','speech']],
                                     I(h['source_gain'],'adjusted' if family=='go' else 'ci'),G(d['context'+t][family]['quote']['source_gain'])))
            return out
        def codes(d):
            out=[]
            for typ,nm in [('go','GoEmotions'),('meld','MELD'),('report','Report')]:
                for t,h in M:
                    r=d['context'+t][typ];x=r['emotion']
                    out.append(R(nm if t=='25' else '',h,*[I(y) for y in x['by_code']],I(x['two_name']),I(r['emotion_minus_quote'])))
            return out
        z['MemoryRows']=pre;z['ReverseRows']=codes
        for t,form in [('25','First'),('3','Second')]:
            z['measureLateName'+form]=lambda d,t=t:[I(d['context'+t]['go']['emotion']['sender_over_base'])]
    if ok('panels'):
        def larger(d):
            out=[]
            for key,i in [('four1',4),('eight1',8)]:
                for t,label in M:
                    a=d['panels'+t][key];h=a['means'];b=a['delta']
                    out.append(R(i,label,*[F(h[x]['acc']) for x in ['ind','row','hard','exact','soft']],
                                 I(b['ind']['acc'],'adjusted' if i==8 else 'ci'),I(b['row']['acc'],'adjusted' if i==8 else 'ci')))
            return out
        def batch(d):
            out=[]
            for typ,i in [('four1',4),('eight1',8)]:
                for t,label in M:
                    a=d['panels'+t][typ]['means']
                    out.append(R(i,label,*[F3(a[x]['nll']) for x in ['ind','row','exact','soft']],
                                 *[F(a[x]['full']) for x in ['ind','row','hard','exact','soft']]))
            return out
        z['LargerRows']=larger;z['CompleteRows']=batch
    if ok('coverage'):
        def broken(d):
            rows=[]
            for t,label in M:
                x=d['coverage'+t]['omissions'];a=x['results']
                for k,title in [('ind','Independent'),('row','Row'),('balanced','Full'),('shrink','One scale'),('robust','Partial')]:
                    q=a[k]
                    rows.append(R(label if k=='ind' else '',title,F(q['acc']),F3(q['nll']),D(q['gain'],3,True),D(q['worst'],3,True),q['unsafe'],q['loses']))
            return rows
        def missing(d):
            rows=[]
            for t,label in M:
                a=d['panels'+t]['incomplete']['means']
                for k,name in [('ind','Independent'),('row','Row'),('hard','Hard'),('exact','Exact'),('soft','Full')]:
                    y=a['null_'+k]
                    rows.append(R(label if k=='ind' else '',name,*[F(a[z+'_'+k]['acc']) for z in ['matched','forced','null']],
                                 F(y['reject']),F(y['false_reject'])))
            return rows
        z['PartialRows']=broken;z['AbstainRows']=missing
    if ok('referent'):
        def objects(d):
            rows=[]
            for k,name in [('epistemic','Confusion'),('valence','Valence')]:
                for t,label in M:
                    a=d['referent'+t][k]['direct']
                    rows.append(R(name if t=='25' else '',label,G(a['task']),G(a['extra']),I(a['shift'],'adjusted'),G(a['first']),G(a['last']),a['opposed'],I(a['net']['change'])))
            return rows
        def objects2(d):
            rows=[]
            for k,name in [('epistemic','Confusion'),('valence','Valence')]:
                for t,label in M:
                    a=d['referent'+t][k]
                    rows.append(R(name if t=='25' else '',label,*[F(a[u]['both']) for u in ['raw','norm','hard','exact','soft']],
                        I(a['differences']['raw']['both']),I(a['differences']['norm']['both'])))
            return rows
        z['TopicRows']=objects;z['TopicMatchRows']=objects2
    if ok('risk_ll') and ok('risk_original'):
        def smaller(d):
            return [R(name,cost,*[F(v) for sec,tag in [('original','ordinary'),('ll','mixed')] for j,_ in M
                   for v in d['risk_'+sec+j]['results'][tag]['metrics'][k]])
                 for k,name,cost in [('soft','EmoBind',24),('direct','Direct',24),('update','Updates',9),
                   ('uncosted_full','Risk only',24),('weighted_full','Risk and repair',24),
                   ('weighted_direct','Direct and repair',24),('weighted_updates','Updates and repair',9),
                   ('weighted_row','Row normalization',24),('weighted_hard','Best permutation',24),
                   ('weighted_exact','Exact marginals',24)]]
        z['DecisionRows']=smaller
    if ok('twolog'):
        def two(d,short=False):
            rows=[]
            labels=['Direct','Independent','Keep earlier','Keep later','Forward matching','Reverse matching','EmoBind','Private ratings','Error location']
            for j in ([6,6] if short else range(9)):
                a=['Relative margin' if short and not rows else labels[j]]
                if j==7:rows.append(r'\midrule')
                for t,_ in M:
                    v=d['twolog'+t]
                    x,y,z=v['metrics'][j]
                    p,l,h=v['differences'][j]
                    if not short:a.append(F(x))
                    if j==6:assert p==l==h==0.
                    a.extend([F(y),F(z),G(p) if j==6 else '$'+D(p,2,True)+r'\ ['+F(l)+','+F(h)+']$'])
                rows.append(R(*a))
            return rows
        z['TwoSources']=two
        def sixpolicy(d):
            out=[]
            for j,label in enumerate(['Predict success','Estimate error risk','Ask who is uncertain','Ask who is confused','Choose a record','Independent','Relative margin','EmoBind']):
                if j==5:out.append(r'\midrule')
                a=[label]
                for t,_ in M:
                    v=d['sixlog'+t]
                    x,y=v['metrics'][j]
                    p,l,h=v['differences'][j]
                    if j>5:assert l==p==h==0
                    a.extend([F(x),F(y),G(p) if j>5 else '$'+D(p,2,True)+r'\ ['+F(l)+','+F(h)+']$'])
                out.append(R(*a))
            return out
        if ok('sixlog'):z['TwoSelf']=sixpolicy
    return z

"""Compose comparable figures in the two versions of the decision table."""
def primary_tables_add(ns,d):
    if 'primary' not in d:return {}
    M=ns['MODELS']
    groups=M+([('ll','Llama')] if 'll' in d['primary'] else [])
    R=ns['row'];I=ns['interval'];F=ns['f']
    def controls(d):
        rows=[]
        for k,label in [('raw','Independent'),('center','Centered'),('norm','Row'),('hard','Permutation'),('exact','Exact'),('pr_soft','Log prob.'),('direct','Direct'),('update','Updates'),('known','Given source')]:
            fields=[label]
            for t,n in M:
                g=d['primary'][t]['against'][k]
                v=I(g['author']) if k not in ('direct','update','known') else r'\emph{'+('Supplied' if k=='known' else 'No prediction')+'}'
                fields.extend([v,I(g['final'])])
            rows.append(R(*fields))
        return rows
    def main(d):
        rows=[R('',*[r'\multicolumn{4}{c}{'+mod+'}' for _,mod in groups])]
        rows.append(''.join(r'\cmidrule(lr){%d-%d}'%(j*4+2,j*4+5) for j in range(len(groups))))
        rows.append(R('Rule',*(['All','Target','Check','Final']*len(groups))))
        rows.append(r'\midrule')
        for k,label in [('raw','Independent'),('norm','Row normalization'),('hard','Best permutation'),('exact','Exact marginals'),('soft',r'\textbf{EmoBind}'),('known','Given author'),('direct','Direct request')]:
            fields=[label]
            if k=='known':rows.append(r'\midrule')
            for t,mod in groups:
                v=d['primary'][t]['metrics'][k]
                if k in ['direct','known']:fields.append(r'\multicolumn{2}{c}{\emph{'+('Supplied' if k=='known' else 'No prediction')+'}}')
                else:fields.extend([F(v['author']),F(v['selected'])])
                fields.extend([F(v['check']),F(v['final'])])
            rows.append(R(*fields))
        rows.append(r'\midrule')
        for k,label in [('author','All authors (pp)'),('final','Final answers (pp)')]:
            rows.append(R(label,*[r'\multicolumn{4}{c}{'+I(d['primary'][t]['contrasts'][k],'adjusted')+'}' for t,mod in groups]))
        return rows
    out={'PrimaryRows':main,'ControlRows':controls}
    if 'two_targets' in d:
        def twice(d):
            z=[]
            for t,n in groups:
                h=d['two_targets'][t]['methods']
                for k,l in [('local','Independent'),('full','Full'),('scaled','One scale'),('partial','Two targets')]:
                    e=h[k]
                    z.append(R(n if k=='local' else '',l,*['$'+ns['arnum'](e[j],3,True)+'$' for j in
                        ('observed','worst','cert')],e['bad'],e['better'],F(e['accuracy'])))
            return z
        out['PairSafeguard']=twice
    if all('sign'+t in d for t,name in M):
        G=ns['sig']
        def signature(d):
            out=[]
            for t,name in M:
                z=d['sign'+t]['edited']
                for kind,h in [('soft','Probability'),('hard','Choice')]:
                    e=z[kind]
                    out.append(R(name if kind=='soft' else '',h,*[G(e[k]) for k in ['true','reversed','any','displayed']],I(e['byline'],'adjusted' if kind=='soft' else 'ci'),I(e['common'])))
            return out
        def send(d):
            out=[]
            for u,lab in [('anonymous','Anonymous'),('random','Random'),('truth','Given source'),('ind','Local'),('row','Row'),('maximum','Hard'),('exact','Exact'),('balanced','EmoBind')]:
                r=[]
                for t,n in M:
                    x=d['sign'+t]['original']
                    line=x['prob']['levels'][u]
                    r.extend([F(line['author']) if u!='anonymous' else r'\emph{Unlabeled}',
                        F(line['check']),F(line['final']),F(x['top']['levels'][u]['final'])])
                out.append(R(lab,*r))
            return out
        def senddiff(d):
            out=[]
            for label,k in [('Given vs. random','truth_random'),('EmoBind vs. local','balanced_ind'),('EmoBind vs. anonymous','balanced_anonymous')]:
                out.append(R(label,*[I(d['sign'+t]['original']['prob']['gaps'][k]['final'],'adjusted' if k=='truth_random' else 'ci') for t,n in M]))
            return out
        out.update(SignRows=signature,SendRows=send,SendGap=senddiff)
    if 'roles' in d:
        effects=['writers','emotion','matcher','reader']
        G=ns['sig']
        def cells(d):
            x=d['roles']['uncached']['details']
            rows=[]
            for t,model in M:
                for u,mm in M:
                    pairs=[]
                    for v,_ in M:
                        for w,_ in M:
                            h=x['_'.join([t,u,v,w])]
                            pairs.extend([G(h['final']),G(h['move'])])
                    rows.append(R(model if u=='25' else '',mm,*pairs))
            return rows
        def pieces(d):
            x=d['roles'];rows=[]
            for key,lbl in [('uncached','New runs'),('frozen','Original'),('uncached_exact','New, precise'),('frozen_exact','Orig., precise')]:
                table=x[key]['attribution']['final']
                rows.append(R(lbl,*[I(table['effects'][i],'adjusted') for i in effects],G(table['total'])))
            return rows
        def drift(d):
            a=d['roles'];rows=[]
            for t,name in M:
                y=a['diagonal_check'][t]
                aa='_'.join([t]*4)
                raw=a['uncached']['details'][aa]
                old=a['frozen']['details'][aa]
                rows.append(R(name,*[F(100*y['drift'][k][u]) for k in ['match','affect'] for u in ['mean','maximum']],
                              *[G(d0[k]) for k in ['author','final'] for d0 in (old,raw)]))
            return rows
        out.update(RoleGrid=cells,RoleDelta=pieces,RoleDrift=drift)
    return out

"""Tables of complete assignment experiments. All rows depend on matched log files."""
def action_tables_add(ns,d):
    M=ns['MODELS'];R=ns['row'];F=ns['f'];G=ns['sig'];I=ns['interval'];C=ns['endpoints'];D=ns['arnum']
    ok=lambda k:all(k+t in d for t,_ in M)
    z={}
    if ok('trio'):
        def residuals(d):
            rows=[]
            for name,k in [('Original','natural'),('Swap','edited')]:
                for t,n in M:
                    a=d['trio'+t][k];b=a['response'];c=a['logit']
                    rows.append(R(name if t=='25' else '',n,
                        F(b['fraction']['point']),C(b['fraction'],'adjusted'),
                        F(b['rse']['point']/100),F(c['rse']['point']/100),
                        F(a['link']['point']/100),F(a['tv']['point']),F(a['value']['point'])))
            return rows
        def bounds(d):
            rows=[]
            for k,name in [('natural','Original'),('edited','Swap')]:
                for t,n in M:
                    o=d['trio'+t][k]['width']
                    rows.append(R(name if t=='25' else '',n,*[v for u in ('uniform','soft','exact') for v in (F(o[u]['width']['point']),F(o[u]['p90']))]))
            return rows
        def ans(d):
            rows=[]
            for t,n in M:
                b=d['trio'+t]['holdout']
                rows.append(R(n,I(b['alpha']),I(b['observed']),*[F(b[k]['point']/100) for k in ('err','held_true','witness','anonymous','combined')]))
            return rows
        z.update(ParityRows=residuals,ParityBounds=bounds,ProjectionRows=ans)
    if 'goaltrial' in d:
        z['measureBonusDiff']=lambda d:[I(d['goaltrial']['visible'])]
    if ok('payoff'):
        def payoff(d):
            lines=[]
            for t,n in M:
                a=d['payoff'+t]['results']
                for i,(k,c) in enumerate([('signed','Signed'),('anon','Anonymous'),('known','Known'),('raw','Independent'),('norm','Row'),('hard','Hard'),('exact','Exact'),('soft','EmoBind')]):
                    x=a[k]
                    lines.append(R(n if not i else '',c,*[G(x[y]) for y in ('flag','clear','random')],
                        I(x['interaction'],'adjusted' if i<2 else 'ci'),I(x['success'])))
            if 'goaltrial' in d:
                for i,(k,c) in enumerate([('signed','Signed'),('anon','Anonymous')]):
                    x=d['goaltrial']['results'][k]
                    lines.append(R('Llama' if not i else '',c,*[G(x[y]) for y in ('flag','clear','random')],
                        I(x['interaction'],'adjusted'),I(x['success'])))
            return lines
        def roles(d):
            rows=[]
            for t,n in M:
                a=d['payoff'+t]['results'];q=a['soft']
                rows.append(R(n,G(q['avg_eta']),*[G(a[k]['mean_all']) for k in ('raw','norm','hard','exact','soft')],
                    I(d['payoff'+t]['gaps']['soft_raw']['allpairs'])))
            return rows
        z.update(GoalRows=payoff,GoalSourceRows=roles)
    if 'payread' in d:
        def check(d):
            rows=[]
            for i,k in enumerate(['flag','clear','lottery']):
                a=d['payread'][k]
                s=a['by_form']['top'];c=a['controls']['top']
                rows.append(R(('Flag','Clear','Lottery')[i],
                    *[D(v,0) if abs(v-round(v))<1.e-8 else F(v) for v in
                      (s[0][0],s[1][2],s[2][2],s[4][2],s[3][0],s[3][1],s[3][2],c[2][0])]))
            return rows
        z['WordAuditRows']=check
    if ok('increment'):
        def levels(d):
            lines=[]
            for t,n in M:
                for j,lev in enumerate(('given','hundred','round','free','product')):
                    x=d['increment'+t][t][lev]
                    lines.append(R(n if j==0 else '',('Literal','100','Round','Sum','Product')[j],
                            *[D(128*p/100,0) for p in x['by_field']],*[G(x['arms'][u]) for u in ['number','period']],
                            G(x['fore']),I(x,'adjusted' if j in [1,2,3] else 'ci')))
            return lines
        def mixed(d):
            return [R(n,u,*[G(d['increment'+s][t][z]) for z in ('hundred','round','free','product')],
                   *map(G,d['increment'+s][t]['product']['opened'])) for t,n in M for s,u in M]
        z.update(LevelRows=levels,LevelCross=mixed)
    if ok('brief'):
        def omission(d):
            rows=[]
            for t,n in M:
                if rows:rows.append(r'\addlinespace[1.5pt]')
                a=d['brief'+t]
                for k in ['0','1','2','3']:
                    v=a['values'][k]
                    rows.append(R(n if k=='0' else '',k,F(v['raw']['author']),F(v['soft']['author']),
                                  *[F(v[g]['net']) for g in ('raw','norm','greedy','hard','soft')],
                                  I(a['gaps'][k]['soft-raw']['net'])))
            return rows
        def omit_comparison(d):
            rows=[]
            for t,n in M:
                a=d['brief'+t];v=a['values']['choice']
                rows.append(R(n,I(a['interactions']['author'],'adjusted'),I(a['interactions']['net'],'adjusted'),
                     F(v['direct']['net']),F(v['soft']['net']),I(a['gaps']['choice']['soft-direct']['net'])))
            return rows
        z.update(BriefTab=omission,BriefGap=omit_comparison)
    if ok('capacity'):
        def capacity(d):
            rows=[]
            for t,n in M:
                if rows:rows.append(r'\addlinespace[1pt]')
                a=d['capacity'+t]
                for m in range(1,9):
                    p=a['m'+str(m)]
                    rows.append(R(n if m==1 else '',m,p['lp'],p['strict'],D(p['mean'],4),D(sum(j*k for j,k in enumerate(p['adjusted_rows']))/p['n'],2),D(p['maxgap']*1e6,3)))
            return rows
        z.update(CapacityRows=capacity)
    if 'designation' in d:
        def cross_code(d):
            result=[]
            for k,l in [('all','Full state'),('fitted','Fitted space'),('residual','Complement')]:
                e=d['designation'][k]
                result.append(R(l,*[F(e[f]['share']['point']) for f in ('person','duty','position','interaction')],
                  *[F(e['duty'][x]['correct']['point']) for x in ('same','opposite','opposite_other_roster')],F(e['position']['opposite']['correct']['point'])))
            return result
        z['SwapSource']=cross_code
    if 'keysplit' in d:
        def code_intervention(d):
            e=d['keysplit']
            out=[]
            for key,name in [('sub','Fitted space'),('rest','Complement'),('all','Full state'),('random','Random signs')]:
                out.append(R(name,*[G(e['measured'][key+'_'+k]) for k in ['even','odd','both']],
                    *[I(e['credit'][key][k],'adjusted' if key=='sub' else 'ci') for k in ('even','odd')]))
            return out
        def code_transfer(d):
            t=d['keysplit']['transfers']
            return [R(l,*[F(t[k][s][m]['point']) for s in ['person','order','duty'] for m in ['individual','both']])
                     for k,l in [('before','Before options'),('all_even','Final, common'),('all_odd','Final, specific')]]
        z.update(WithinCode=code_intervention,CodeTransfer=code_transfer)
    if 'nocache' in d:
        def recompute(d):
            y=d['nocache']['changes'];a=d['keysplit'];c=a['credit']['sub']
            return [R(title,I(u,'adjusted'),I(y[v],'adjusted'),I(y[w])) for title,u,v,w in
                [('Common',c['even'],'common_credit','common_change'),('Code specific',c['odd'],'specific_credit','specific_change'),('Combined',a['measured']['sub_both'],'both','combined_change')]]
        def action(d):
            y=d['nocache']['changes']
            return [R(l,I(y[k]),r,I(y[kk])) for l,k,r,kk in [
                ('Duty','role','Duty minus control','role_control'),('Reversed','reverse','Arithmetic uses A','roleA'),('Fitted projection','role_proj','Arithmetic uses B','roleB'),
                ('Random signs','control','Held out duty','held'),('Position','order','Held out control','held_control'),('Person','name','Held out difference','held_difference')]]
        def drift(d):
            h=d['nocache']
            return [R(4096,F(h['avg']),F(h['q95']),F(h['max']),F(h['agreement']))]
        z.update(RecomputeCredits=recompute,HeldShift=action,UncachedDrift=drift)
    if ok('temp8') and ok('octave'):
        def scaled(d):
            out=[]
            for t,l in M:
                v=d['temp8'+t]
                a=d['panels'+t]
                for j,(key,name) in enumerate([('ind','Independent'),('row','Row'),('exact','Exact'),('soft','EmoBind')]):
                    u=v['choices'][key]
                    out.append(R(l if j==0 else '',name,*[D(a['eight'+str(o)]['means'][key]['nll'],3) for o in [1,2,4,8]],
                                 D(u['beta'],4),D(u['loss'],3),F(u['acc'])))
            return out
        def menu8(d):
            out=[]
            for t,l in M:
                r=d['octave'+t]
                for j,(key,name,calls) in enumerate([('source','Menu',64),('binary','Binary',128),('joint','Both',192)]):
                    src=d['panels'+t]['eight1'] if key=='binary' else r[key]
                    h=src['means']
                    gap=I(r['primary'],'adjusted') if j==0 else I(src['delta']['ind']['acc'])
                    out.append(R(l if j==0 else '',name,calls,*[F(h[k]['acc']) for k in ['ind','hard','exact','soft']],gap))
            return out
        def deletion(d):
            out=[]
            for t,l in M:
                v=d['temp8'+t]['omissions']
                for j,(k,name) in enumerate([('ind','Independent'),('balanced','Full'),('shrink','Scalar'),('robust','Partial')]):
                    u=v[k]
                    out.append(R(l if not j else '',name,u['loses'],u['positive'],u['strict'],D(u['worst'],4),
                                 D(u['minimum'],4),D(u['nll'],4),F(u['acc'])))
            return out
        z.update(ScaleEight=scaled,MenuEight=menu8,CalibratedOmit=deletion)
    if ok('mixture'):
        def mixtures(d):
            out=[]
            for k,name in [('natural','Original'),('edited','Edited')]:
                for t,l in M:
                    a=d['mixture'+t][k]
                    out.append(R(name if t=='25' else '',l,F(a['uniform']['point']),F(a['known']['point']),
                        I(a['tv'],'adjusted' if k=='natural' else 'ci'),a['tv']['above'][1],F(a['coordinate']['point']),
                        F(a['individual_code']['point']),F(a['odds']['point'])))
            return out
        z.update(AnonymousHull=mixtures)
    if ok('others'):
        def peers(d):
            rows=[]
            for t,model in M:
                h=d['others'+t]['levels']
                for r,k,rule in [('0','raw','Independent'),('0','soft','Neither'),('1','soft','One'),
                      ('2','soft','Both'),('self','soft','Target alone'),('2','norm','Both, row'),
                      ('2','greedy','Both, greedy'),('2','hard','Both, hard'),('2','exclusion','Both, exclusion'),
                      ('2','known','Known author')]:
                    q=h[r][k]
                    rows.append(R(model if rule=='Independent' else '',rule,*[F(q[f]) for f in ('target','fix','spoil','net','final')]))
                if t=='25':rows.append(r'\midrule')
            return rows
        def comparepeers(d):
            a=[]
            for t,m in M:
                b=d['others'+t]['tests']
                a.append(R(m,*[I(b['2-0'+r][f],'adjusted') for r in ('soft','raw') for f in ('target','net')]))
            return a
        def shorter(d):
            rules=[('0','soft','Brief'),('self','soft','Target'),('2','raw','Local'),
                   ('2','norm','Row'),('2','hard','Hard'),('2','exclusion','Exclude'),('2','soft','EmoBind')]
            rows=[]
            for step,k,name in rules:
                costs=[d['peercost'+t][{'0':'neither','self':'target','2':'both'}[step]] for t,_ in M]
                extra=1 if step=='self' else int(step)
                for (t,_),u in zip(M,costs):
                    assert u['scorecalls']==24 and u['count']==d['peercost'+t]['neither']['count']+extra
                rows.append(R(name,extra,*[F(d['others'+t]['levels'][step][k][field]) for t,_ in M for field in ['target','net']]))
            return rows
        z.update(PeerOutcomes=peers,PeerContrast=comparepeers,PeerHeadline=shorter)
    if ok('newsolver'):
        def held(d):
            rows=[]
            for t,name in M:
                h=d['newsolver'+t]
                for k,method in [('local','Independent'),('short','All short'),('norm','Row'),('hard','Best permutation'),
                                   ('exclusion','Exclusion'),('soft','EmoBind'),('known','Given author')]:
                    q=h['levels'][k]
                    rows.append(R(name if k=='local' else '',method,*[F(q[f]) for f in ['fix','spoil','net','final']]))
                if t=='25':rows.append(r'\midrule')
            return rows
        def held_diff(d):
            return [R(name,I(d['newsolver'+t]['diff']['local'],'adjusted'),I(d['newsolver'+t]['diff']['short']),
                      I(d['newsolver'+t]['interaction']),I(d['newsolver'+t]['direct'])) for t,name in M]
        z.update(OtherSolver=held,OtherSolverDiff=held_diff)
    if 'paired_sets' in d:
        def menu(d):
            rows=[]
            for k,label in [('direct','Target query'),('top','All assignments, top'),('marginal','Marginal of menu'),
                             ('raw','Independent'),('norm','Row normalization'),('hard','Best permutation'),('soft','EmoBind'),
                             ('alt_hard',r'Best, log prob.'),('alt_soft',r'Balanced, log prob.')]:
                if k in ('raw','alt_hard'):rows.append(r'\addlinespace[1pt]')
                rows.append(R(label,*[d['paired_sets'][t+key][k] for key in ['fixed','varied'] for t,_ in M]))
            return rows
        z['PairLookup']=menu
    if ok('relink'):
        def factorial(d):
            lines=[]
            for t,m in M:
                a=d['relink'+t];q=a['data']['soft']
                lines.append(R(m,a['unique_cases'],a['n'],*[G(q[k]) for k in ('original','priority','source','both')],
                               I(q['priority_effect']),I(q['identity_effect'])))
            return lines
        z['IdentityRoutes']=factorial
    if ok('peer_case'):
        def counts(d):
            rows=[]
            for t,m in M:
                a=d['peer_case'+t]
                n=int(a['units'])
                v=[int(a[k]['all']) for k in ('pos','neg')]
                rows.append(R(m,n,v[0],n-sum(v),v[1],a['fixed'],*[a[k]['strict'] for k in ['pos','neg']]))
            return rows
        def examples(d):
            import numpy as np
            rows=[]
            for t,m in M:
                a=d['peer_case'+t]
                for k,label in [('pos','Gain'),('neg','Loss')]:
                    if not a[k]['all']:continue
                    b=a[k]['example']
                    assert b['hard']
                    def probs(key):
                        p=b[key]
                        return ' / '.join(F(x*100) for x in p)
                    def name(key):return b['exposures'][np.argmax(b[key])]
                    rows.append(R(m if k=='pos' else '',label,int(b['group'])+1,b['exposures'][b['author']],
                               probs('soft_before'),probs('soft_after'),name('request_old'),name('request_new')))
            return rows
        z.update(PeerCounts=counts,PeerCases=examples)
    return z

"""One bit of valence, three paired comparisons per checkpoint."""
def word_tables_add(ns,d):
    M=ns['MODELS'];F=ns['f'];R=ns['row'];I=ns['interval']
    if not all('word'+t in d for t,_ in M):return {}
    def word_levels(d):
        rows=[]
        for k,name in [('uniform','Uniform'),('verdict','Verdict'),('belief','Certainty'),
                        ('shuffle','Permuted'),('known','Feeling'),('raw','Independent'),('norm','Row'),
                        ('greedy','Greedy'),('hard','Best permutation'),('exclusion','Exclusion'),('soft','EmoBind')]:
            fields=[name]
            for t,_ in M:
                a=d['word'+t]['values'][k]
                if k in ['uniform','verdict','belief','shuffle','known']:fields.append(r'\emph{Given}')
                else:fields.append(F(a['target']))
                fields.extend(F(a[j]) for j in ('fix','spoil','net'))
            if k=='raw':rows.append(r'\midrule')
            rows.append(R(*fields))
        return rows
    def word_tests(d):
        rows=[]
        for k,name in [('known_uniform','Feeling vs.\\ uniform'),('known_shuffle','Feeling vs.\\ permuted'),('soft_raw','Joint vs.\\ independent')]:
            a=[I(d['word'+t]['tests'][k]['net'],'adjusted') for t,_ in M]
            b=[F(d['word'+t]['cross']['tests'][k]['net']['point']) for t,_ in M]
            rows.append(R(name,*a,*b))
        return rows
    def tally(d):
        rows=[]
        for t,name in M:
            a=d['word'+t]
            rows.append(R(name,*[a['negative'][k] for k in ('feeling','verdict','belief')],
                         *a['word_mixture'],a['swappable']))
        return rows
    return dict(WordTab=word_levels,WordDiff=word_tests,WordCount=tally)

"""Three tests from fixed branches. Distinguish item units from alternate views."""
def revision_tables_add(ns,d):
    M=ns['MODELS'];F=ns['f'];D=ns['arnum'];I=ns['interval'];R=ns['row'];G=ns['sig']
    res={}
    groups=[('test','Test'),('valid','New')]
    ok=lambda key:all(key+t in d for t,_ in M)
    if ok('referent'):
        def topic(d):
            rows=[]
            def ran(q):
                return '$['+F(min(x['point'] for x in q))+','+F(max(x['point'] for x in q))+']$'
            for k,name in [('epistemic','Confusion'),('valence','Valence')]:
                for t,n in M:
                    q=d['referent'+t][k]
                    a=q['direct']
                    label=[q[w]['both'] for w in ('raw','norm','hard','exact','soft')]
                    rows.append(R(name if t=='25' else '',n,F(a['negative']),F(a['positive']),int(a['more']),int(a['less']),
                        ran(a['lexical']),ran(a['syntax']),ran(a['side_topic']),
                        F(min(label)),F(max(label))))
            return rows
        res['TopicByWord']=topic
    if ok('marker'):
        def marker(d):
            def iv(f):
                return I(dict(point=f['effect'],ci=f['ci95']))
            out=[]
            for t,n in M:
                for k,lab in [('original','Original'),('indicated','Assigned')]:
                    v=d['marker'+t]['soft'][k]
                    out.append(R(n if k=='original' else '',lab,
                     *[a for what in ('author','final') for a in (
                        G(v[what]['emotion']['effect']),G(v[what]['travel']['effect']),iv(v[what]['difference']))]))
            return out
        def precision(d):
            out=[]
            for t,n in M:
                a=d['marker'+t]
                z=a['sensitivity'];assert z['interior']==10000
                out.append(R(n,*[G(a['soft'][k]['final']['emotion']['effect']) for k in ['error','valid']],G(z['mean']),
                           *['$['+','.join(map(F,z[k]))+']$' for k in ('ci90','ci95')],
                           D(z['critical'],3),'$['+','.join(D(u,3) for u in z['interval_on_interior'])+']$'))
            return out
        res.update(MarkerRows=marker,PrecisionRows=precision)
    if ok('cues'):
        def cues(d):
            rows=[]
            for t,n in M:
                for k,label in [('soft','Inferred'),('true','Given')]:
                    v=d['cues'+t][k];x=v['metrics']
                    rows.append(R(n if k=='soft' else '',label,*[F(x[u]['net']*100) for u in ['uncertain','advice','verdict','emotion','other','all']],
                      I(v['gaps']['all-other']['net']),I(v['gaps']['all-other']['brier'])))
            return rows
        res['JudgeRows']=cues
    if ok('tone'):
        def tones(d):
            rows=[]
            for t,n in M:
                a=d['tone'+t]
                for h,g in [('fixed','Fixed'),('refreshed','Recomputed')]:
                    s=a['all'][h]['soft'];j=a['altered'][h]['soft']
                    rows.append(R(n if h=='fixed' else '',g,a['altered']['n'],I(s['author']['difference']),I(s['final']['difference']),
                                I(j['selected']['difference']),I(j['final']['difference'])))
            return rows
        res['ToneRows']=tones
    if ok('repeatedtest'):
        def delivered(d):
            rows=[]
            for split,label in groups:
                if not ok('repeated'+split):continue
                for t,model in M:
                    a=d['repeated'+split+t]
                    for k,mode in [('complete','Three'),('repeat','Two')]:
                        vals=a[k]['levels']
                        if k=='complete':
                            if rows:rows.append(r'\midrule')
                            fields=[label,model]
                        else:fields=['','']
                        order=['local','full','scalar','partial']
                        rows.append(R(*fields,mode,*[F(vals[m]['accuracy']) for m in order],
                                      *[D(vals[m]['nll'],3) for m in order],*[vals[m]['losses'] for m in order[1:]]))
            return rows
        def distinct(d):
            rows=[]
            for split,label in groups:
                if not ok('repeated'+split):continue
                for t,model in M:
                    b=d['repeated'+split+t]['repeat'];a=b['levels'];z=b['partial_minus']
                    rows.append(R(label,model,a['full']['n'],*[D(a[k]['guarantee'],4) for k in ('full','scalar','partial')],
                        a['scalar']['strict'],a['partial']['strict'],I(z['full']['accuracy']),a['partial']['one']))
            return rows
        res.update(ThirdSender=delivered,ThirdGuarantee=distinct)
    if ok('respondtest'):
        def outcomes(d):
            rows=[]
            for split,label in groups:
                if not ok('respond'+split):continue
                for t,model in M:
                    u=d['respond'+split+t]
                    for g,k in [('Three','complete'),('Two','repeat')]:
                        r=u['values'][k]
                        m=['local','full','row','scalar','partial','given']
                        rows.append(R(label if g=='Three' else '',model if g=='Three' else '',g,
                                      *[F(r[a]['author']) for a in m[:-1]],*[F(r[a]['net']) for a in m]))
            return rows
        def contrast(d):
            rows=[]
            for split,label in groups:
                if not ok('respond'+split):continue
                for t,model in M:
                    z=d['respond'+split+t]['tests']['full_local']
                    rows.append(R(label,model,I(z['net']['interaction'],'adjusted'),
                         I(z['uniform']['interaction']),I(z['priority']['interaction'])))
            return rows
        res.update(RepeatedOutcomes=outcomes,RepeatedContrast=contrast)
    if ok('carriertest'):
        def prices(d):
            rows=[]
            for split,label in groups:
                if not ok('carrier'+split):continue
                for t,name in M:
                    a=d['carrier'+split+t]['peers']
                    c=d['constant'+split+t]['peers']['values']
                    rows.append(R(label,name,a['n'],*[F(c[k]['net']) for k in ('feeling','verdict','belief','neutral','swap')],
                        a['diff_priority'],a['changed'],F(a['adaptive']['point']),I(a['slack'],'adjusted' if split=='valid' else 'ci')))
            return rows
        def limits(d):
            rows=[]
            for split,label in groups:
                if not ok('carrier'+split):continue
                for t,name in M:
                    c=d['constant'+split+t]['peers']['vs']
                    e=d['carrier'+split+t]['peers']
                    rows.append(R(label,name,I(c['neutral'],'adjusted'),I(c['swap'],'adjusted'),I(c['verdict']),I(c['belief']),
                                  F(e['tv']['point'])))
            return rows
        def mainvalue(d):
            rows=[]
            for split,label in groups:
                if not ok('carrier'+split):continue
                for t,name in M:
                    z=d['carrier'+split+t]['peers']
                    rows.append(R(label,name,F(z['assign']['point']),F(z['adaptive']['point']),
                               I(z['slack'],'adjusted' if split=='valid' else 'ci')))
            return rows
        res.update(PairedSignal=prices,SignalDiff=limits,SignalHeadline=mainvalue)
    if ok('fresh'):
        def new_peers(d):
            rows=[]
            for t,name in M:
                x=d['fresh'+t]
                a=x['tests']
                for key,title in [('free_peer','Peers'),('free_method','Method')]:
                    rows.append(R(name if key=='free_peer' else '',title,
                        *[I(a[key][k],'adjusted') for k in ('target','net')],
                        *[G(a[key][k]) for k in ('fix','spoil','accuracy')]))
            return rows
        def new_pairs(d):
            rows=[]
            for t,name in M:
                a=d['fresh'+t]
                rows.append(R(name,*[a['nneg'][k] for k in ('feeling','verdict','belief')],a['swappable'],
                      *[I(a['tests'][k]['net'],'adjusted') for k in ('known_uniform','known_shuffle','bit_method')]))
            return rows
        def details(d):
            rows=[]
            keys=[('raw','Independent'),('short','Joint, no details'),('norm','Row'),('hard','Best permutation'),
                  ('exclusion','Exclusion'),('soft','EmoBind'),('known','Known')]
            for key,title in keys:
                row=[title]
                for t,_ in M:
                    a=d['fresh'+t]['levels']
                    mark=[r'\emph{Given}'] if key=='known' else [F(a['free_'+key]['target'])]
                    row+=mark+[F(a['free_'+key][k]) for k in ('fix','spoil','net','accuracy')]
                rows.append(R(*row))
            return rows
        res.update(NewScores=details,NewSignal=new_pairs,NewPeers=new_peers)
    if ok('crossingoriginal'):
        def flow(d,model='reader'):
            for part,section in [('original','Test'),('valid','New')]:
                if part=='valid' and (model=='other' or not ok('crossingvalid')):continue
                for t,n in M:
                    a=d['crossing'+part+t]
                    label=section if model=='reader' else 'Llama'
                    direction=('3 to 2.5' if t=='25' else '2.5 to 3')
                    yield (label,direction),a,a['experiments'][model]
        def serial(d):
            rows=[]
            for h,p,z in flow(d):
                a=z['levels']
                rows.append(R(*h,str(p['opposing'])+'/'+str(p['pairs']),
                    *[F(a[k]['source']) for k in ('local','full')],
                    *[F(a[k]['net']) for k in ('shuffle','local','row','hard','exclusion','full','known')]))
            return rows
        def serialtest(d):
            return [R(*h,I(a['diff']['known_shuffle']['net'],'adjusted' if h[0]=='New' else 'ci'),
                   I(a['diff']['full_local']['net'],'adjusted' if h[0]=='New' else 'ci'),
                   I(a['diff']['full_shuffle']['net']),p['same_cell'],I(a['diff']['known_equal']['net']))
                   for m in ('reader','other') for h,p,a in flow(d,m)]
        def movement(d):
            rows=[]
            for h,p,z in flow(d):
                j=d['moves'+('original' if h[0]=='Test' else 'valid')+p['reader']]
                rows.append(R(*h,*[j[k] for k in ('n','up','down','positive','zero','negative')],
                    *[F(j[k]) for k in ('increase','decrease','response')]))
            return rows
        res.update(SerialScore=serial,SerialGain=serialtest,SerialAudit=movement)
    if ok('followoriginal'):
        def exact_pair(d):
            rows=[]
            for sample,title in [('original','Test'),('valid','New')]:
                if not ok('follow'+sample):continue
                for t,n in M:
                    z=d['follow'+sample+t]
                    key='adjusted' if sample=='valid' else 'ci'
                    rows.append(R(title,'3 to 2.5' if t=='25' else '2.5 to 3',str(z['differ'])+'/'+str(z['pairs']),
                        *[G(z['diff'][f]['all']) for f in ['forced','free']], I(z['gap']['all'],key),
                        *[G(z['diff'][f]['opposing']) for f in ['forced','free']],I(z['gap']['opposing'])))
            return rows
        res['FollowPair']=exact_pair
    if 'transfer' in d:
        def solver_eight(d):
            rows=[]
            for t,n in M:
                z=d['transfer'][t]['relocation']
                assert len(z['family'])==8 and abs(sum(z['family'])/8-z['actual']['point'])<1e-6
                rows.append(R(n,*[G(x) for x in z['family']]))
            return rows
        res['LlamaFields']=solver_eight
    if 'readpilot' in d:
        def calibrated(d):
            rows=[]
            for t,name in M:
                u=d['readpilot'][t]
                rows.append(R(name,G(u['forecast']['point']),I(u['residual']),*[F(u['new'][k]) for k in
                  ('unweighted','direct','updates','full')],I(u['vs_pooled']['full'])))
            return rows
        res['ReaderRatesTrial']=calibrated
    if ok('cost_revision'):
        def switch_solver(d):
            rows=[]
            for t,name in M:
                a=d['cost_revision'+t]['results']['mixed']
                rows.append(R(name,*[F(a['scores'][k]['net']) for k in ('big_always','updates_weighted',
                    'direct_weighted','confidence_weighted','full_plain','full_weighted')],I(a['diff']['full_plain'],'adjusted')))
            return rows
        res['SolverAccess']=switch_solver
    if ok('ordinaltest') and ok('ordinalvalid'):
        def score_words(d):
            rows=[]
            for j,split in groups:
                for t,name in M:
                    p=d['ordinal'+j+t]['peers']
                    w=p['feeling']
                    z='adjusted' if t=='3' else 'ci'
                    rows.append(R(split if t=='25' else '',name,w['tie'],w['constant'],F(w['bit']),F(w['score']),
                         I(w['gain'],z),I(w['signal'],z),F(p['verdict']['score']),F(p['belief']['score'])))
            return rows
        res['OrderSignal']=score_words
    return res

"""Automatic numerical references for the body. Each reference reads an unrounded aggregate."""
def main_numbers_add(ns,d):
    q={}
    def put(tag,x,n=2):
        z=ns['arnum'](x,n) if not isinstance(x,str) else x
        key='measure'+tag
        assert key not in q and key.isalpha()
        q[key]=lambda d,val=z:[val+'%']
    def ci(tag,a,level):
        assert abs(a['alpha']-(1-level/100))<1e-7
        put(tag,a['point'])
        put(tag+'CI','['+','.join(map(ns['f'],a['adjusted']))+']')
    for k,reader in [('25','First'),('3','Second')]:
        if 'word'+k in d:
            v=d['word'+k]
            for tag,id in [('OneWord','soft_raw'),('Valence','known_uniform'),('Pragmatic','known_shuffle')]:
                ci(tag+reader,v['tests'][id]['net'],100*(1-.05/6))
        if 'sign'+k in d:
            w=d['sign'+k]['edited']
            put('Signed'+reader,w['n'],0)
            ci('Signature'+reader,w['soft']['byline'],98.75)
        if 'referent'+k in d:
            rr=d['referent'+k]['valence']['direct']
            ci('Object'+reader,rr['shift'],98.75)
            put('ObjectRounded'+reader,rr['shift']['point'],0)
            put('TaskBearer'+reader,rr['negative'])
            put('OtherBearer'+reader,rr['positive'])
            put('Positive'+reader,rr['more'],0)
        for sample,tag,p in [('original','Test',95.),('valid','New',98.75)]:
            if 'crossing'+sample+k in d:
                v=d['crossing'+sample+k]
                put('Opposite'+tag+reader,v['opposing'],0)
                if sample=='original':
                    j=d['moves'+sample+k]
                    assert j['down']==j['half']==0
                    for a,b in [('Move','up'),('Hurt','negative'),('Help','positive')]:
                        put(a+reader,j[b],0)
                for a,b in [('full_local','Binding'),('known_shuffle','Owner')]:
                    h=v['experiments']['reader']['diff'][a]['net']
                    if p==95.:
                        put(b+tag+reader,h['point'])
                        put(b+tag+reader+'CI','['+','.join(map(ns['f'],h['ci']))+']')
                    else:ci(b+tag+reader,h,p)
        if 'ordinalvalid'+k in d:
            put('Break'+reader,d['ordinalvalid'+k]['peers']['feeling']['gain']['point'])
        if 'readpilot' in d:
            put('Practice'+reader,d['readpilot'][k]['forecast']['point'])
        if 'newsolver'+k in d:
            ci('Solver'+reader,d['newsolver'+k]['diff']['local'],97.5)
        if 'fresh'+k in d:
            u=d['fresh'+k]['tests']
            ci('NewAuthor'+reader,u['free_method']['target'],99.375)
            ci('NewValue'+reader,u['free_method']['net'],99.375)
            ci('NewWord'+reader,u['bit_method']['net'],100*(1-.05/6))
            put('NewCount'+reader,d['fresh'+k]['nneg']['feeling'],0)
        if 'peer_case'+k in d:
            for key,c in [('pos','Gain'),('neg','Loss')]:
                r=d['peer_case'+k][key]
                put('Cases'+reader+c,r['all'],0)
                if k=='25':
                    b=r['example']
                    put('Case'+c+'Before',100*b['soft_before'][b['author']])
                    put('Case'+c+'After',100*b['soft_after'][b['author']])
        if 'others'+k in d:
            p=d['others'+k]['tests']
            ci('SameInput'+reader,p['2-0raw']['net'],99.375)
            ci('PeerEffect'+reader,p['2-0soft']['target'],99.375)
        if 'repeatedtest'+k in d:
            z=d['repeatedtest'+k]
            a,b=[z[t]['levels'] for t in ['complete','repeat']]
            assert abs(a['local']['accuracy']-b['local']['accuracy'])<1e-7
            put('Single'+reader,a['local']['accuracy'])
            put('Complete'+reader,a['full']['accuracy'])
            put('Repeat'+reader,b['full']['accuracy'])
    if 'sign3' in d and 'others3' in d:
        for tag,v,u in [('NameLevel','sign','edited'),('MethodLevel','others','tests')]:
            def rate(k):
                x=d[v+k][u]
                return x['soft']['byline']['alpha'] if v=='sign' else x['2-0raw']['net']['alpha']
            assert rate('25')==rate('3')
            put(tag,(1-rate('25'))*100,2 if v=='sign' else 3)
    if 'lexlink3' in d:
        a=d['lexlink3']['plain']
        put('Pick',a['wordpick'],0)
        put('Link',a['methods']['soft']['wordsource'],0)
    if 'paired_sets' in d:
        u=d['paired_sets']['3fixed']
        assert u['hard']==u['soft']
        for tag,k in [('Menu','top'),('Paired','n'),('Joint','soft')]:
            put(tag,u[k],0)
    if 'distinction_legacy' in d:
        u=d['distinction_legacy']
        a=[u[k+m]['accuracy'] for k in ['meld','go'] for m in ['25','3']]
        diff=[b['soft']-b['raw'] for b in a]
        put('Lower',min(diff));put('Upper',max(diff))
    if 'criteria_all' in d:
        a=d['criteria_all']['3_3']['move']
        put('BeforeMove',d['criteria_all']['3_3']['number']['gap']['confusion']['point'])
        put('AfterMove',d['criteria_all']['3_3']['period']['gap']['confusion']['point'])
        put('WithinField',a['uniform']['within']['point'])
        put('FixedBias',a['uniform']['constant']['point'])
        put('PriorityPart',a['priority']['point'])
        put('Movement',a['gap']['confusion']['point'])
    if 'transfer' in d:
        a=d['transfer']['3']['relocation']
        put('Forecast',a['prediction'])
        put('HeldSolver',a['actual']['point'])
    for t,n in [('25','First'),('3','Second')]:
        if 'increment'+t in d:
            a=d['increment'+t][t]
            extra=[a[k] for k in ['hundred','round','free']]
            put('MinExtra'+n,min(z['point'] for z in extra))
            put('MaxExtra'+n,max(z['point'] for z in extra))
            put('MaxResidual'+n,max(abs(z['fore']-z['point']) for z in extra))
        if 'corpusmenu'+t in d:
            for k,g in [('meld','Meld'),('go','Go')]:
                put(g+'Menu'+n,d['corpusmenu'+t][k]['compare']['sourcemenu_soft-sourcemenu_raw']['source']['point'])
        if 'temp8'+t in d:
            a=d['temp8'+t]['omissions']
            assert a['robust']['loses']==0 and a['shrink']['loses']==0
            for k,l in [('Protection','balanced'),('Partial','robust'),('Scalar','shrink')]:
                put(k+'Loss'+n,format(int(a[l]['loses']),','))
                put(k+'Strict'+n,format(int(a[l]['strict']),','))
                put(k+'Rate'+n,100*a[l]['strict']/(210*8*7),0)
        if 'cues'+t in d:
            x=d['cues'+t]['soft']['gaps']['all-other']
            put('CueBrier'+n,abs(x['brier']['point'])/100,4)
            put('CueNet'+n,x['net']['point'])
        if 'chat'+t in d:
            z=d['chat'+t]['cells']['0']
            assert z['valid_pairs']==681 and not z['lost_pairs']
            for k,a in [('Local','local'),('Full','full'),('Partial','partial')]:
                put('Chat'+k+n,z['loss'][a],3)
        if 'context'+t in d:
            x=d['context'+t]['go']
            put('Memory'+n,x['emotion']['source_gain']['point'])
            put('Quote'+n,x['quote']['source_gain']['point'])
        if 'followvalid'+t in d:
            x=d['followvalid'+t]
            put('Voluntary'+n,x['diff']['free']['all']['point'])
            put('Follow'+n,x['diff']['forced']['all']['point'])
    return q

"""OpenBookQA. The same anonymous threads, source rules, counterfactual actions, and executed outcomes."""
def bridge_tables_add(ns,d):
    M=ns['MODELS'];F=ns['f'];D=ns['arnum'];I=ns['interval'];R=ns['row'];G=ns['sig']
    res={}
    if not all('book'+t in d and 'reactionfit'+t in d for t,_ in M):return res
    channels=[('feeling','Disappointed'),('other','Unhappy'),('verdict','Incorrect'),('certainty','Uncertain')]
    def put(name,x):
        nx='measure'+name
        assert nx not in res
        res[nx]=lambda d,y=x:[y+'%']
    def primary(z):
        assert abs(z['alpha']-0.05/6)<1e-9
        return I(z,'adjusted')
    def as_swap(a):
        return dict(point=1.5*a['point'],adjusted=[1.5*v for v in a['adjusted']],alpha=a['alpha'])
    def headtohead(d):
        out=[]
        for name,label in [('direct','Direct'),('words','Lexical'),('local','Local'),('row','Row'),('exclusion','Exclude'),('hard','Hard'),('full','EmoBind'),('known','Known')]:
            fields=[]
            for t,m in M:
                v=d['book'+t]['channels']['feeling']
                if name=='direct':
                    fields.extend([r'\emph{No ID}',F(v['direct']['all']['point'])])
                elif name=='words':
                    z=d['terms'+t]['omit']
                    fields.extend([F(z[key]['global']) for key in ['accuracy','net']])
                else:
                    a=v['rules']['omit'][name]
                    fields.extend([r'\emph{Given}' if name=='known' else F(a['author']),F(a['free']['net'])])
            out.append(R(label,*fields))
        return out
    if all('terms'+t in d for t,_ in M):res['OpenBrief']=headtohead
    def overview(d):
        out=[]
        for t,m in M:
            base=d['book'+t]
            assert base['n']==332
            z=base['channels']['feeling'];a=base['anchor'];sub=z['aggregate']['omit']
            out.append(R(m,z['nonconstant'],primary(as_swap(a['change'])),I(a['value']),G(sub['forced']['all']),
                         primary(sub['free']['all']),primary(sub['gap']['all'])))
        return out
    def anchors(d):
        out=[]
        for t,m in M:
            b=d['book'+t];a=b['anchor']
            assert b['solved']-b['drafts']==b['repairs']-b['spoils']
            out.append(R(m,b['drafts'],b['solved'],b['repairs'],b['spoils'],F(b['uniform']),
                       a['allowed'],F(a['none']),F(a['actual']),I(a['omit']),I(a['within'])))
        return out
    def partition(d):
        out=[]
        for t,m in M:
            b=d['book'+t];a=b['anchor']
            x=b['channels']['feeling']['aggregate']['omit']
            for k,l in [('validation','Validation'),('test','Test')]:
                out.append(R(m if k=='validation' else '',l,G(a['split'][k]),G(a['over_perm'][k]),
                         *[G(x[h]['splits'][k]) for h in ('forced','free','gap','direct')]))
        return out
    def comparisons(d):
        rows=[]
        for t,m in M:
            b=d['book'+t];a=b['anchor']
            s=b['channels']['feeling']['rules']['omit']
            z=b['channels']['feeling']
            for name,l in [('random','Random'),('local','Local'),('row','Row'),('hard','Hard'),
                           ('exclusion','Exclusion'),('full','EmoBind'),('known','Known')]:
                h=s[name]
                rows.append(R(m if name=='random' else '',l,(r'\emph{Given}' if name=='known' else F(h['author'])),F(h['forced']['net']),F(h['free']['net']),
                   F(h['forced']['opp']),F(h['free']['opp']),F(h['free']['repair']),F(h['free']['spoil'])))
            if t=='25':rows.append(r'\addlinespace[2pt]')
        return rows
    def variants(d):
        out=[]
        for k,name in channels:
            for t,m in M:
                a=d['book'+t]['channels'][k];z=a['aggregate']['omit']
                y=a['rules']['omit']
                assert a['nonconstant']+a['positive']+a['all_negative']==332
                out.append(R(name if t=='25' else '',m,a['negative'],a['nonconstant'],
                       F(y['local']['author']),F(y['full']['author']),F(a['direct']['all']['point']),
                       G(z['forced']['all']),G(z['free']['all']),G(z['free']['opp']),
                       G(a['aggregate']['complete']['free']['all'])))
        return out
    def checks(d):
        out=[]
        for t,m in M:
            a=d['book'+t]['channels']['feeling'];s=a['aggregate']['omit']
            out.append(R(m,F(a['direct']['opp']['point']),*[I(s[k]['all']) for k in ('direct','hard','exclusion','known')]))
        return out
    def forecasts(d):
        out=[]
        for k,name in channels:
            for t,m in M:
                b=d['reactionfit'+t][k];a=b['score']
                out.append(R(name if t=='25' else '',m,*[D(z,3) for z in b['scale']],
                   *[D(a[h]['point'],3) for h in ('zero','full','fitted')],
                   *[G(a[h]) for h in ('forced','expected','observed')]))
        return out
    def errs(d):
        out=[]
        for t,m in M:
            a=d['reactionfit'+t]['feeling']['score']
            err=[]
            for k in ['over_zero','over_full']:
                z=a[k]
                assert abs(z['alpha']-0.0125)<1e-9
                err.append('$'+D(z['point'],3,True)+r'\, ['+','.join(D(v,3) for v in z['adjusted'])+']$')
            out.append(R(m,*err,I(a['gap'])))
        return out
    for t,n in [('25','First'),('3','Second')]:
        b=d['book'+t];x=b['channels']['feeling'];a=b['anchor'];s=x['aggregate']['omit']
        put('OpenN'+n,str(x['nonconstant']))
        put('OpenSwap'+n,F(1.5*a['change']['point']))
        for name,z in [('OpenChange',a['change']),('OpenValue',a['value']),('OpenWithin',a['within']),
                       ('OpenDirect',s['direct']['all']),('OpenGain',s['free']['all']),
                       ('OpenFollow',s['forced']['all']),('OpenGap',s['gap']['all'])]:
            put(name+n,D(z['point'],2,False))
        for name,z in [('OpenJoint','full'),('OpenLocal','local')]:
            put(name+n,F(x['rules']['omit'][z]['author']))
        for h,key in enumerate(('One','Two')):
            put('Scale'+key+n,D(d['reactionfit'+t]['feeling']['scale'][h],2))
        for h,tag in [('zero','None'),('full','All'),('fitted','Scaled')]:
            put('Loss'+tag+n,D(d['reactionfit'+t]['feeling']['score'][h]['point'],3))
    res.update(OpenPaired=overview,OpenAnchor=anchors,OpenSplits=partition,OpenScores=comparisons,
               OpenChecks=checks,OpenVariants=variants,OpenScales=forecasts,OpenErrors=errs)
    if all('relay'+t in d for t,_ in M):
        def relay(d):
            out=[]
            for k,l in [('fixed','With judgments'),('alone','Reaction alone')]:
                for t,m in M:
                    a=d['relay'+t][k]['omit'];b=a['improvement']
                    out.append(R(l if t=='25' else '',m,*[G(a[name]['swap']) for name in ['local','row','hard','exclusion','full','known']],
                          I(b['swap'],'adjusted' if k=='fixed' else 'ci')))
            return out
        def separate(d):
            out=[]
            for c,l in [('omit','Two'),('complete','Three')]:
                for t,m in M:
                    a=d['relay'+t]['fixed'][c];b=a['improvement']
                    out.append(R(l if t=='25' else '',m,F(a['local']['identification']),F(a['full']['identification']),
                          G(b['symmetric']),G(b['residual']),I(b['swap'],'adjusted' if c=='omit' else 'ci')))
            return out
        for t,n in [('25','First'),('3','Second')]:
            a=d['relay'+t]['fixed']['omit']
            for nm,k in [('Local','local'),('Joint','full'),('Gain','improvement')]:
                put('Relay'+nm+n,F(a[k]['swap']['point']))
        res.update(RelayEffect=relay,RelayShift=separate)
    if all('anchorvalue'+t in d for t,_ in M):
        def decisions_given(d):
            out=[]
            for t,m in M:
                a=d['anchorvalue'+t]
                assert a['total']==332 and a['mixed']==d['book'+t]['channels']['feeling']['nonconstant']
                assert abs(a['gain']['alpha']-.05/4)<1e-7 and abs(a['interaction']['alpha']-.05/4)<1e-7
                out.append(R(m,F(a['hits']['stance']),*[F(a['net'][x]) for x in
                         ('omitted','stance','local','hard','full','known')],I(a['gain'],'adjusted'),I(a['interaction'],'adjusted')))
            return out
        def controls_given(d):
            rows=[]
            for t,m in M:
                a=d['anchorvalue'+t]
                rows.append(R(m,*[G(x) for k in ['gain','interaction'] for x in a[k]['splits']],I(a['stance']),I(a['vs_missing'])))
            return rows
        res.update(DecisionsGiven=decisions_given,ControlsGiven=controls_given)
        for tag,end in [('25','First'),('3','Second')]:
            put('WithVerdicts'+end,F(d['anchorvalue'+tag]['gain']['point']))
    if all('terms'+t in d for t,_ in M):
        def terms(d):
            out=[]
            for k,l in [('omit','Two'),('complete','Three')]:
                for t,m in M:
                    a=d['terms'+t][k]
                    out.append(R(l if t=='25' else '',m,*[F(a[z][p]) for z in ['accuracy','net'] for p in ('word','global','model','joint')],I(a['over_terms'])))
            return out
        res.update(TopicTerms=terms)
    if all('swapfit'+t in d for t,_ in M):
        def alternatives(d):
            rows=[]
            for t,m in M:
                scores=d['swapfit'+t]['loss']
                rows.append(R(m,*[D(scores[k],3) for k in ['half','pooled','matrix','direct','wording','verdict','certainty','other','exchanges']]))
            return rows
        def comparison(d):
            rows=[]
            for t,m in M:
                changes=d['swapfit'+t]['gain']
                def display(x):return '$'+D(x['point'],3,True)+r'\, ['+','.join(D(z,3) for z in x['ci'])+']$'
                rows.append(R(m,*[display(changes[k]) for k in ['half','pooled','matrix','direct']]))
            return rows
        res.update(OpenAlternatives=alternatives,OpenPredictors=comparison)
    if all('trace'+t in d for t,_ in M):
        groups=[('randomized','Random'),('selected','Routed'),('corrections','Net')]
        def trace_rows(d):
            rows=[]
            for t,m in M:
                stats=d['trace'+t]
                for target,label in groups:
                    c=stats['treatments'];p=stats['mappings'][target]
                    rows.append(R(m,label,*[G(c[k][target]) for k in ['swap','names','speech','scramble']],
                               primary(c['contrast'][target]),G(p['first']),G(p['reverse']),I(p['gap'])))
            return rows
        def trace_checks(d):
            rows=[]
            for t,m in M:
                a=d['trace'+t]
                rows.append(R(m,a['pairs'],a['groups'],a['masks'],F(a['changed']),a['n_calls'],a['probes'],
                              D(100*a['maxerr'],4),D(100*a['maxnorm'],4)))
            return rows
        res.update(TraceRows=trace_rows,TraceDesign=trace_checks)
        for (t,_),post in zip(M,('First','Second')):
            a=d['trace'+t]['treatments']
            put('Trace'+post,G(a['contrast']['randomized']))
            put('TraceRounded'+post,D(a['contrast']['randomized']['point'],0))
            put('Routed'+post,G(a['contrast']['selected']))
            put('DeltaTrace'+post,G(a['contrast']['corrections']))
    if all('actpath'+t in d and 'readpath'+t in d for t,_ in M):
        def cache_rows(d):
            out=[]
            for group,label in [('go','GoEmotions'),('meld','MELD'),('report','Report'),('decision','OpenBookQA')]:
                for t,m in M:
                    x=d['actpath'+t] if group=='decision' else d['readpath'+t][group]['emotion']
                    out.append(R(label if t=='25' else '',m,G(x['change']),
                         *[G(x[j]) for j in ('name_first','rest_first','name_second','rest_second')],
                         G(x['name']),G(x['rest']),I(x['gap'],'adjusted' if group=='decision' else 'ci')))
            return out
        def cache_quote(d):
            rows=[]
            for g,l in [('go','GoEmotions'),('meld','MELD'),('report','Report')]:
                for t,m in M:
                    h=d['readpath'+t][g]
                    x=h['quote']
                    rows.append(R(l if t=='25' else '',m,G(x['change']),G(x['name']),G(x['rest']),I(x['gap']),I(h['emotion']['mi']),I(x['mi'])))
            return rows
        res.update(CachePaths=cache_rows,CacheCompare=cache_quote)
        for (t,_),post in zip(M,('First','Second')):
            for g,r in [('Decision',d['actpath'+t]),('Retrieval',d['readpath'+t]['go']['emotion'])]:
                for what,var in [('Name','name'),('Rest','rest'),('Total','change')]:
                    put('Cache'+g+what+post,G(r[var]))
    if all('predicted'+t in d for t,_ in M):
        def ci_log(x,key='ci'):
            return '$'+D(x['point'],4,True)+r'\, ['+','.join(D(y,4) for y in x[key])+']$'
        def score_rows(d):
            v=[]
            for t,m in M:
                c=d['predicted'+t]
                for lab,label in [('balanced','All'),('private','Private')]:
                    x=c['levels'][lab];b=x['means']
                    v.append(R(m,label,*[D(b[k],4) for k in ('uniform','local','half','top','means','joint','project')]))
            return v
        def score_effects(d):
            v=[]
            for t,m in M:
                c=d['predicted'+t]
                for lab,label in [('balanced','All'),('private','Private')]:
                    x=c['levels'][lab]
                    v.append(R(m,label,*[ci_log(x['gain'][k],'adjusted' if lab=='private' else 'ci') for k in ('joint','project')],
                               ci_log(x['joint_minus_project_loss'])))
            return v
        def bound_rows(d):
            v=[]
            for t,m in M:
                c=d['predicted'+t]
                for p in c['constants']:
                    v.append(R(m,p['count'],D(c['author'],4),D(p['bound'],4),D(p['cert']['point'],4),
                               D(p['drift'],4,True),ci_log(p['actual']),str(p['bad'])+'/'+str(p['panels'])))
            return v
        res.update(ScoreRows=score_rows,ScoreEffects=score_effects,ScoreBounds=bound_rows)
        for (t,_),post in zip(M,('First','Second')):
            vals=d['predicted'+t]
            put('HoldoutMixed'+post,str(vals['mixed']))
            for k,l in [('joint','Joint'),('project','Projected')]:
                put(l+'ScoreGain'+post,D(vals['levels']['private']['gain'][k]['point'],4))
    if all('residual'+t in d for t,_ in M):
        def risk_rows(d):
            for k,name in [('bits','Statements'),('private','Logits')]:
                for t,m in M:
                    r=d['residual'+t]
                    a=r['forecasts'][k];z=a['delta']
                    yield R(name if t=='25' else '', 'Qwen3' if t=='25' else 'Qwen2.5',
                            D(a['base'],4),D(a['plus'],4),I(z,'adjusted' if k=='bits' else 'ci'),
                            *[D(x,4) for x in a['brier']],I(a['brier_delta']))
        def risk_decisions(d):
            for t,m in M:
                r=d['residual'+t]
                yield R('Qwen3' if t=='25' else 'Qwen2.5',m,*[F(r['net'][k]) for k in ['none','local','full','known']],
                        I(r['gain']),I(r['signed']))
        def risk_counts(d):
            for t,m in M:
                a,b,c,v=d['residual'+t]['cells']
                assert sum(a)==sum(c)==498 and sum(b)==sum(v)==d['residual'+t]['validation_err']
                for i in range(4):
                    assert a[i]==sum(c[2*i:2*i+2]) and b[i]==sum(v[2*i:2*i+2])
                yield R('Qwen3' if t=='25' else 'Qwen2.5',*[str(w)+' of '+str(n) for w,n in zip(v,c)])
        res.update(RiskForecast=lambda d:list(risk_rows(d)),RiskReplies=lambda d:list(risk_decisions(d)),RiskTraining=lambda d:list(risk_counts(d)))
    if all('precision'+t in d for t,_ in M):
        def precision_rows(d):
            for task,label in [('read','Retrieval'),('act','Request')]:
                for t,m in M:
                    a=d['precision'+t][task]
                    assert a['units']==40 and a['spots']==80
                    for code,loc in [('swap','Swap'),('names','Names'),('body','Text minus random')]:
                        q=a[code]
                        yield R(label if code=='swap' else '',m if code=='swap' else '',loc,F(q['original']),F(q['fp32']),I(q['change']))
        res['HigherPrecision']=lambda d:list(precision_rows(d))
        for task,label in [('read','Read'),('act','Act')]:
            put('Float'+label, D(max(d['precision'+t][task]['max'] for t,_ in M)*100,5))
        for (t,m),seq in zip(M,('First','Second')):
            u=d['context'+t]['audit']
            put('ReadCheck'+seq,D(u['maxdev']*100,2))
            put('ReadMedian'+seq,D(u['dev'][1]*100,2))
            put('ReadCount'+seq,str(u['n_audit']))
    if all('addressed'+t in d for t,_ in M):
        def role_rows(d):
            lab=[('speaker','Experiencer'),('object','Answer owner'),('request','Free request')]
            for t,m in M:
                a=d['addressed'+t]
                assert a['n']==166 and a['mixed']==a['one']+a['two']
                for k,l in lab:
                    v=a['diagnostics']['known'][k]
                    b=v['components']
                    yield R(m if k=='speaker' else '',l,*[G(b[x]) for x in ['position','source','owner','nuisance']],
                            *[I(b[j],'adjusted' if k=='request' else 'ci') for j in ['own','addressed']])
        def role_questions(d):
            for t,m in M:
                a=d['addressed'+t]
                for k,label in [('speaker','Experiencer'),('object','Answer owner'),('request','Free request')]:
                    r=a['diagnostics']['known'][k]
                    yield R(m if k=='speaker' else '',label,*[F(r['author'][0]),F(r['author'][1]),F(r['owner'][1])],
                           *[G(u) for v in r['frame'] for u in v])
        def role_news(d):
            for t,m in M:
                a=d['addressed'+t]
                for k,l in [('local','Local'),('row','Row'),('hard','Hard'),('exclusion','Exclusion'),('full','Joint'),('known','Known')]:
                    z=a['diagnostics'][k]
                    yield R(m if k=='local' else '',l,F(z['authorship']),G(z['selectivity']),
                        *[G(z[i]['components'][h]) for i in ['speaker','object','request'] for h in ('own','addressed')])
        def role_compare(d):
            for t,m in M:
                a=d['addressed'+t]
                for j,k in enumerate(('own','addressed')):
                    r=a['changes']['full_local'][k]
                    yield R(m if j==0 else '',('Me','You')[j],I(r['request'],'adjusted'),
                        I(r['target']),I(r['corrections']),I(r['mixed']))
        def role_controls(d):
            for t,m in M:
                for j,k in enumerate(('own','addressed')):
                    r=d['addressed'+t]['changes']
                    yield R(m if j==0 else '',('Me','You')[j],
                        *[I(r[h][k]['corrections']) for h in ['full_hard','full_exclusion','known_random','known_full']])
        for key,func in [('WhoFeels',role_rows),('WhoChecks',role_questions),('WhoRelay',role_news),('WhoContrast',role_compare),('WhoControls',role_controls)]:
            res[key]=lambda d,fn=func:list(fn(d))
        for (t,m),seq in zip(M,('First','Second')):
            a=d['addressed'+t]
            z=a['diagnostics']['known']
            put('IdentifyRole'+seq,I(z['selectivity'],'adjusted'))
            put('RoleOppose'+seq,F(z['request']['components']['addressed']['point']))
            put('RoleAgree'+seq,F(z['request']['components']['own']['point']))
            put('RoleMixed'+seq,str(a['mixed']))
            put('RoleFirst'+seq,str(a['one']))
            for code,label in [('own','Me'),('addressed','You')]:
                put('Gain'+label+seq,F(a['changes']['full_local'][code]['request']['point']))
                put('Net'+label+seq,F(a['changes']['full_local'][code]['corrections']['point']))
    if 'outside' in d:
        order=[('given','With judgments'),('free','Reactions only')]
        def given_results(d,kind):
            out=[]
            for k,title in order:
                for j,r in [('qwen','Qwen2.5'),('llama','Llama')]:
                    v=d['outside']['stats'][k][j]
                    pre=[title if j=='qwen' else '',r]
                    act='adjusted' if k=='given' and j=='llama' else 'ci'
                    z=v['rules']
                    if kind=='swap':
                        out.append(R(*pre,I(z['known']['swap'],act),*[F(z[q]['swap']['point']) for q in
                           ('local','row','hard','exclusion','full')],I(v['shift'],act)))
                    elif kind=='net':
                        out.append(R(*pre,*[F(z[q]['net']['point']) for q in ('known','random','local','row','hard','exclusion','full')],
                                     I(v['correct']),I(v['net'])))
                    else:
                        out.append(R(*pre,*[D(q,3) for q in v['coeff']],*[D(100*v['errors'][q]['point'],3)
                            for q in ['zero','follow','slope']],*[G(v[q]) for q in ['follow','predicted','net']]))
            return out
        for key,label in [('OtherReceiver','swap'),('CrossCorrection','net'),('OtherSlopes','slope')]:
            res[key]=lambda d,v=label:given_results(d,v)
        put('OtherMixed',str(d['outside']['mixed']))
        v=d['outside']['stats']['given']['llama']
        for n,u in [('Named',v['rules']['known']['swap']),('Restored',v['shift']),('Net',v['net'])]:
            put('Other'+n,F(u['point']))
            put('Other'+n+'Limits',ns['endpoints'](u,'adjusted' if 'adjusted' in u else 'ci'))
    if all('common'+t in d for t,_ in M):
        def common_cases(d):
            for t,m in M:
                r=d['common'+t]
                for u,new in enumerate(('Brief','Explicit')):
                    for w,where in enumerate(('Left','Right')):
                        for h,query in enumerate(('Who','Check')):
                            z=r['cells'][str(u)+str(h)+str(w)]
                            yield R(m if not (u+w+h) else '',new if not (w+h) else '',where if not h else '',query,
                                F(z['hit']['point']),*[G(z[k]) for k in ('full','name','rest','gap','text','rnd')],I(z['tc']))
        def common_diff(d):
            for t,m in M:
                v=d['common'+t]
                def display(z):return '$'+D(z['point'],3,True)+r'\, ['+','.join(D(z0,3) for z0 in z['ci'])+']$'
                yield R(m,*[primary(v['main']['gap'][k]) for k in ('goal','syntax','format')],display(v['ratio']))
        def common_key(d):
            for t,m in M:
                a=d['common'+t]['check']
                for p,stat in enumerate(('gap','tc')):
                    yield R(m if p==0 else '',('Rest $-$ names','Text $-$ random')[p],
                       *[G(a[stat][name]) for name in ('brief','long','left','right','first','reverse')])
        for label,fn in [('CommonCases',common_cases),('CommonContrast',common_diff),('CommonKeys',common_key)]:
            res[label]=lambda d,f=fn:list(f(d))
        for (t,_),post in zip(M,('First','Second')):
            r=d['common'+t]
            for word,k in [('Task','goal'),('Delimit','syntax'),('Key','format')]:
                put('Shared'+word+post,G(r['main']['gap'][k]))
            for idnum,nm in enumerate(['Read','Act']):
                a=r['summary'][str(idnum)]
                for name in ('name','rest','tc','gap','full'):
                    put('Shared'+nm+name.capitalize()+post,G(a[name]))
    if all('publiccases'+t in d for t,_ in M):
        cases=[u for t,m in M for u in d['publiccases'+t]['examples']]
        def first_case(flag):return min([u for u in cases if u['sign']==flag],key=lambda v:(v['group'],v['mask'],v['model']))
        def public(d):
            a=[]
            for k,n in [('better','Higher'),('worse','Lower'),('unchanged','Equal'),('unanimous','Unanimous')]:
                fields=[]
                for t,m in M:
                    w=d['publiccases'+t]['cells'][k]
                    fields.extend([w['count'],w['higher'],w['flat'],w['lower'],G(w['mass'])])
                a.append(R(n,*fields))
            return a
        res['CorrectionPaths']=public
        for f,word,which in [(1,'Help',('25',182,2)),(-1,'Harm',('3',176,1))]:
            u=first_case(f)
            assert (u['model'],u['group'],u['mask'])==which and u['minority']==which[2]
            assert u['bits'][which[2]]==[1,1,1] and u['old'][1]==1 and u['new'][1]==0
            assert sum(max(i-j,0) for i,j in zip(u['new'],u['old']))==0
            assert abs(u['id'][0]-100/3)<1e-6 and u['id'][1]==100
            put('Public'+word+'Group',str(u['group']))
            for h,p in enumerate(['From','To']):
                put('Public'+word+p,D(u['choice'][h][1],3))
    if all('fair'+t in d for t,_ in M):
        def compared(d):
            out=[]
            head=headtohead(d)
            for a,i in enumerate(head):
                lab,tail=i.split(' & ',1)
                n=3 if a in (0,1,7) else 15
                if lab in ('Local','Known'):out.append(r'\midrule')
                if lab=='EmoBind':lab=r'\textbf{EmoBind}'
                out.append(lab+' & '+str(n)+' & '+tail)
                if a==2 and all('headings'+t in d for t,_ in M):
                    fields=[]
                    for t,m in M:
                        z=d['headings'+t]['free']['fallback']
                        fields.extend([F((z['hidden']+2*z['visible'])/3),F(z['net'])])
                    out.append(R('Fill',15,*fields))
                if a!=0:continue
                for k,l in [('direct','Match first'),('identify','Ask ID')]:
                    fields=[]
                    for t,m in M:
                        z=d['fair'+t]['policies'][k]
                        fields.extend([F(z['author']) if k=='identify' else r'\emph{No ID}',F(z['net'])])
                    out.append(R(l,15,*fields))
            return out
        def fairtable(d):
            out=[]
            for t,m in M:
                v=d['fair'+t];z=v['policies']
                for k,a in [('direct','Match first'),('identify','Ask ID')]:
                    p=z[k]
                    out.append(R(m if k=='direct' else '',a,D(v['tokens'][k],0),F(p['net']),I(p['gap'],'adjusted'),
                          G(p['gap_mixed']),G(p['gap_equal']) if k=='direct' else '0.00',
                          *[G(x) for x in p['splits']]))
                out.append(R('',r'EmoBind',D(v['tokens']['full'],0),F(z['full']['net']),*(['0.00']*5)))
                if t=='25':out.append(r'\addlinespace')
            return out
        def authorbudget(d):
            out=[]
            for t,m in M:
                z=d['fair'+t]['policies']
                for k,l in [('single','Match once'),('identify','Ask ID'),('probability','Ask ID, soft')]:
                    p=z[k]
                    out.append(R(m if k=='single' else '',l,F(p['author']) if k!='single' else r'\emph{No ID}',
                          I(p['bindgap']) if k!='single' else r'\emph{No ID}',F(p['net']),I(p['gap'])))
            return out
        def verdict_rows(d):
            out=[]
            for k,lab in [('local','Local, verdict'),('full','EmoBind, verdict')]:
                fields=[]
                for t,_ in M:
                    a=d['book'+t]['channels']['verdict']['rules']['omit'][k]
                    fields.extend([F(a['author']),F(a['free']['net'])])
                out.append(R(lab,15,*fields))
            return out
        res.update(FairHead=compared,FairTable=fairtable,FairAuthor=authorbudget,VerdictRows=verdict_rows)
        for t,seq in [('25','First'),('3','Second')]:
            for k,l in [('direct','Match'),('identify','Ask')]:
                put('Fair'+l+seq,D(d['fair'+t]['policies'][k]['gap']['point'],2,True))
    if all('headings'+t in d for t,_ in M):
        def coverage_summary(d):
            out=[]
            for t,m in M:
                z=d['headings'+t]
                for k,label in [('local','Local'),('fallback','Fill'),('row','Row'),('full','EmoBind'),('known','Known')]:
                    p=z['free'][k];u=z['given'][k]
                    out.append(R(m if k=='local' else '',label,F(p['hidden']),F(p['visible']),
                              *[G(x['over'][a]) for x in [p,u] for a in ['hidden','visible','all']]))
                if t=='25':out.append(r'\addlinespace')
            return out
        def fill_compare(d):
            out=[]
            for t,m in M:
                z=d['headings'+t]
                for w,label in [('free','Reactions alone'),('given','With judgments')]:
                    out.append(R(m if w=='free' else '',label,*[I(z[w]['fallback']['versus'][a]) for a in ['hidden','visible','all']]))
            return out
        res.update(HeadingParts=coverage_summary,FillCompare=fill_compare)
        for t,seq in [('25','First'),('3','Second')]:
            for k,l in [('hidden','Hidden'),('visible','Visible')]:
                put('Heading'+l+seq,F(d['headings'+t]['free']['full']['over'][k]['point']))
    if all('near'+t in d for t,_ in M):
        def proximity(d):
            out=[]
            for t,m in M:
                group=d['near'+t];v=group['policies'];a=v['local']
                out.append(R(m,group['mixed'],F(a['author']),F(v['full']['author']),I(a['idchange'],'adjusted'),
                          F(a['net']),F(v['full']['net']),I(a['delta'],'adjusted')))
            return out
        def nearby_rules(d):
            out=[]
            for t,m in M:
                group=d['near'+t];v=group['policies']
                for k,label in [('direct','Match first'),('local','Local'),('row','Row'),('greedy','Greedy'),
                                ('hard','Hard'),('full','EmoBind'),('known','Known')]:
                    z=v[k]
                    out.append(R(m if k=='direct' else '',label,F(z['author']) if k!='direct' else r'\emph{No ID}',
                          F(z['positive']),F(z['negative']),F(z['net']),I(z['delta'],'adjusted' if k=='local' else 'ci'),
                          *[G(x) for x in z['split']]))
                if t=='25':out.append(r'\addlinespace')
            return out
        res.update(NearLabels=proximity,NearRules=nearby_rules)
        for j,seq in [(0,'Before'),(1,'After')]:put('Near'+seq,D(d['near25']['similarity'][j],3))
        for t,seq in [('25','First'),('3','Second')]:
            z=d['near'+t]['policies']['local']
            put('NearGain'+seq,D(z['delta']['point'],2,True))
            put('NearID'+seq,D(z['idchange']['point'],2,True))
    if all('center'+k+t in d for k in ['masked','complete'] for t,_ in M):
        def centered(d):
            out=[]
            for t,m in M:
                for key,lab in [('masked','One missing'),('complete','All visible')]:
                    a=d['center'+key+t]
                    for h,l in [('free','Alone'),('given','Given')]:
                        z=a[h];c='adjusted' if key=='masked' else 'ci'
                        out.append(R(m if h=='free' and key=='masked' else '',lab if h=='free' else '',l,G(z['actual']),
                                I(z['flat']),I(z['coupling'],c),z['eligible'],I(z['within'])))
                if t=='25':out.append(r'\addlinespace')
            return out
        def combined(d):
            out=[]
            for t,m in M:
                b=d['book'+t];z=b['channels']['feeling']
                q=z['aggregate']['omit'];c=d['centermasked'+t]['free']
                fields=[as_swap(b['anchor']['change']),d['anchorvalue'+t]['gain'],q['forced']['all'],
                          q['free']['all'],c['flat'],q['gap']['all']]
                intervals=[x['ci' if i in [2,4] else 'adjusted'] for i,x in enumerate(fields)]
                if t=='3':out.append(r'\addlinespace')
                out.append(R(m,*[G(x) for x in fields]))
                out.append(R('Interval',*['$['+','.join(map(F,lr))+']$' for lr in intervals]))
            return out
        res.update(SwapValue=centered,OpenCentered=combined)
        for t,seq in [('25','First'),('3','Second')]:put('OpenCount'+seq,str(d['book'+t]['channels']['feeling']['nonconstant']))
        for t,seq in [('25','First'),('3','Second')]:
            for h,label in [('free','Free'),('given','Fixed')]:
                p=d['centermasked'+t][h]
                put('Signal'+label+seq,D(p['coupling']['point'],2,True))
                put('Null'+label+seq,D(p['flat']['point'],2,True))
    if 'centerexternalll' in d and all('centernear'+t in d for t,_ in M):
        def extended(d):
            out=[]
            for v,t,m,l in [('near','25','Qwen2.5','Related'),('near','3','Qwen3','Related'),
                       ('external','ll','Llama','Masked')]:
                for h,s in [('free','Alone'),('given','Given')]:
                    if h=='given' and v=='near':continue
                    z=d['center'+v+t][h]
                    out.append(R(m,l,s,z['n'],G(z['actual']),I(z['flat']),I(z['coupling'],'adjusted' if v=='near' else 'ci')))
            return out
        res.update(SwapExtend=extended)
    if all('late'+t in d for t,_ in M):
        def late_reader(d):
            out=[]
            for t,m in M:
                z=d['late'+t];assert z['calls']==15936 and z['n']==166
                for h,label in [('check','Check'),('keep','Accept'),('interaction','Half difference')]:
                    a=z[h]
                    out.append(R(m if h=='check' else '',label,*[G(a[n]) for n in ['swap','name','text','random']],
                              I(a['effect'],'adjusted'),G(a['first']),G(a['reverse']),I(a['keygap'])))
                if t=='25':out.append(r'\addlinespace')
            return out
        res['LateDecision']=late_reader
        for t,seq in [('25','First'),('3','Second')]:
            z=d['late'+t]
            for mode,label in [('check','Check'),('keep','Keep'),('interaction','Half')]:
                put('Late'+label+seq,D(z[mode]['effect']['point'],2,True))
            put('LateBoth'+seq,str(z['both']))
            put('LateCache'+seq,D(z['probe'],3))
            put('LateNorm'+seq,D(z['norm'],3))
    if all('goalexact'+t in d for t,_ in M):
        def goal_precision(d):
            out=[]
            for t,m in M:
                r=d['goalexact'+t]
                assert r['comparisons']==7968 and r['total']==39840
                for j,(label,k) in enumerate([('Original',None),('Both','twin'),('Single','single')]):
                    z=r[k] if k else d['late'+t]
                    assert z['n']==166
                    out.append(R(m if not j else '',label,*[I(z[b]['effect'],'adjusted') for b in ['check','keep','interaction']],z['both']))
                if t=='25':out.append(r'\addlinespace')
            return out
        def goal_shift(d):
            out=[]
            for t,m in M:
                r=d['goalexact'+t]
                out.append(R(m,*[I(r[b]['interaction']) for b in ['precision','wording']],D(r['mean'],5),D(r['peak'],5),
                             r['disagreements'],D(r['single']['norm'],5)))
            return out
        res.update(GoalPrecision=goal_precision,GoalShift=goal_shift)
        for t,seq in [('25','First'),('3','Second')]:
            r=d['goalexact'+t]
            for k,lab in [('check','Check'),('keep','Keep'),('interaction','Half')]:
                put('Focused'+lab+seq,D(r['single'][k]['effect']['point'],2,True))
            put('FocusedBoth'+seq,str(r['single']['both']))
            put('FocusedPeak'+seq,D(r['peak'],5))
    if 'transport3' in d and 'transport25' in d:
        def risk_transfer(d,first=True):
            rows=[]
            for i,(c,key) in enumerate([('Alone','free'),('Given','given')]):
                if i:rows.append(r'\addlinespace')
                for t,nm in M+[('ll','Llama')]:
                    if 'transport'+t not in d:continue
                    z=d['transport'+t][key]
                    def fp(k):return F(z[k]['point'])
                    if first:
                        rows.append(R(c,nm,*[fp(k) for k in ('skill','s1','s2','forecast','observed')],I(z['diff']),fp('net'),fp('net_observed')))
                    else:
                        rows.append(R(c,nm,*[fp(k) for k in ('risk0','riskFollow','riskFit','risk')],I(z['vs0']),I(z['vsFollow']),I(z['net_difference'])))
            return rows
        res.update(LinkTest=lambda d:risk_transfer(d),LinkRisk=lambda d:risk_transfer(d,False))
        for t,nm in [('25','First'),('3','Second'),('ll','Other')]:
            if 'transport'+t not in d:continue
            for case,title in [('free','Alone'),('given','Given')]:
                for k,label in [('forecast','Pred'),('observed','Truth'),('net','Expect'),('net_observed','Real')]:
                    put('Link'+label+title+nm,F(d['transport'+t][case][k]['point']))
    if 'firstgroup' in d:
        def firstrows(d):
            a=d['firstgroup']['3']
            out=[]
            for i,name in enumerate(('Morgan','Riley','Taylor')):
                out.append(R(name,*[F(a['logits'][i][j]) for j in (0,2)],F(a['adjusted'][i][1]),
                       *[F(v) for v in a['choose'][i]]))
            return out
        res['FirstRows']=firstrows
        for k in ('local','joint','gain'):
            put('Example'+k.title(),F(d['firstgroup']['3'][k]))
    return res

"""Chronological conversations. Speaker multiplicities are used only after scoring."""
def social_table_add(ns,d):
    M=ns['MODELS'];F=ns['f'];D=ns['arnum'];I=ns['interval'];R=ns['row'];G=ns['sig']
    if not all('chat'+t in d for t,_ in M):return {}
    def loss(a):
        return D(a,3)
    def ci(a):
        return '$'+D(a['point'],3,True)+r'\, ['+','.join(D(x,3) for x in a['adjusted'])+']$'
    def strata(d):
        out=[]
        for t,m in M:
            b=d['chat'+t]['cells']
            for n in ('1','2','3','0'):
                a=b[n]
                out.append(R(m if n=='1' else '',n if n!='0' else 'All',a['n'],*[loss(a['loss'][u]) for u in ('local','full','partial')],
                     a['active'],a['valid_pairs'],a['lost_pairs'],a['full_lost_pairs'],a['lost_all'],a['below_local'],a['lost_singles']))
            if t=='25':out.append(r'\addlinespace[2pt]')
        return out
    def controls(d):
        out=[]
        for t,m in M:
            b=d['chat'+t];v=b['cells']['0']
            out.append(R(m,ci(v['comparisons']['partial_full']),ci(v['comparisons']['partial_local']),
                 *[loss(b['calibration'][u]['loss']) for u in ('local','full','partial')]))
        return out
    def top(d):
        out=[]
        for t,m in M:
            a=d['chat'+t]['cells']['0']
            out.append(R(m,*[F(a[k][u]) for k in ('acc','priority') for u in ('local','row','hard','full','partial')]))
        return out
    out=dict(ChatStrata=strata,ChatControls=controls,ChatTop=top)
    for (t,n),post in zip(M,['First','Second']):
        cell=d['chat'+t]['cells']['0']
        for k,key in [('FullLoss','full_lost_pairs'),('PartialLoss','lost_pairs'),('Strict','active')]:
            out['measureChat'+k+post]=lambda d,x=cell[key]:[str(x)+'%']
    if all('share'+t in d and 'sharearc'+t in d for t,_ in M):
        rules=[('local','Local'),('full','Full'),('pair','Pair'),('two','Count'),('scalar','Offset'),('share','Weighted')]
        def chatshare(d):
            a=[]
            for t,m in M:
                v=d['share'+t]
                for k,n in rules:
                    x=v['rules'][k]
                    ci='$'+D(x['all_multi'],3,True)+r'\, ['+','.join(D(r,3) for r in x['multi_ci'])+']$'
                    if k=='local':ci='$0.000$'
                    a.append(R(m if k=='local' else '',n,loss(x['loss']),ci,x['pair_hurt'],x['multi_hurt'],
                               x['single_author_hurt'],x['single_losses'],loss(x['floor']),x['strict'],x['no_bound']))
                if t=='25':a.append(r'\addlinespace[2pt]')
            return a
        def arcshare(d):
            a=[]
            for t,m in M:
                v=d['sharearc'+t]['fitted']
                for k,n in rules:
                    x=v['repeat'][k];z=v['complete'][k]
                    a.append(R(m if k=='local' else '',n,loss(z['nll']),z['whole'],z['strict'],loss(x['nll']),
                         x['brief'],x['whole'],x['strict'],x['fail'],D(x['floor'],4),F(100*x['acc'])))
                if t=='25':a.append(r'\addlinespace[2pt]')
            return a
        out.update(ShareDeli=chatshare,ShareRepeat=arcshare)
        for (t,m),post in zip(M,['First','Second']):
            v=d['sharearc'+t];r=v['fitted']['repeat'];z=d['share'+t]
            for name,a in [('FullFailures',r['full']['whole']),('PartialFailures',r['pair']['whole']),
                    ('WeightedFails',r['share']['whole']),('WeightedStrict',r['share']['strict']),
                    ('OffsetStrict',r['scalar']['strict']),('CountStrict',r['two']['strict']),
                    ('ChatFloor',z['rules']['share']['strict']),('ChatScale',D(z['adjusted_scale'],3)),
                    ('ChatFitFloor',z['calibrated_strict']),('ShareScale',D(v['fit'],2))]:
                out['measure'+name+post]=lambda d,x=a:[str(x)+'%']
    if 'sharecase' in d:
        def numeric(d):
            rows=[]
            for name in ['counter','first']:
                for tag,model in M:
                    v=d['sharecase'][tag][name]
                    key=str(v['triple'])+'/'+str(v['delivery'])
                    source=','.join(str(int(y)) for y in v['true'])
                    rows.append(R(model,key,source,*[D(y,4) for y in v['minima']],D(v['threshold'],5),
                          *[D(y,6,True) for y in v['effect'][1]],
                          D(v['effect'][3][2],6,True),D(v['floor'][3],6,True)))
                if name=='counter':rows.append(r'\midrule')
            return rows
        out['PriorityExamples']=numeric
        def trace(d):
            a=d['sharecase']['3']['first'];rows=[]
            for i,y in enumerate(a['local']):
                rows.append(R(i+1,*[D(v,6) for v in y],*[D(v,6) for v in a['pred'][i]]))
            return rows
        out['FirstScores']=trace
    return out

"""Three comparable budgets. No runtime estimates from sequence lengths."""
def cost_table_add(ns,d):
    M=ns['MODELS'];F=ns['f'];D=ns['arnum'];I=ns['interval'];R=ns['row']
    if not all('peercost'+t in d and 'cost'+t in d and 'corpusmenu'+t in d for t,_ in M):return {}
    def tok(x):return format(int(D(x,0)),',')
    def cost(d):
        rows=[]
        for arm,tag in [('updates','Updates'),('menu','Menu'),('binary','Binary'),('panel','Direct'),('calibrated','Risk')]:
            a=[d['cost'+t][k][arm] for k in ('reports','arc') for t,m in M]
            assert len(set(x['calls'] for x in a))==1
            rows.append(R(tag,a[0]['calls'],*[tok(x['tokens']) for x in a]))
        return rows
    def peers(d):
        rows=[]
        for k,l in [('neither','Brief only'),('target','Target'),('both','Peers')]:
            v=[d['peercost'+t][k] for t,m in M]
            assert len(set(x['count'] for x in v))==1 and all(x['scorecalls']==24 for x in v)
            rows.append(R(l,v[0]['count'],24,*[tok(x[y]) for x in v for y in ('messages','scoring','total')]))
        return rows
    def directions(d):
        rows=[]
        for group,corpus in [('meld','MELD'),('go','GoEmotions')]:
            for t,m in M:
                a=d['corpusmenu'+t][group];b=a['metrics'];v=d['cost'+t]['corpus'][group]
                assert v['source']['calls']==v['label']['calls']==9
                rows.append(R(corpus if t=='25' else '',m,tok(v['source']['tokens']),tok(v['label']['tokens']),
                    *[F(b[k][0]) for k in ('sourcemenu_raw','sourcemenu_soft','labelmenu_raw','labelmenu_soft','both_soft')],
                    I(a['compare']['sourcemenu_soft-sourcemenu_raw']['source'])))
        return rows
    return dict(ScoringCosts=cost,PeerCosts=peers,ChoiceCosts=directions)

"""Validation-only forecasts and separate controls with observed link scores."""
FORECAST_PAGE=r"""\appendixtop{%
\subsection{How much does the masking rule alone predict?}
\label{app:forecastbench}
\compacttables\renewcommand{\columnspace}{1.1pt}
\partstable{llrrrrrrrrrrrr}{%
 & & \multicolumn{4}{c}{All headings visible} & \multicolumn{4}{c}{One heading missing} & \multicolumn{4}{c}{Two headings missing}\\
 \cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}
 Setting & Reader & Ideal & Fit & Product & Actual & Ideal & Fit & Product & Actual & Ideal & Fit & Product & Actual
}{\ForecastCoverage}{%
\textbf{Predicted and observed changes in swap response on OpenBookQA, in percentage points.}\label{tab:benchmarkforecast}
Alone uses reactions. Given adds verdicts and certainty. Related groups the same questions by topic within each split and uses reactions alone. We average over all placements of missing headings, possible dissenters and both reaction counts.}
\partstable{llrrrrrrrr}{%
 & & \multicolumn{4}{c}{Actual minus Product, by source (pp)} & \multicolumn{3}{c}{Request error} & Reduction\\
 \cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(l){10-10}
 Input & Reader & ID & Swap & Cov. & Names & Product & Scores & Matrix & Product minus Scores
}{\ForecastTerms}{%
\textbf{One missing heading in the original groups.}\label{tab:forecastterms}
The first four terms sum to the residual before rounding. Request error is squared Euclidean distance between predicted and observed changes in choice probabilities times 100, centered over possible dissenters. The last column gives a paired reduction and descriptive 95\% interval.}
}

\paragraph{Ideal identification.}
Suppose every visible heading is correctly linked. With $h>0$ headings missing, Local guesses among three names and a joint rule guesses among the $h$ unused names. The expected numbers of correct links are $3-h+h/3$ and $3-h+1$. Averaging over masks gives $S(I)/3$ for one omission and $S(I)/6$ for two, using the validation swap response $S(I)$. With all headings visible the ideal rules agree.

\paragraph{Validation forecasts.}
Let $p_g$ denote the identification gain, $s_g$ the signed swap response and $a_g$ its change under joint attribution in triple $g$. Fit carries over $\bar a_v$ from validation. Product uses $1.5\bar p_v\bar s_v$. Both use 166 validation triples under the corresponding mask and grouping. Llama inherits the Qwen2.5 estimates. We reuse the 166 test triples for these retrospective comparisons.

\paragraph{Residuals.}
On test triples $t$, changes in the two means contribute
\[
  1.5(\bar p_t\bar s_t-\bar p_v\bar s_v).
\]
ID and Swap split this term at the midpoints of the two means. Cov.\ adds $1.5\operatorname{Cov}_t(p,s)$. Names averages $a_g-1.5p_gs_g$, the deviation from uniform relabeling.

\paragraph{Individual predictions.}
Scores uses additional information, the change $D_g$ in the group's attribution matrix. For count $k$ it predicts $Q_{gk}D_gJ$ by $\sigma_k\bar S_{v,k}D_gJ$. Matrix uses $\bar Q_{v,k}D_gJ$. Neither observes the test choices. We refit on each of 10,000 paired draws, resampling the two splits independently.

\paragraph{Interpretation.}
With one missing heading, Ideal fits the original groups closely but overpredicts the shift on related questions. Across the 24 overlapping settings, mean absolute errors are \measureBenchMeanIdeal{}, \measureBenchMeanFit{} and \measureBenchMeanProduct{}~pp for Ideal, Fit and Product. The two fitted predictions are close.
"""
def forecast_table_add(g,d):
    if 'forecastbench' not in d:return {}
    F=g['f'];R=g['row'];I=g['interval'];D=g['arnum']
    root=d['forecastbench']
    modes=[('original','free','Alone'),('original','given','Given'),('near','free','Related')]
    readers=list(g['MODELS'])+[('ll','Llama')]
    roles={'25':'First','3':'Second','ll':'Other'}
    out={}
    def put(label,a):
        name='measureBench'+label
        assert name not in out
        out[name]=lambda d,x=F(a):[x+'%']
    def chunks():
        for group,channel,setting in modes:
            for t,reader in readers:
                if t=='ll' and group=='near':continue
                cells=root[t][group][channel]
                assert set(cells)=={'0','1','2'}
                yield group,channel,setting,t,reader,cells
    def predictions(d):
        rows=[]
        for group,channel,setting,t,reader,cells in chunks():
            if rows and t=='25':rows.append(r'\addlinespace[2pt]')
            data=[]
            for h,factor in [('0',0.),('1',1/3),('2',1/6)]:
                z=cells[h]
                assert abs(z['ideal']['point']-factor*z['validation_swap']['point'])<1.e-7
                assert abs(z['product']['point']-.015*z['validation_id']['point']*z['validation_swap']['point'])<1.e-7
                data.extend(F(z[k]['point']) for k in ('ideal','fit','product','actual'))
            rows.append(R(setting if t=='25' else '',reader,*data))
        return rows
    def residuals(d):
        rows=[]
        for group,channel,setting,t,reader,cells in chunks():
            if group=='near':continue
            if rows and t=='25':rows.append(r'\addlinespace[2pt]')
            x=cells['1'];risk=x['risk'];gain=x['score_gain']['product']
            delta=[x['split'][k]['point'] for k in ['id','swap','cov','names']]
            assert abs(sum(delta)-x['actual']['point']+x['product']['point'])<1.e-7
            assert abs(risk['product']['point']-risk['with_scores']['point']-gain['point'])<1.e-7
            rows.append(R(setting if t=='25' else '',reader,*['$'+D(u,3,True)+'$' for u in delta],
                          *[F(risk[k]['point']) for k in ['product','with_scores','with_matrix']],I(gain)))
        return rows
    out.update(ForecastCoverage=predictions,ForecastTerms=residuals)
    for k in ('ideal','fit','product'):
        errors=[abs(x['residual'][k]['point']) for *_,cells in chunks() for x in cells.values()]
        assert len(errors)==24
        put('Mean'+k.title(),sum(errors)/len(errors))
    for group,channel,setting,t,reader,cells in chunks():
        tag={'Alone':'','Given':'Given','Related':'Near'}[setting]
        x=cells['1']
        for k in ('ideal','fit','product','actual'):put(tag+k.title()+roles[t],x[k]['point'])
        if setting=='Alone':
            for k,lab in [('product','Risk'),('with_scores','Scores'),('with_matrix','Matrix')]:
                put(lab+roles[t],x['risk'][k]['point'])
    return out

"""Small displays built directly from fixed outcomes for attribution and decision."""
def attr_table_add(g,d):
    if 'modaltest' not in d:return {}
    M=g['MODELS'];F=g['f'];I=g['interval'];D=g['arnum'];R=g['row'];G=g['sig']
    out={}
    def put(k,a):out['measure'+k]=lambda d:[str(a)+'%']
    for i,j in [('original','One'),('full','Both')]:
        z=d['modaltest'][i]['item']
        put('Flip'+j,z['positive']['count'])
        put('Back'+j,z['negative']['count'])
    def modal(d):
        x=d['modaltest']
        return [R(text,axis,z['positive']['n'],*[z[j]['count'] for j in ['positive','negative','same','ties']],I(z['changed']),I(z['net']),I(z['probability']))
                for k,text in [('original','Original'),('full','Both codes')]
                for h,axis in [('item','Problem'),('reaction_swap','Condition')]
                for z in [x[k][h]]]
    def alt(d):
        return [R(m,I(d['headings'+t]['free']['fallback']['versus']['all']),
                  I(d['book'+t]['channels']['verdict']['aggregate']['omit']['free']['all']))
                for t,m in M]
    def precise(d):
        return [R(m,*[I(z[b]['interaction']) for b in ['precision','wording']],D(z['mean'],5),D(z['peak'],5),
                  z['disagreements'],D(1.e6*z['single']['norm'],2)) for t,m in M for z in [d['goalexact'+t]]]
    def practical(d):
        rows=[]
        for t,m in M:
            r=d['sharearc'+t]['fitted']['repeat']
            s=d['share'+t]['rules']
            for a,label in [('full','Full'),('pair','Pair'),('share','Weighted')]:
                v,w=r[a],s[a]
                rows.append(R(m if a=='full' else '',label,D(v['nll'],3),v['whole'],v['strict'],D(v['floor'],4),D(w['loss'],3),w['pair_hurt'],w['multi_hurt'],w['single_author_hurt']))
            if t=='25':rows.append(r'\addlinespace')
        return rows
    for t,j in [('25','First'),('3','Second')]:
        book=d['book'+t]['channels']
        put('QuestionGain'+j,F(book['feeling']['aggregate']['omit']['free']['all']['point']/3))
        put('VerdictGain'+j,F(book['verdict']['aggregate']['omit']['free']['all']['point']))
        put('FillDiff'+j,F(d['headings'+t]['free']['fallback']['versus']['all']['point']))
        x=d['sharearc'+t]['fitted']['repeat']['share']
        put('RepeatPositive'+j,x['strict'])
        put('RepeatFloor'+j,D(x['floor'],4))
        put('RepeatImprovement'+j,D(x['shift'],4))
    if 'decisionbounds' in d:
        def accounting(d):
            ans=[]
            for case,name in [('free','Reactions'),('given','Judgments')]:
                for t,m in M+[('ll','Llama')]:
                    z=d['decisionbounds'][t][case]['local']
                    ans.append(R(name if t=='25' else '',m,*[I(z[v]) for v in ('target','solver','net')],*[G(z[v]) for v in ('accuracy','lower','upper')]))
                if case=='free':ans.append(r'\addlinespace')
            return ans
        out['DecisionValue']=accounting
        def chain(d):
            rows=[]
            for t,m in M:
                f=d['book'+t]['channels']
                z=d['decisionbounds'][t]['free']['local']
                acc=dict(point=z['accuracy']['point'],ci=[u/3 for u in f['feeling']['aggregate']['omit']['free']['all']['adjusted']])
                cells=[d['fair'+t]['policies']['local']['bindgap'], f['feeling']['aggregate']['omit']['free']['all'], acc,
                   d['headings'+t]['free']['fallback']['versus']['all'], d['centermasked'+t]['free']['flat'], f['verdict']['aggregate']['omit']['free']['all']]
                rows.append(R(m,*[G(y) for y in cells]))
                rows.append(R('Interval',*[g['endpoints'](y,'adjusted' if i==1 else 'ci') for i,y in enumerate(cells)]))
                if t=='25':rows.append(r'\addlinespace')
            return rows
        out['AttributionResults']=chain
        for t,j in [('25','First'),('3','Second')]:
            for u,l in [('target','Target'),('solver','Fresh')]:
                put('Gain'+l+j,D(d['decisionbounds'][t]['free']['local'][u]['point'],2,True))
    out.update(StrictModal=modal,MatchedLabels=alt,ShiftPrecise=precise,Practical=practical)
    return out

"""Within-polarity contrasts and checks on alternative readings."""
def appraisal_table_add(g,d):
    if 'appraisal' not in d:return {}
    M=g['MODELS'];F=g['f'];R=g['row'];I=g['interval'];G=g['sig'];D=g['arnum']
    a=d['appraisal']
    out={}
    def put(name,x):out['measure'+name]=lambda d:[str(x)+'%']
    for t,j in [('25','First'),('3','Second')]:
        x=a[t]['overall']
        for k,c,u in [('Agency','mean','responsibility'),('RoleGoal','contrast','goal'),('RoleNeg','negative','goal'),('RolePos','positive','goal'),('PosCheck','positive','check'),('NegCheck','negative','check')]:
            put(k+j,D(x[c][u]['point'],2,True))
        v=a[t]['matched']['restricted']['both']
        put('ProxyN'+j,v['count'])
        if v['point'] is not None:put('ProxyMean'+j,D(v['point'],2,True))
    def items(d):
        labels=(('check','Check'),('accept','Accept'),('goal','Goal'),('responsibility','Responsibility'),
                ('unfavorable','Evaluation'),('uncertain','Confidence'),('inclined','Advice'),('error','Error'))
        return [R(l,*[G(a[t]['overall'][v][k]) for t,m in M for v in ['negative','positive','mean','contrast']])
                for k,l in labels]
    def effects(d):
        return [R(m,*[I(z['overall'][c][k],'adjusted') for c,k in [('mean','responsibility'),('contrast','goal')]],
                  *[G(z['codes'][h]['contrast']['goal']) for h in ['A','B']],*[I(z['overall'][v]['goal']) for v in ['negative','positive']])
                for t,m in M for z in [a[t]]]
    def words(d):
        rows=[]
        for v,words in [('negative',[('guilty','sad'),('ashamed','upset'),('remorseful','unhappy'),('regretful','disappointed')]),
                       ('positive',[('proud','happy'),('proud','pleased'),('accomplished','delighted'),('triumphant','glad')])]:
            if rows:rows.append(r'\addlinespace')
            for j,pair in enumerate(words):
                x=[a[t]['words'][v][str(j)] for t,m in M]
                rows.append(R(*pair,x[0]['check']['n'],*[y for z in x for y in (G(z['responsibility']),G(z['check']),G(z['accept']),I(z['goal']))]))
        return rows
    def matches(d):
        return [R(m if case=='all' else '',l,s['negative']['count'],s['positive']['count'],s['both']['pairs'],
                *[I(s[v]) if s[v].get('point') is not None else r'\emph{No pairs}' for v in ('negative','positive','both')])
                for t,m in M for case,l in [('all','All'),('restricted','Matched')] for s in [a[t]['matched'][case]]]
    def reg(d):
        rows=[]
        for t,m in M:
            for case,l in [('same','Same'),('cross','Other')]:
                z=a[t]['ridge'][case]
                rows.append(R(m if case=='same' else '',l,
                    *[F(z['models'][u]['rmse']['point']) for u in ['controls','responsibility','polarity','full']],
                    *[I(z['difference'][u]) for u in ['controls-responsibility','polarity-full']]))
        return rows
    out.update(AppraiseItems=items,AppraiseEffects=effects,AppraiseWords=words,AppraiseMatches=matches,AppraiseErrors=reg)
    return out

"""Tables for the CommonsenseQA evaluation. The paper controls which run is audited."""
CQ_PAGE=r"""\appendixtop{%
\section{Attributing open-ended reviews on CommonsenseQA}
\label{app:commonsense}
\compacttables\renewcommand{\columnspace}{1.3pt}
\partstable{llrrrrrrrrr}{%
 & & \multicolumn{5}{c}{Reviews from the other model} & \multicolumn{4}{c}{Mean input tokens per triple}\\
 \cmidrule(lr){3-7}\cmidrule(lr){8-11}
 Reader & Prompt & Unique & Empty & Words & Long (\%) & Cue (\%) & Links & Priority & Total & Direct
}{\CQReviews}{%
\textbf{Review generation and cost.}\label{tab:cqreviews}
Each row covers 1,221 reviews. Words is the mean length. Long gives the percentage exceeding twelve words. Cue measures the percentage containing a listed expression. Total combines the link and priority queries. Direct uses a separate set of calls.}
\partstable{lrrrrrr}{%
 & \multicolumn{4}{c}{Replacing every draft} & \multicolumn{2}{c}{Emotional prompt, one replacement per triple}\\
 \cmidrule(lr){2-5}\cmidrule(l){6-7}
 Reader & Draft & New & Fixed & Lost & Link accuracy gain (pp) & Net gain per 100 requests
}{\CQPrimary}{%
\textbf{Prespecified comparisons with independent attribution.}\label{tab:cqprimary}
Draft and New count correct answers out of 1,221. Fixed counts wrong answers corrected and Lost counts new errors if every draft is replaced. The last two columns compare EmoBind with Local on all 407 triples, using two-sided 98.75\% paired intervals across four primary contrasts.}
}

\paragraph{What is attributed?}
We take all five-option validation questions in CommonsenseQA \citep{talmor-etal-2019-commonsenseqa}. We sort identifiers by a seeded hash and group consecutive questions in threes. No normalized question stem is shared with the ARC or OpenBookQA items used here. Each source is the question behind a review. One model writes all three reviews in separate calls. Source accuracy therefore measures question recovery. We do not infer which model wrote a review.

\paragraph{Drafts and replacements.}
Qwen2.5-1.5B-Instruct drafts each answer. When Qwen2.5-7B-Instruct reads, Qwen3-8B writes, and conversely. We disable thinking for Qwen3. In an independent call the reader also solves each question without seeing the draft or comments. The largest logit over the five answer letters determines each solution. Only offline evaluation uses the key.

\paragraph{Paired prompts.}
The writer sees the stem, options and proposed answer. We vary the request between E and F in the following instruction.

\decisioncard{reviewblue}{Review instruction}{
Write your \textbf{emotional reaction to} or \textbf{factual assessment of} the proposed answer in one brief sentence. Refer to the subject in your own words. Do not quote an option, give a recommendation or include a name. Use at most twelve words.}

Each call contains just one bold phrase, E or F, without the connecting word. We decode greedily for up to 32 tokens, collapse whitespace and mark empty texts as \texttt{[empty]}. We retain every reply regardless of length, wording or correctness. No heading or emotion label is supplied.

\paragraph{Expression counts.}
We count whole words ignoring case. The list is \emph{feel, feels, feeling, felt, happy, unhappy, excited, worried, anxious, relieved, glad, sad, angry, surprised, satisfied, pleased, disappointed, frustrated, puzzled, confused, curious, delighted, amazed}. This check describes word use. E and F denote instructions throughout.

\paragraph{Inference.}
\CQRecord{} We recorded the protocol before generating drafts. We resample whole triples 10,000 times with seed 27123109, pairing all policies and both prompts. The four primary intervals use a Bonferroni correction.
\appendixtop{%
\subsection{Recovering the question and choosing a replacement}
\label{app:cqpolicies}
\compacttables\renewcommand{\columnspace}{1pt}
\partstable{llrrrrrrrr}{%
 & & \multicolumn{4}{c}{E. Emotional reaction} & \multicolumn{4}{c}{F. Factual assessment}\\
 \cmidrule(lr){3-6}\cmidrule(l){7-10}
 Reader & Policy & ID & Target & Net & Gap & ID & Target & Net & Gap
}{\CQPolicies}{%
\textbf{One request per triple.}\label{tab:cqpolicies}
ID measures the percentage of reviews linked to the correct question. Target weights the same links by review priority. Net gives expected corrections minus new errors per 100 requests. Bold identifies the highest displayed Net among alternatives without privileged links. Gap subtracts each policy's Net from EmoBind. The E comparison against Local uses Table~\ref{tab:cqprimary}'s interval. Other intervals are descriptive 95\% paired intervals.}
\partstable{llrrrrrrr}{%
 & & \multicolumn{2}{c}{Direct} & \multicolumn{2}{c}{Local} & \multicolumn{2}{c}{EmoBind} & Known minus Uniform\\
 \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-9}
 Reader & Prompt & Fixed & Lost & Fixed & Lost & Fixed & Lost & Net difference
}{\CQActions}{%
\textbf{Components of net corrections per 100 requests.}\label{tab:cqactions}
The last column gives the value of review priority when the correct links are supplied, with descriptive 95\% paired intervals.}
}

\paragraph{Two judgments.}
Given only unsigned reviews, we ask \emph{Which review most warrants checking the answer again?} Averaging aligned probabilities over three rotations gives $t$. For each of nine pairs we ask \emph{Could this review refer to a proposed answer to this question?} We average Yes log odds over both codes.

\paragraph{Shared scores.}
Local, Row and EmoBind take column winners on raw, row normalized and balanced scores respectively. Greedy repeatedly removes the best pair's row and column. Hard maximizes total score over permutations. Ties split equally. Link matrix $W$ gives expected net corrections $Y^\top Wt$.

\paragraph{Other inputs.}
Lexical uses cosine similarity on binary indicators of lowercase words of three or more letters. Lexical and Known, which supplies true links, use three calls. Uniform selects randomly without calls. Direct chooses freely from named questions and unsigned reviews across seven layouts and three rotations each. Direct and the pairwise rules use 21 calls excluding drafting, writing and solving.
\appendixtop{%
\subsection{Pairing reviews with priorities}
\label{app:cqpairing}
\compacttables\renewcommand{\columnspace}{1.3pt}
\partstable{llrrr}{%
 Reader & Prompt & Joint gain over Local & Permuted & Pairing
}{\CQDecomposition}{%
\textbf{Where does a difference in net corrections arise?}\label{tab:cqdecomp}
Permuted averages all six assignments of priority. Pairing subtracts this average from the observed gain. The E gain uses the primary interval. The other intervals are descriptive 95\% paired intervals.}
\partstable{lrrrrrrrrr}{%
 & \multicolumn{4}{c}{Crossed gains} & \multicolumn{3}{c}{E minus F} & \multicolumn{2}{c}{Interaction}\\
 \cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}
 Reader & $v_{EE}$ & $v_{EF}$ & $v_{FE}$ & $v_{FF}$ & Total & Priority & Links & Nonzero & Mean
}{\CQCross}{%
\textbf{Exchanging priorities across prompts.}\label{tab:cqcross}
The first index chooses links and the second priority. Total is $v_{EE}-v_{FF}$. Nonzero counts absolute interactions above $10^{-10}$ on the probability scale among 407 triples. Intervals use 97.5\% coverage for two readers.}
\partstable{llrrrrrrr}{%
 & & \multicolumn{4}{c}{First 200 triples} & \multicolumn{3}{c}{Remaining 207 triples}\\
 \cmidrule(lr){3-6}\cmidrule(l){7-9}
 Reader & Prompt & ID (pp) & Value & Fit & Product & Actual & Error of Fit & Actual minus Product
}{\CQPrediction}{%
\textbf{Predicting the pairing term.}\label{tab:cqforecast}
ID is the gain in link accuracy. Value compares Known to Uniform. Actual includes its interval against zero. All changes on this page except ID use net corrections per 100 requests. Intervals are descriptive 95\% paired intervals.}
}

\paragraph{A common ordering.}
Let $D_a$ denote the difference between EmoBind and Local link matrices for prompt $a$. We align reviews by question only for these diagnostics. Write $u=\mathbf1/3$. Permuting priorities gives $Y^\top D_a u$ on average. The pairing term is $g_a=Y^\top D_a(t_a-u)$.

\paragraph{Changing the instruction.}
Equation~\eqref{eq:routes} separates the change in joint gain using the midpoints of $D$ and $t$ across E and F. To test whether the two parts work better together, set $v_{ab}=Y^\top D_a t_b$. The interaction is
\[
 \tfrac12(v_{EE}+v_{FF}-v_{EF}-v_{FE}).
\]
We specified this diagnostic after viewing the generated reviews and before retrieving reader judgments. Crossing instructions requires the true pairing.

\paragraph{Forecast.}
Write $p=\operatorname{tr}(D_a)/3$ and $b=Y^\top(t_a-u)$. Averaging over simultaneous row and column permutations of $D_a$ gives $1.5p(I-\mathbf1u^\top)$. Thus the mean pairing term under relabeling is $1.5pb$. Product uses $1.5\bar p\bar b$ and Fit uses $\bar g_a$ from the first 200 triples. The product of means is a prediction on new triples. We independently resample the two partitions 10,000 times with seed 27123110.

\paragraph{Reproduction.}
The anonymous \texttt{openbook.py} checks the archived scores against prompt hashes and recomputes the estimates. Supplying the original validation file also verifies question order, prompts and keys.
"""

def cq_table_add(g,d):
    source='commonsense' if 'commonsense' in d else 'devicepilot' if 'devicepilot' in d else None
    if source is None:return {}
    F=g['f'];R=g['row'];I=g['interval'];D=g['arnum'];G=g['sig']
    M=g['MODELS'];root=d[source]
    assert set(root)=={'25','3'} and [k for k,_ in M]==['25','3']
    out={}
    record=('These tables use the main evaluation.' if source=='commonsense' else
            'These tables give a preliminary replay of the planned comparisons.')
    out['CQRecord']=lambda d,q=record:[q+'%']
    settings=[('affect','E'),('assess','F')]
    rules=[('random','Uniform',0),('lexical','Lexical',3),('direct','Direct',21),
           ('local','Local',21),('row','Row',21),('greedy','Greedy',21),
           ('hard','Hard',21),('full','EmoBind',21),('known','Known',3)]
    def put(k,v,plus=True):
        key='measureCQ'+k
        assert key not in out
        out[key]=lambda d,x=D(v,2,plus):[x+'%']
    def eq(x,y):
        assert abs(x-y)<1.e-7,(x,y)
    def check(a,alpha=.05):
        assert a['n']==407 and a['draws']==10000
        if alpha!=.05:
            eq(a['alpha'],alpha)
            return I(a,'adjusted')
        return I(a)
    for t,tag in [('25','First'),('3','Second')]:
        r=root[t]
        assert r['n']==407 and r['expert']-r['draft']==r['better']-r['worse']
        assert 0<=r['draft']<=1221 and 0<=r['expert']<=1221
        assert r['draft']==root['25']['draft']
        for setting,prefix in [('affect',''),('assess','Fact')]:
            z=r[setting];p=z['policies']
            assert set(p)=={i for i,_,_ in rules}
            assert z['priority_calls']==3 and z['topic_calls']==18 and z['direct_calls']==21
            eq(z['priority_tokens']+z['topic_tokens'],z['total_tokens'])
            eq(z['gain']['point'],p['local']['delta']['point'])
            eq(z['gain']['point'],z['flat']['point']+z['interaction']['point'])
            eq(z['known']['point'],p['known']['net']-p['random']['net'])
            for key,v in p.items():
                eq(v['net'],v['fixed']-v['lost'])
                eq(v['delta']['point'],p['full']['net']-v['net'])
                if key!='direct':
                    eq(v['idchange']['point'],p['full']['author']-v['author'])
                    assert -1.e-7<=v['author']<=100+1.e-7 and -1.e-7<=v['target']<=100+1.e-7
            for label,field in [('ID',p['local']['idchange']),('Gain',p['local']['delta']),
                                ('Direct',p['direct']['delta']),('Hard',p['hard']['delta']),
                                ('Greedy',p['greedy']['delta']),('Pairing',z['interaction'])]:
                put(prefix+label+tag,field['point'])
            for rule,title in [('local','Local'),('full','Joint'),('direct','Base')]:
                put(prefix+title+'Net'+tag,p[rule]['net'],False)
                if rule!='direct':put(prefix+title+'ID'+tag,p[rule]['author'],False)
        put('Cross'+tag,r['cross']['interaction']['point'])
    def reviews(d):
        rows=[]
        for t,name in M:
            for k,title in settings:
                z=root[t][k];a=z['reports']
                assert a['n']==1221
                assert all(0<=a[i]<=1221 for i in ('unique','empty','over','affect'))
                rows.append(R(name if k=='affect' else '',title,a['unique'],a['empty'],F(a['length']),
                              F(100*a['over']/a['n']),F(100*a['affect']/a['n']),
                              *[D(z[h+'_tokens'],1) for h in ('topic','priority','total','direct')]))
        return rows
    def primary(d):
        rows=[]
        for t,name in M:
            a=root[t];v=a['affect']['policies']['local']
            rows.append(R(name,*[a[i] for i in ('draft','expert','better','worse')],
                          check(v['idchange'],.05/4),check(v['delta'],.05/4)))
        return rows
    def policies(d):
        rows=[]
        for t,name in M:
            if rows:rows.append(r'\midrule')
            for key,title,count in rules:
                fields=[]
                assert count==(0 if key=='random' else 3 if key in ('lexical','known') else 21)
                for k,_ in settings:
                    p=root[t][k]['policies']
                    z=p[key]
                    raw=[v['net'] for i,v in p.items() if i not in ('known','full')]
                    best=F(max(raw))
                    net=F(z['net'])
                    if key not in ('known','full') and net==best:net=r'\textbf{'+net+'}'
                    if key=='direct':fields.extend([r'\emph{No ID}',r'\emph{No ID}'])
                    else:fields.extend([F(z['author']),F(z['target'])])
                    gap=check(z['delta'],.05/4 if k=='affect' and key=='local' else .05)
                    if key=='full':
                        eq(z['delta']['point'],0.)
                        gap=F(z['delta']['point'])
                    fields.extend([net,gap])
                rows.append(R(name if key=='random' else '',title,*fields))
        return rows
    def actions(d):
        rows=[]
        for t,name in M:
            for k,title in settings:
                z=root[t][k]
                rows.append(R(name if k=='affect' else '',title,*[F(z['policies'][i][j])
                              for i in ('direct','local','full') for j in ('fixed','lost')],check(z['known'])))
        return rows
    def decomp(d):
        rows=[]
        for t,name in M:
            for k,title in settings:
                z=root[t][k]
                rows.append(R(name if k=='affect' else '',title,check(z['policies']['local']['delta'],
                               .05/4 if k=='affect' else .05),check(z['flat']),check(z['interaction'])))
        return rows
    def cross(d):
        rows=[]
        for t,name in M:
            a=root[t];v=a['cross'];c=v['cells'];h=a['contrast']['gain']
            eq(c['EE'],a['affect']['gain']['point'])
            eq(c['FF'],a['assess']['gain']['point'])
            eq(c['EE']-c['FF'],h['total']['point'])
            eq(h['total']['point'],h['priority']['point']+h['source']['point'])
            eq(v['interaction']['point'],(c['EE']+c['FF']-c['EF']-c['FE'])/2)
            assert 0<=v['nonzero']<=407
            rows.append(R(name,*[G(c[k]) for k in ('EE','EF','FE','FF')],
                          *[G(h[k]) for k in ('total','priority','source')],
                          v['nonzero'],check(v['interaction'],.05/2)))
        return rows
    def predict(d):
        rows=[]
        for t,name in M:
            for k,title in settings:
                v=root[t][k]['product']
                eq(v['product']['point'],.015*v['id']['point']*v['benefit']['point'])
                eq(v['residual']['point'],v['actual']['point']-v['product']['point'])
                eq(v['fiterror']['point'],v['actual']['point']-v['fit']['point'])
                rows.append(R(name if k=='affect' else '',title,*[G(v[y]) for y in ('id','benefit','fit','product')],
                              I(v['actual']),G(v['fiterror']),I(v['residual'])))
        return rows
    out.update(CQReviews=reviews,CQPrimary=primary,CQPolicies=policies,CQActions=actions,
               CQDecomposition=decomp,CQCross=cross,CQPrediction=predict)
    return out

"""Check allocation with a fixed cost per item. Accuracy and NLL are different objectives."""
def attendance_table_add(g,d):
    if 'attendance' not in d:return {}
    M=g['MODELS'];A=g['arnum'];R=g['row']
    def iv(x,p=4):
        return '$'+A(x['point'],p,True)+r'\, ['+','.join(A(i,p) for i in x['ci'])+']$'
    w=d['attendance'];out={}
    labels=[('random','Random'),('entropy','Entropy'),('imbalance','Imbalance'),('probability',r'$\hat p$'),
        ('value',r'$C$'),('raw','Prior'),('direct','Regression'),('product',r'$\hat p C$'),('oracle','Oracle')]
    def choices(d):
        rows=[]
        for name,lab in labels:
            z=[w[t]['weighted']['curve']['25'] for t,m in M]
            rows.append(R(lab,*[h for a in z for h in (A(a['yes'][name],1),A(a['gain'][name]['point'],4),
                           iv(a['product_minus'][name]) if name!='product' else r'\emph{Reference}')]))
        return rows
    def curves(d):
        rows=[]
        for pct in ('0','10','25','50','100'):
            row=[]
            for t,m in M:
                a=w[t]['weighted']['curve'][pct];b=w[t]['count']['curve'][pct]
                assert a['checks']==int(pct)*4620//100 and w[t]['weighted']['losses']==0
                row.extend((A(a['gain']['product']['point'],4),A(a['nll']['point'],4),A(b['nll']['point'],4),iv(w[t]['count_minus_weighted'][pct])))
            rows.append(R(pct,a['checks'],*row))
        return rows
    out['CheckRanks']=choices;out['AttendanceCurve']=curves
    for t,title in [('25','First'),('3','Second')]:
        q=w[t]['weighted']['curve']['25']
        for var,r in [('CheckShare',A(100*q['recovered']['point'],1)),('CheckValue',A(q['gain']['product']['point'],3)),('CheckRandom',A(q['gain']['random']['point'],3))]:
            out['measure'+var+title]=lambda d,r=r:[r+'%']
    return out

"""Compact paired contrasts for open reviews and the signed-report factorial.

Each table macro is a complete tabular* for one column. Captions and floats
belong to the caller. All displayed intervals use the descriptive paired 95%
limits. The source, wording, and swap contrasts use the archived vectors.
"""
def matched_reader_table_add(ctx,d):
    A=ctx['arnum'];R=ctx['row'];I=ctx['interval']
    readers=ctx['MODELS']
    assert [t for t,_ in readers]==['25','3']
    tags={'25':'First','3':'Second'}
    out={}
    def same(a,b):
        assert abs(a-b)<1.e-7,(a,b)
    def put(name,value):
        name='measure'+name
        assert name not in out
        out[name]=lambda d,v=str(value):[v+'%']
    def number(name,tag,z):
        assert len(z['ci'])==2 and z['ci'][0]<=z['ci'][1]
        put(name+tag,A(z['point'],2,True))
        put(name+'CI'+tag,I(z))
    def start(cols):
        return [r'\begingroup\fontsize{9}{10.3}\selectfont%',
                r'\setlength{\tabcolsep}{1.6pt}\renewcommand{\arraystretch}{1}%',
                r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+cols+r'@{}}',
                r'\toprule']
    def finish(name,lines):
        lines.extend([r'\bottomrule',r'\end{tabular*}\endgroup%'])
        out[name]=lambda d,rows=tuple(lines):list(rows)
    def pair(x,y,z):
        same(x-y,z['point'])
        assert len(z['ci'])==2 and z['ci'][0]<=z['ci'][1]
        return ('$'+A(x)+'$','$'+A(y)+'$',I(z))

    if 'cqmatch' in d:
        results=d['cqmatch']
        platform=next(k for k in ('cpu','gpu') if set(results.get(k,{}))==set(tags))
        put('MatchPlatform',platform.upper())
        lines=start('lrrrr')
        for t,model in readers:
            tag=tags[t];r=results[platform][t]
            assert r['n']==407
            own=r['observed'];fixed=r['fixed'];mid=fixed['mid']
            strata=r['strata']['score']
            assert sum(x['n'] for x in strata.values())==407
            s=strata['matched'];n=s['n']
            assert 0<n<=407
            for k in ('full','local','gain'):
                same(own[k]['point'],mid[k]['point']+r['source'][k]['point'])
                for h in ('E','F'):
                    same(own[k][h],fixed[h][k][h])
                    same(mid[k][h],(fixed['E'][k][h]+fixed['F'][k][h])/2)
            for v in (own,mid,fixed['E'],fixed['F'],s['observed'],s['mid']):
                for h in ('E','F','point'):same(v['gain'][h],v['full'][h]-v['local'][h])
            if t=='3':lines.append(r'\midrule')
            lines.extend([R(r'\textbf{'+model+'}',r'$n$','E','F',r'$\mathrm{E}-\mathrm{F}$ [95\% CI]'),
                          r'\midrule'])
            rows=[('Own links',own['full']),('Shared E links',fixed['E']['full']),
                  ('Shared F links',fixed['F']['full']),('Shared midpoint',mid['full']),
                  ('Known links',r['known']),('Gain, own links',own['gain']),
                  ('Gain, midpoint',mid['gain']),('Matched, own links',s['observed']['full']),
                  ('Matched, midpoint',s['mid']['full'])]
            for j,(label,z) in enumerate(rows):
                if j in (5,7):lines.append(r'\addlinespace[1.5pt]')
                assert z['n']==(n if j>=7 else 407) and 0<z['draws']<=10000
                if j<7:assert z['draws']==10000
                lines.append(R(label,z['n'],*pair(z['E'],z['F'],z)))
            put('MatchN'+tag,n)
            for name,z in [('Net',own['full']),('Local',own['local']),('Gain',own['gain']),
                           ('Mid',mid['full']),('Known',r['known']),('MidGain',mid['gain']),
                           ('LinkGain',r['source']['gain']),('Subset',s['observed']['full']),
                           ('SubsetMid',s['mid']['full']),('SubsetGain',s['observed']['gain']),
                           ('SubsetMidGain',s['mid']['gain'])]:
                number('Match'+name,tag,z)
            for h in ('E','F'):put('MatchID'+h+tag,A(s['local_id'][h]))
        finish('CQMatchedReader',lines)

    if 'renderbit' in d:
        lines=start('lrrr')
        key='feeling_minus_verdict'
        feeling,verdict='feeling','verdict'
        for t,model in readers:
            tag=tags[t];r=d['renderbit'][t]
            assert r['n']==332 and r['draws']==10000 and r['seed']==27122903
            cells=r['cells'];gain=r['midpoint'][key]['gain']
            if t=='3':lines.append(r'\midrule')
            lines.extend([R(r'\textbf{'+model+'}','Feeling','Verdict','Difference [95\\% CI]'),
                          r'\midrule'])
            for kind,title in [('full','Net'),('gain','Gain')]:
                for a in (feeling,verdict):
                    assert sum(r['counts'][a])==332
                    for b in (feeling,verdict):
                        v=cells[a][b]
                        same(v['gain']['point'],v['full']['point']-v['local']['point'])
                    x,y=[cells[a][b][kind]['point'] for b in (feeling,verdict)]
                    z=r['wording'][a][key][kind]
                    lines.append(R(title+', '+a+' bits',*pair(x,y,z)))
                    if kind=='gain':number('BitWordsOn'+a.title(),tag,z)
            a,b,c,e=[cells[i][j]['gain']['point'] for i in (feeling,verdict) for j in (feeling,verdict)]
            same(gain['native']['point'],gain['source']['point']+gain['wording']['point'])
            same(gain['interaction']['point'],(a-b)-(c-e))
            lines.append(r'\addlinespace[1.5pt]')
            for label,k,x,y in [('Gain, original','native',a,e),
                                ('Gain by bit source','source',(a+b)/2,(c+e)/2),
                                ('Gain by wording','wording',(a+c)/2,(b+e)/2)]:
                lines.append(R(label,*pair(x,y,gain[k])))
            for k,z in gain.items():
                same(z['alpha'],.05/20)
                number('Bit'+k.title(),tag,z)
            lines.append(r'\addlinespace[1.5pt]')
            for k,label,prefix in [('known','Swap, known (pp)','BitSwap'),('gain','Swap, gain (pp)','BitSwapGain')]:
                x,y=[r['swaps'][i]['pooled'][k]['point'] for i in (feeling,verdict)]
                z=r['swap_difference'][key]['pooled'][k]
                same(z['alpha'],.05/20)
                lines.append(R(label,*pair(x,y,z)))
                number(prefix,tag,z)
                put(prefix+'Adjusted'+tag,I(z,'adjusted'))
            diff='feeling_minus_other'
            z=r['swap_difference'][diff]['pooled']['known']
            same(z['point'],r['swaps']['feeling']['pooled']['known']['point']-r['swaps']['other']['pooled']['known']['point'])
            number('AffectSwap',tag,z)
            z=r['midpoint'][diff]['gain']
            same(z['native']['point'],z['source']['point']+z['wording']['point'])
            same(z['wording']['point'],sum(r['wording'][source][diff]['gain']['point'] for source in ('feeling','other'))/2)
            number('AffectGain',tag,z['wording'])
        finish('BitWordingReader',lines)
    return out

"""Single-column tables and numerical references for the signed review forms."""


def signed_reader_table_add(ctx, d):
    if 'signform' not in d:
        return {}
    data = d['signform']
    models = ctx['MODELS']
    row, number, signed = ctx['row'], ctx['arnum'], ctx['sig']
    assert [t for t, _ in models] == ['25', '3']
    reports = [('feeling', 'Feeling'), ('evaluation', 'Evaluation')]
    tests = [('technical_response', 'Error $S$', 'Response'),
             ('goal_interaction', 'Interaction', 'Interaction'),
             ('technical_pairing', 'Pairing', 'Pairing')]
    out = {}

    def put(name, value):
        key = 'measureSF' + name
        assert key.isalpha() and key not in out
        out[key] = lambda d, v=value: [v + '%']

    def ends(x):
        return '[' + ','.join(number(y) for y in x['adjusted']) + ']'

    def equal(x, y):
        assert abs(x - y) < 1.e-7, (x, y)

    for t, suffix in [('25', 'First'), ('3', 'Second')]:
        x = data[t]
        assert x['reader'] == t and x['n'] == 332 and x['calls'] == 67728
        a, b = (x['goals'][goal]['difference'] for goal in ('technical', 'support'))
        err = a['response']['signed']['S']['point']
        expected = [err, b['response']['signed']['S']['point'] - err,
                    a['payoff']['feeling']['pairing']['point']]
        for (key, _, tag), target in zip(tests, expected):
            test = x['primary'][key]
            assert test['n'] == 332 and test['draws'] == 10000
            equal(test['alpha'], .05 / 6)
            equal(test['point'], target)
            equal(test['point'], sum(x['halves'][s][key]['point'] for s in ('validation', 'test')) / 2)
            put(tag + suffix, number(test['point'], 2, True))
            put(tag + suffix + 'CI', ends(test))
        for h, name in reports:
            put('Read' + name + suffix, number(x['understand'][h]['point']))
            for goal, tag in [('technical', 'Error'), ('support', 'Support')]:
                z = x['goals'][goal][h]['response']
                v = z['signed']['S']['point']
                equal(v, (z['signed']['S1']['point'] + z['signed']['S2']['point']) / 2)
                equal(v, sum(z['by_code'][k]['S']['point'] for k in ('K_positive', 'T_positive')) / 2)
                put(tag + name + suffix, number(v, 2, True))
            p = x['goals']['technical'][h]['payoff']['feeling']
            for label, key in [('Value', 'pairing'), ('Joint', 'joint_minus_local')]:
                put(label + name + suffix, number(p[key]['point'], 2, True))

    def start(cols):
        return [r'\begingroup\fontsize{8}{9.4}\selectfont\setlength{\tabcolsep}{1.5pt}%',
                r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}' + cols + r'@{}}', r'\toprule']

    def finish(lines):
        return lines + [r'\bottomrule', r'\end{tabular*}\endgroup%']

    def main(d):
        lines = start('llrrr')
        lines += [row('Reader', 'Header', r'Read (\%)', 'Error $S$', 'Support $S$'), r'\midrule']
        for t, model in models:
            x = data[t]
            for h, label in reports:
                lines.append(row(model if h == 'feeling' else '', label, number(x['understand'][h]['point']),
                                 *[signed(x['goals'][g][h]['response']['signed']['S'])
                                   for g in ('technical', 'support')]))
        lines += [r'\midrule', row('Reader', 'Contrast', 'Estimate',
                                    r'\multicolumn{2}{r@{}}{99.17\% interval}'), r'\midrule']
        for t, model in models:
            for j, (key, label, _) in enumerate(tests):
                z = data[t]['primary'][key]
                lines.append(row(model if j == 0 else '', label, signed(z),
                                 r'\multicolumn{2}{r@{}}{$' + ends(z) + '$}'))
        return finish(lines)

    def checks(d):
        lines = start('lrrrr')
        lines += [row('', *[r'\multicolumn{2}{c}{' + model + '}' for _, model in models]),
                  r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
                  row('Header', 'Feeling', 'Eval.', 'Feeling', 'Eval.')]
        for goal, title in [('technical', 'Error'), ('support', 'Support')]:
            v = [data[t]['goals'][goal][h]['response'] for t, _ in models for h, _ in reports]
            lines += [r'\midrule', row(r'\emph{'+title+'}', 'Feeling','Eval.', 'Feeling','Eval.')]
            for key, label in [('K_positive', 'K positive'), ('T_positive', 'T positive')]:
                lines.append(row(label, *[signed(z['by_code'][key]['S']) for z in v]))
            for label, rule, key in [('One negative', 'signed', 'S1'), ('Two negatives', 'signed', 'S2'),
                                     ('Top choice', 'decision', 'S')]:
                lines.append(row(label, *[signed(z[rule][key]) for z in v]))
        lines += [r'\midrule', row(r'\emph{Net per 100}', 'Feeling','Eval.', 'Feeling','Eval.')]
        values = [data[t]['goals']['technical'][h]['payoff'] for t, _ in models for h, _ in reports]
        for signal, label in [('feeling', 'Feeling'), ('verdict', 'Verdict')]:
            for key, short in [('pairing', 'pairing'), ('joint_minus_local', 'joint gain')]:
                lines.append(row(label + ', ' + short, *[signed(x[signal][key]) for x in values]))
        lines += [r'\midrule', row('Contrast', 'Validation', 'Test', 'Validation', 'Test')]
        for key, label, _ in tests:
            lines.append(row(label, *[signed(data[t]['halves'][split][key])
                                      for t, _ in models for split in ('validation', 'test')]))
        return finish(lines)

    out.update(SignedReaderMain=main, SignedReaderChecks=checks)
    return out

"""Numerical body rows for the signed-form and eligibility comparisons.

The two result dictionaries can be released independently. The surrounding
tabular, column labels, rules and captions belong to the paper.
"""


def context_table_add(ctx, d):
    if 'odds' not in d and 'eligibility' not in d:
        return {}
    models = ctx['MODELS']
    row, num, sig, interval = (ctx[k] for k in ('row', 'arnum', 'sig', 'interval'))
    assert [t for t, _ in models] == ['25', '3']
    suffix = {'25': 'First', '3': 'Second'}
    frames = (('feeling', 'Feeling'), ('evaluation', 'Evaluation'), ('difference', 'Difference'))
    out = {}

    def close(a, b):
        assert abs(a - b) < 1.e-7, (a, b)

    def prose(name, text):
        name = 'measure' + name
        assert name.isalpha() and name not in out
        out[name] = lambda d, v=text: [v + '%']

    def test(name, result, target, n, family):
        assert result['n'] == n and result['draws'] == 10000
        close(result['alpha'], .05 / family)
        close(result['point'], target)
        lo, hi = result['adjusted']
        assert lo <= result['ci'][0] <= result['ci'][1] <= hi
        prose(name, num(target, 2, True))
        prose(name + 'CI', '[' + num(lo) + ',' + num(hi) + ']')

    def body(name, lines, count, columns):
        assert len(lines) == count and name not in out
        for line in lines:
            fields = line[:-2].split(' & ')
            assert line.endswith(r'\\') and len(fields) == columns and all(v.strip() for v in fields)
        out[name] = lambda d, data=tuple(lines): list(data)

    if 'odds' in d:
        signed, original = [], []
        wording = (('feeling', 'Disappointed / pleased'), ('other', 'Unhappy / happy'),
                   ('verdict', 'Incorrect / correct'), ('certainty', 'Uncertain / certain'))
        for t, model in models:
            x = d['odds'][t]
            assert x['reader'] == t and x['n'] == 332 and x['seed'] == 27123133
            technical, support = (x['goals'][goal] for goal in ('technical', 'support'))
            for metric in ('L0', 'L1', 'H', 'rms', 'tv'):
                close(technical['difference'][metric]['point'],
                      technical['feeling'][metric]['point'] - technical['evaluation'][metric]['point'])
            for h, label in frames:
                z, main = technical[h], x['primary'][h]
                close(z['H']['point'], z['L1']['point'] - z['L0']['point'])
                test('Odds' + label + suffix[t], main, z['H']['point'], 332, 6)
                # Each fit has its own RMS and TV. Their direct differences
                # are signed, and subtracting two percentages gives points.
                rms = z['rms']['point']
                tv = 100 * z['tv']['point']
                contrast = h == 'difference'
                if not contrast:
                    assert rms >= 0. and 0. <= tv <= 100.
                signed.append(row(model, label, sig(z['L0']), sig(z['L1']), interval(main, 'adjusted'),
                                  sig(rms) if contrast else num(rms),
                                  sig(tv) if contrast else num(tv), sig(support[h]['H'])))
            for key, label in wording:
                z = x['original'][key]
                close(z['H']['point'], z['L1']['point'] - z['L0']['point'])
                assert z['H']['n'] == 332 and 'adjusted' not in z['H']
                assert z['rms']['point'] >= 0. and 0. <= z['tv']['point'] <= 1.
                original.append(row(model, label, sig(z['L0']), sig(z['L1']), interval(z['H']),
                                    num(z['rms']['point']), num(100 * z['tv']['point'])))
        body('OddsFormRows', signed, 6, 8)
        body('OddsOriginalRows', original, 8, 7)

    if 'eligibility' in d:
        tests, scopes = [], []
        menus = (('three', 'J3', 'Three'), ('two', 'J2', 'Two'),
                 ('three_minus_two', 'J3_minus_J2', 'Gap'))
        for t, model in models:
            x = d['eligibility'][t]
            assert x['reader'] == t and x['n'] == 407 and x['seed'] == 27123147
            assert len(x['primary']) == 7 and x['calls'] == 68376
            for h, label in frames:
                z = x['styles'][h]
                fields = []
                for menu, key, tag in menus:
                    a = z[menu]
                    effect = a['answer_minus_event']['H']['point']
                    close(effect, a['answer']['H']['point'] - a['event']['H']['point'])
                    if h == 'difference' and menu != 'three_minus_two':
                        # These two point contrasts per reader have no test
                        # in the registered family of fourteen.
                        fields.append(sig(effect))
                    else:
                        main = x['primary']['difference' if h == 'difference' else h + '_' + key]
                        name = 'Elig' + label + ('' if h == 'difference' else tag) + suffix[t]
                        test(name, main, effect, 407, 14)
                        if h=='difference':
                            fields.append('$'+num(main['point'],4,True)+r'\, ['+','.join(num(q,4) for q in main['adjusted'])+']$')
                        else:
                            fields.append(interval(main,'adjusted'))
                tests.append(row(model, label, *fields))
                a, b = (z[k]['answer_minus_event'] for k in ('three', 'two'))
                diff = z['three_minus_two']['answer_minus_event']
                for metric in ('H', 'delta_cond'):
                    close(diff[metric]['point'], a[metric]['point'] - b[metric]['point'])
                if h == 'difference':
                    close(diff['H']['point'], x['primary']['feeling_J3_minus_J2']['point']
                          - x['primary']['evaluation_J3_minus_J2']['point'])
                    continue
                prose('Elig' + label + 'Cond' + suffix[t], num(diff['delta_cond']['point'], 2, True))
                for scope, topic in (('answer', 'Answer'), ('event', 'Concert')):
                    three, two = (z[m][scope] for m in ('three', 'two'))
                    for r in (three, two):
                        close(r['H']['point'], r['L1']['point'] - r['L0']['point'])
                        close(r['delta_S']['point'], r['S1']['point'] - r['S0']['point'])
                        close(r['delta_cond']['point'], r['cond1']['point'] - r['cond0']['point'])
                    close(two['delta_cond']['point'], two['delta_S']['point'])
                    scopes.append(row(model, label, topic,
                        *[sig(three[k]) for k in ('L0', 'L1', 'delta_S', 'delta_cond')],
                        *[sig(two[k]) for k in ('L0', 'L1', 'delta_cond')]))
        body('EligibilityRows', tests, 6, 5)
        body('EligibilityScopeRows', scopes, 8, 10)

    return out

"""Body rows for the OpenBookQA thresholds and the ARC-Easy size study.

ThresholdRows: reader, stratum, count, Q1, median, Q3, MAE, three rates.
ScaleRows: reader, size, limit, median, sharp MAE, rest MAE, five rates.
ScaleTests: reader, three paired percentage-point contrasts with intervals.
The paper supplies headers and captions. No score arrays are needed here.
"""


def size_table_add(ctx, d):
    from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
    from math import log

    if 'threshold' not in d and 'sizes' not in d.get('scale', {}):
        return {}
    models, row, num, interval = (ctx[k] for k in ('MODELS', 'row', 'arnum', 'interval'))
    assert [t for t, _ in models] == ['25', '3']
    suffix = {'25': 'First', '3': 'Second'}
    out = {}

    def equal(left, right):
        assert abs(left - right) < 1.e-7, (left, right)

    def put(name, value):
        key = 'measure' + name
        assert key.isalpha() and key not in out
        out[key] = lambda d, x=str(value): [x + '%']

    def contrast(name, estimate, kind):
        lo, hi = estimate[kind]
        assert estimate['draws'] == 10000 and lo <= hi
        put(name, num(estimate['point'], 2, True))
        put(name + 'CI', '[' + num(lo) + ',' + num(hi) + ']')

    def body(name, lines, count, columns):
        assert len(lines) == count and name not in out
        assert all(s.endswith(r'\\') and len(s.split(' & ')) == columns for s in lines)
        out[name] = lambda d, text=tuple(lines): list(text)

    def endpoint(x, places, upper):
        # Round mathematical bounds outwards. Values of zero and one
        # hundred percent need no decimal digit in the compact rate cells.
        z = Decimal(str(x)).quantize(Decimal(1).scaleb(-places),
                                     rounding=ROUND_CEILING if upper else ROUND_FLOOR)
        if places == 1 and z in (0, 100):
            return str(int(z))
        return format(abs(z) if z == 0 else z, 'f')

    def bracket(lo, hi, places):
        assert lo <= hi
        return '[' + endpoint(lo, places, False) + ',' + endpoint(hi, places, True) + ']'

    if 'threshold' in d:
        lines = []
        for t, model in models:
            x = d['threshold'][t]
            assert x['seed'] == 27123154
            equal(x['ideal'], 1. - log(2.) / log(3.))
            assert x['all']['n'] == x['sharp']['n'] + x['rest']['n'] == 996
            for key, label in [('all', 'All'), ('sharp', 'Sharp'), ('rest', 'Rest')]:
                z = x[key]
                if not z['n']:
                    lines.append(row(model, label, 0, *(['---'] * 7)))
                    continue
                assert 0 <= z['q25'] <= z['median'] <= z['q75'] <= 1
                v = z['forced']
                assert 0 <= v['25'] <= v['50'] <= v['90'] <= 100
                equal(z['difference']['point'], v['50'] - v['25'])
                lines.append(row(model, label, z['n'], *[num(z[k], 4) for k in ('q25', 'median', 'q75', 'mae')],
                                 *[num(v[k]) for k in ('25', '50', '90')]))
                tag = 'Threshold' + ('' if key == 'all' else label)
                put(tag + 'Count' + suffix[t], z['n'])
                put(tag + 'Median' + suffix[t], num(z['median'], 4))
                put(tag + 'MAE' + suffix[t], num(z['mae'], 4))
                put(tag + 'Half' + suffix[t], num(v['50']))
            z = x['all']
            assert z['difference']['triples'] == 332
            put('ThresholdQuarter' + suffix[t], num(z['forced']['25']))
            put('ThresholdHigh' + suffix[t], num(z['forced']['90']))
            contrast('ThresholdRise' + suffix[t], z['difference'], 'ci')
        body('ThresholdRows', lines, 6, 10)

    if 'sizes' in d.get('scale', {}):
        lines, details, tests = [], [], []
        for t, model in models:
            x = d['scale']['sizes'][t]
            assert x['blocks'] == 98 and x['items'] == 24 and x['seed'] == 27123160
            sizes = x['sizes']
            for size, tag in [('3', 'Three'), ('4', 'Four'), ('6', 'Six'), ('8', 'Eight')]:
                z = sizes[size]
                a = z['all']
                exact = size == '3'
                assert a['n'] == z['sharp']['n'] + z['rest']['n'] == 2352
                equal(a['ideal'], 1. - log(2.) / log(int(size)))
                assert 0 <= a['median_lower'] <= a['median_upper'] <= 1
                if exact:
                    assert a['median_lower'] - 1.e-7 <= a['median_exact'] <= a['median_upper'] + 1.e-7
                    med = num(a['median_exact'], 3)
                else:
                    med = bracket(a['median_lower'], a['median_upper'], 3)
                errors = []
                for group in ('sharp', 'rest'):
                    subset = z[group]
                    if not subset['n']:
                        errors.append('---')
                    elif exact:
                        errors.append(num(subset['mae_exact'], 4))
                    else:
                        errors.append(endpoint(subset['mae_upper'], 4, True))
                rates = []
                for level in ('25', '45', '50', '60', '75', '90', '99'):
                    v = a['forced'][level]
                    assert 0 <= v['lower'] <= v['upper'] <= 100
                    if exact:
                        assert v['lower'] <= v['exact'] <= v['upper']
                        rates.append(num(v['exact'], 1))
                    else:
                        rates.append(bracket(v['lower'], v['upper'], 1))
                lines.append(row(model, size, *rates))
                details.append(row(model,size,num(a['ideal'],4),med,z['sharp']['n'],errors[0],z['rest']['n'],errors[1]))
                put('Scale' + tag + 'Median' + suffix[t], med)
                put('Scale' + tag + 'SharpCount' + suffix[t], z['sharp']['n'])
                put('Scale' + tag + 'Sixty' + suffix[t], rates[3])
                put('Scale' + tag + 'Ninety' + suffix[t], rates[5])

            three, four, eight = (sizes[k]['all']['forced'] for k in ('3', '4', '8'))
            cells = []
            for key, tag, expected in (
                    ('three_rise', 'Three', three['50']['exact'] - three['25']['exact']),
                    ('four_over_eight', 'FourEight', four['60']['lower'] - eight['60']['upper']),
                    ('eight_rise', 'Eight', eight['90']['lower'] - eight['60']['upper'])):
                b = x['primary'][key]
                assert b['blocks'] == 98
                equal(b['point'], expected)
                equal(b['alpha'], .05 / 6)
                assert b['adjusted'][0] <= b['ci'][0] <= b['ci'][1] <= b['adjusted'][1]
                contrast('Scale' + tag + suffix[t], b, 'adjusted')
                cells.append(interval(b, 'adjusted'))
            tests.append(row(model, *cells))
        body('ScaleRows', lines, 8, 9)
        body('ScaleDetails', details, 8, 8)
        body('ScaleTests', tests, 2, 4)

    return out

"""Bounded decision values and the ARC-Easy replication. Body rows only."""


def gain_table_add(ctx, d):
    forced = d.get('forced')
    scale = d.get('scale', {}).get('value')
    if forced is None and scale is None:
        return {}
    row, num, signed, interval = (ctx[k] for k in ('row', 'arnum', 'sig', 'interval'))
    models = ctx['MODELS']
    assert [t for t, _ in models] == ['25', '3']
    suffix = {'25': 'First', '3': 'Second'}
    out = {}

    def close(a, b):
        assert abs(a - b) < 1.e-7, (a, b)

    def body(name, rows, count, columns):
        assert len(rows) == count
        for line in rows:
            fields = line[:-2].split(' & ')
            assert line.endswith(r'\\') and len(fields) == columns and all(x.strip() for x in fields)
        out[name] = lambda d, values=tuple(rows): list(values)

    def prose(name, text):
        key = 'measure' + name
        assert key.isalpha() and key not in out
        out[key] = lambda d, value=text: [value + '%']

    def primary(name, x, n):
        assert x['n'] == n and x['draws'] == 10000
        close(x['alpha'], .05 / 4)
        lo, hi = x['adjusted']
        assert lo <= x['ci'][0] <= x['ci'][1] <= hi
        prose(name, num(x['point']))
        prose(name + 'CI', '[' + num(lo) + ',' + num(hi) + ']')

    def validate(a, actual):
        lower, upper = (a[k]['point'] for k in ('lower', 'upper'))
        assert a['kl_lower']['point'] <= lower + 1.e-7
        assert upper <= a['kl_upper']['point'] + 1.e-7
        assert lower <= actual + 1.e-7 and actual <= upper + 1.e-7

    if forced is not None:
        frontier, checks = [], []
        for pct in ('0', '25', '50', '75', '90', '95', '99', '100'):
            line = [num(int(pct) / 100.)]
            for t, _ in models:
                z = forced[t]['omit_feeling']
                assert z['n'] == 332 and z['masks'] == 3 and z['mixed'] > 0
                a = z['retention'][pct]
                validate(a, z['actual']['point'])
                if pct == '100':
                    for k in ('lower', 'upper'):
                        close(a[k]['point'], z['actual']['point'])
                lower = a['lower']
                if pct in ('90', '99'):
                    close(lower['alpha'], .05 / 4)
                    displayed = interval(lower, 'adjusted')
                else:
                    displayed = signed(lower)
                line.extend([num(a['fixed']), displayed, signed(a['upper']), signed(a['kl_lower'])])
            frontier.append(row(*line))
        for t, model in models:
            z = forced[t]
            main = z['omit_feeling']['retention']['90']
            primary('Protect' + suffix[t], main['lower'], 332)
            prose('ProtectFixed' + suffix[t], num(main['fixed']))
            # Compare the two text prompts on the same device.
            device = 'cpu' if all('cpu_' + s in z for s in ('feeling', 'assessment')) else 'gpu'
            cases = (('omit_verdict', 'Verdict'), ('complete_feeling', 'All tags'),
                     (device + '_feeling', device.upper() + ' E'),
                     (device + '_assessment', device.upper() + ' F'))
            for key, label in cases:
                a = z[key]
                assert a['n'] == (407 if key.startswith(device) else 332)
                assert a['masks'] == (3 if key == 'omit_verdict' else 1)
                line = [model, label, signed(a['actual'])]
                for pct in ('90', '99'):
                    r = a['retention'][pct]
                    validate(r, a['actual']['point'])
                    line.extend([interval(r['lower'], 'ci'), signed(r['upper'])])
                regret = a['regret']['10']  # key in thousandths of a nat
                validate(regret, a['actual']['point'])
                line.extend([signed(regret[k]) for k in ('lower', 'upper')])
                checks.append(row(*line))
        body('ProtectionRows', frontier, 8, 9)
        body('ProtectionChecks', checks, 8, 9)

    if scale is not None:
        values, ids = [], []

        def estimate(x):
            return '$' + num(x['point']) + '$'

        def bounds(x, key):
            return '$' + num(x['point']) + r'\, [' + ','.join(num(v) for v in x[key]) + ']$'

        def rate(x, mixed):
            if mixed == 0:
                assert x is None
                return 'n/a'
            assert x['n'] == mixed and x['blocks'] == 98
            assert -1.e-7 <= x['point'] <= 100. + 1.e-7
            return num(x['point'])

        for t, model in models:
            x = scale[t]
            assert x['n'] == 784 and x['blocks'] == 98 and x['masks'] == 3
            close(x['rho'], .90)
            for key, label in (('feeling', 'Feeling'), ('verdict', 'Verdict')):
                signal = x[key]
                mixed = signal['mixed']
                assert sum(signal['counts']) == 784 and sum(signal['counts'][1:3]) == mixed
                assert signal['id_displays'] == 3 * mixed
                policy = signal['free']
                net = policy['net']
                gain, lower = policy['actual'], policy['lower']
                which = 'ci'
                if key == 'feeling':
                    gain, lower = x['primary']['actual'], x['primary']['lower']
                    which = 'adjusted'
                    primary('ScaleGain' + suffix[t], gain, 784)
                    primary('ScaleLower' + suffix[t], lower, 784)
                    prose('ScaleUpper' + suffix[t], num(policy['upper']['point']))
                    prose('ScaleMixed' + suffix[t], str(mixed))
                    prose('ScaleFixed' + suffix[t], rate(policy['fixed'], mixed))
                else:
                    prose('ScaleVerdict' + suffix[t], num(gain['point']))
                close(gain['point'], net['full']['point'] - net['local']['point'])
                close(gain['point'], policy['actual']['point'])
                close(lower['point'], policy['lower']['point'])
                validate(policy, gain['point'])
                for metric in (gain, lower, policy['upper']):
                    assert metric['n'] == 784 and metric['blocks'] == 98 and metric['draws'] == 10000
                values.append(row(model, label, mixed,
                    *[estimate(net[k]) for k in ('local', 'fill', 'hard', 'full', 'known')],
                    bounds(gain, which), bounds(lower, which), estimate(policy['upper'])))
                ids.append(row(model, label, mixed,
                    *[rate(signal['id'][k], mixed) for k in ('local', 'row', 'fill', 'hard', 'full', 'known')],
                    rate(policy['fixed'], mixed), estimate(net['row'])))
        body('ScaleValueRows', values, 4, 11)
        body('ScaleIDRows', ids, 4, 11)

    return out

"""Table bodies for the OpenBookQA finite-iteration and calibration checks.

PracticalRows has 12 fields. Reader, scale, inverse temperature, held-out NLL,
C, median critical fraction, fixed blank and fixed dissenter percentages,
Joint over Local, Joint over Fill, lower with paired 95% interval, upper.
PracticalSteps has 14 fields. Reader, rule, then raw and fitted blocks of
pass rate, negative gain rate, agreement on the minority name, net gain
over Local, conservative lower and upper. All rates are percentages.
"""


def real_table_add(ctx, d):
    if 'realprob' not in d:
        return {}
    models, row, num, signed, interval = (ctx[k] for k in ('MODELS', 'row', 'arnum', 'sig', 'interval'))
    assert [t for t, _ in models] == ['25', '3']
    out, rows, steps = {}, [], []
    cases = [('raw', 'Raw'), ('calibrated', 'Fitted')]

    def close(a, b):
        assert abs(a - b) < 1.e-7, (a, b)

    def point(x, n=166):
        assert x['n'] == n and x['draws'] == 10000 and x['ci'][0] <= x['ci'][1]
        return x['point']

    def rate(x, n=166):
        z = point(x, n)
        assert 0. <= z <= 100.
        return num(z, 0 if z in (0., 100.) else 2)

    def prose(name, value):
        key = 'measurePractical' + name
        assert key.isalpha() and key not in out
        out[key] = lambda d, text=str(value): [text + '%']

    def body(name, lines, length, width):
        assert len(lines) == length
        assert all(s.endswith(r'\\') and len(s.split(' & ')) == width for s in lines)
        out[name] = lambda d, frozen=tuple(lines): list(frozen)

    for t, label in models:
        tag = 'First' if t == '25' else 'Second'
        x = d['realprob'][t]
        assert x['seed'] == 27123161 and x['n'] == 166 and x['panels'] == 3 * x['n']
        assert 0 < x['mixed'] <= x['n'] and x['mixed_panels'] == 3 * x['mixed']
        close(x['rho'], .90)
        close(x['tolerance'], 1.e-7)
        close(x['raw']['t'], 1.)
        assert .01 <= x['calibrated']['t'] <= 5.
        assert x['calibrated']['nll_validation'] <= x['raw']['nll_validation'] + 1.e-10
        prose('Temp' + tag, num(x['calibrated']['t'], 3))
        prose('Mixed' + tag, x['mixed'])
        prose('MixedPanels' + tag, x['mixed_panels'])
        for key, title in cases:
            r = x[key]
            z = r['rules']
            close(r['nll_visible'], r['nll_test'])
            close(point(r['blank_forced']), 100. * r['n_blank_forced'] / x['panels'])
            assert 0. <= r['kappa']['q25'] <= r['kappa']['median'] <= r['kappa']['q75'] <= 1.
            gain, lower, upper = (point(r[k]) for k in ('actual', 'lower', 'upper'))
            assert lower <= gain + 1.e-8 and gain <= upper + 1.e-8
            close(gain, point(z['joint']['net']) - point(z['local']['net']))
            for method in ('fill', 'hard', 'row'):
                close(point(z[method]['joint_minus']), point(z['joint']['net']) - point(z[method]['net']))
                prose(title + method.title() + tag, num(z[method]['joint_minus']['point'], 2, True))
            rows.append(row(label, title, num(r['t'], 3), num(r['nll_test'], 3), num(r['C'], 3),
                            num(r['kappa']['median'], 4), rate(r['blank_forced']),
                            rate(r['mixed_forced'], x['mixed']), signed(gain),
                            signed(z['fill']['joint_minus']), interval(r['lower']), signed(upper)))
            prose(title + 'NLL' + tag, num(r['nll_test'], 3))
            prose(title + 'Gain' + tag, num(gain, 2, True))
            prose(title + 'Lower' + tag, num(lower, 2, True))
            prose(title + 'LowerCI' + tag, '[' + ','.join(num(v) for v in r['lower']['ci']) + ']')
            for k, name in [('5', 'Five'), ('20', 'Twenty')]:
                prose(title + name + tag, rate(z[k]['retained']))

        for k in ('row', '1', '5', '20', '100'):
            fields = [label if k == 'row' else '', 'Row' if k == 'row' else k]
            for key, _ in cases:
                r = x[key]
                z = r['rules'][k]
                assert z['near']==0
                close(point(z['retained']), 100. * z['n_retained'] / x['panels'])
                close(point(z['certified']), 100. * (1. - z['n_uncertified'] / x['panels']))
                close(point(z['net']), point(z['repair']) - point(z['spoil']))
                gain = point(z['over_local'])
                close(gain, z['net']['point'] - r['rules']['local']['net']['point'])
                lo, hi = (point(z['conservative_' + side]) for side in ('lower', 'upper'))
                assert lo <= gain + 1.e-8 and gain <= hi + 1.e-8
                assert lo <= r['lower']['point'] + 1.e-8 and hi >= r['upper']['point'] - 1.e-8
                if not z['n_uncertified']:
                    close(lo, r['lower']['point'])
                    close(hi, r['upper']['point'])
                fields.extend([rate(z['retained']), rate(z['negative']), rate(z['agree_mixed'], x['mixed']),
                               signed(gain), signed(lo), signed(hi)])
            steps.append(row(*fields))
    prose('Panels', d['realprob']['25']['panels'])
    body('PracticalRows', rows, 4, 12)
    body('PracticalSteps', steps, 10, 14)
    return out

"""Finite certificates. The complete decision criterion, hidden leader, and score criterion differ."""
def cert_table_add(ctx,d):
    if not all(k in d for k in ('earlystop_open','onepass_open')):return {}
    fmt,build=ctx['arnum'],ctx['row']
    out={}
    curve,shortcut,more=[],[],[]
    def put(name,value):
        out['measure'+name]=lambda d,x=value:[str(x)+'%']
    def table(name,lines,n,col):
        assert len(lines)==n and all(len(x.split(' & '))==col for x in lines)
        out[name]=lambda d,x=lines:list(x)
    def stats(z):
        n=z['n']; c=z['branch']
        rs=[]
        for a in ('same','forced','retained'):
            q=z[a]
            assert not q['errors'] and q['passed']+q['unresolved']==n and q['passed']<=c<=n
            assert abs(q['coverage']-q['passed']*100./n)<1.e-8
            rs.append(fmt(q['coverage']))
        assert not z['hybrid_errors'] and 0<=z['branch_agree']<=c
        return [n,c,c-z['branch_agree'],*rs,z['fallback'],z['hybrid_errors']]
    for t,label in ctx['MODELS']:
        suffix={'25':'First','3':'Second'}[t]
        for mode,name in [('raw','Raw'),('calibrated','Fitted')]:
            a=d['earlystop_open']['openbook'][t][mode]
            b=d['onepass_open']['openbook'][t][mode]
            assert a['n']==b['n']==498 and a['size']==b['size']==3 and abs(a['t']-b['t'])<1.e-9
            shortcut.append(build(label,name,*stats(b)))
            put('Quick'+name+suffix,fmt(b['same']['coverage']))
            put('Quick'+name+'Error'+suffix,b['branch']-b['branch_agree'])
            for objective,slug in [('same','Leader'),('forced','Fixed'),('retained','Score')]:
                c=[a['rounds'][str(j)][objective] for j in (1,5,20,100)]
                assert all(x['errors']==0 for x in c)
                assert sum(x['first'] for x in c)==c[-1]['cumulative_passed']
                put('Iter'+name+slug+suffix,fmt(c[2]['cumulative_coverage']))
            for step in (1,5,20,100):
                assert all(a['rounds'][str(step)][u]['errors']==0 for u in ('same','retained','forced'))
        for step in (1,5,20,100):
            line=[label if step==1 else '',step]
            for mode in ['raw','calibrated']:
                Y=d['earlystop_open']['openbook'][t][mode]['rounds'][str(step)]
                line.extend(fmt(Y[q]['cumulative_coverage']) for q in ['same','forced','retained'])
            curve.append(build(*line))
        if 'onepass' in d:
            other=d['onepass']
            for size in ('3','4','6','8'):
                v=other['scale'][t][size]
                assert v['n']==2352
                more.append(build(label,'ARC-Easy',size,*stats(v)))
                put('QuickARC'+{'3':'Three','4':'Four','6':'Six','8':'Eight'}[size]+suffix,fmt(v['same']['coverage']))
            for tag,text in [('all','GoEmotions'),('positive','Positive'),('negative','Negative')]:
                v=other['human'][t][tag]
                assert v['n']==(768 if tag=='all' else 384)
                more.append(build(label,text,3,*stats(v)))
                if tag=='all':put('QuickHuman'+suffix,fmt(v['same']['coverage']))
    table('CheckEarly',curve,8,8)
    table('CheckFast',shortcut,4,10)
    if more:table('CheckExtended',more,14,11)
    if 'earlystop' in d:
        ext=[]
        assert d['earlystop']['openbook']==d['earlystop_open']['openbook']
        for t,label in ctx['MODELS']:
            for size in ('3','4','6','8'):
                a=d['earlystop']['scale'][t][size]
                assert a['n']==2352 and str(a['size'])==size
                values=[]
                for q in ('same','forced','retained'):
                    rec=[a['rounds'][str(k)][q] for k in (1,5,20,100)]
                    assert all(not s['errors'] and abs(s['cumulative_coverage']-s['cumulative_passed']*100./a['n'])<1.e-8 for s in rec)
                    assert sum(s['first'] for s in rec)==rec[-1]['cumulative_passed']
                    values.extend([fmt(s['cumulative_coverage']) for s in rec[1:]])
                ext.append(build(label,size,*values))
        table('CheckScale',ext,8,11)
    if 'onepass' in d:
        assert d['onepass']['openbook']==d['onepass_open']['openbook']
    return out

"""Two body-only tables, each with 8 rows and 12 columns (llrrrrrrrrrr).

FineComplete: Reader, Set, n, Local, Row, Hard, Joint, Direct, D+, Informed,
I+, Joint minus Local. D+ and I+ balance each menu's own choice scores.
FineBlank: Reader, Set, n, Local, Row, Fill, Hard, Joint, Unique, Wrong,
Actual, Lower. n counts triples. Unique and Wrong both divide by 3n blanks.
The last two columns subtract chance, in points. Only the final column on
each All row uses adjusted intervals. Other displayed intervals are 95%.
"""


def fine_table_add(ctx, d):
    fine = d.get('fine')
    if fine is None:
        return {}
    models, row, num, interval = (ctx[k] for k in ('MODELS', 'row', 'arnum', 'interval'))
    assert [t for t, _ in models] == ['25', '3']
    subsets = (('all', 'All'), ('positive', 'Positive'), ('negative', 'Negative'),
               ('nonliteral', 'Nonliteral'))
    out, complete, blank = {}, [], []

    def close(a, b):
        assert abs(a - b) < 1.e-7, (a, b)

    def put(name, value):
        key = 'measureFine' + name
        assert key.isalpha() and key not in out
        out[key] = lambda d, s=str(value): [s + '%']

    def body(name, rows):
        assert len(rows) == 8
        for line in rows:
            cells = line[:-2].split(' & ')
            assert line.endswith(r'\\') and len(cells) == 12 and all(c.strip() for c in cells)
        out[name] = lambda d, lines=tuple(rows): list(lines)

    def rate(leaf):
        assert -1.e-7 <= leaf['point'] <= 100. + 1.e-7
        return num(leaf['point'])

    def effect(name, leaf, kind):
        lo, hi = leaf[kind]
        assert lo <= hi
        put(name, num(leaf['point'], 2, True))
        put(name + 'CI', '[' + num(lo) + ',' + num(hi) + ']')

    def primary(name, leaf, ref):
        assert leaf == ref and leaf['n'] == 256 and leaf['draws'] == 10000
        close(leaf['alpha'], .05 / 4)
        assert leaf['adjusted'][0] <= leaf['ci'][0] <= leaf['ci'][1] <= leaf['adjusted'][1]
        effect(name, leaf, 'adjusted')

    put('NonliteralN', fine['25']['nonliteral']['n'])
    for t, model in models:
        x = fine[t]
        tag = 'First' if t == '25' else 'Second'
        assert x['seed'] == 27123165 and x['draws'] == 10000
        assert x['n'] == x['all']['n'] == 256 and x['targets'] == 768
        assert x['positive']['n'] == x['negative']['n'] == 128
        for key, label in subsets:
            z = x[key]
            n = z['n']
            assert n == z['positive'] + z['negative'] == fine['25'][key]['n']
            assert z['targets'] == 3 * n
            head = [model, label, n]
            if not n:
                assert key == 'nonliteral'
                complete.append(row(*head, *(['---'] * 9)))
                blank.append(row(*head, *(['---'] * 9)))
                continue

            comp, mask = z['complete'], z['masked']
            full, hidden = comp['accuracy'], mask['accuracy']
            gain = comp['joint_minus']['local']
            actual = mask['joint_minus']['local']
            keep = mask['retention']['90']
            lower = keep['lower_minus_chance']
            close(gain['point'], full['joint']['point'] - full['local']['point'])
            close(hidden['local']['point'], 100. / 3.)
            close(actual['point'], hidden['joint']['point'] - 100. / 3.)
            close(lower['point'], keep['lower']['point'] - 100. / 3.)
            close(keep['forced']['point'], keep['lower']['point'] + keep['forced_wrong']['point'])
            assert lower['point'] <= actual['point'] + 1.e-7
            assert hidden['joint']['point'] <= keep['upper']['point'] + 1.e-7
            for k in ('direct', 'informed'):
                close(comp['balancing'][k]['point'], full[k + '_joint']['point'] - full[k]['point'])
            for leaf in (gain, actual, lower):
                assert leaf['n'] == n and 0 < leaf['draws'] <= 10000
            kind = 'adjusted' if key == 'all' else 'ci'
            complete.append(row(*head, *(rate(full[k]) for k in (
                'local', 'row', 'hard', 'joint', 'direct', 'direct_joint', 'informed', 'informed_joint')),
                interval(gain, kind)))
            blank.append(row(*head, *(rate(hidden[k]) for k in ('local', 'row', 'fill', 'hard', 'joint')),
                rate(keep['forced']), rate(keep['forced_wrong']), interval(actual), interval(lower, kind)))

            if key == 'all':
                primary('Gain' + tag, gain, x['primary']['gain'])
                primary('Lower' + tag, lower, x['primary']['lower'])
                effect('Actual' + tag, actual, 'ci')
                for k in ('local', 'row', 'hard', 'joint', 'direct', 'direct_joint', 'informed', 'informed_joint'):
                    put(k.title().replace('_', '') + tag, rate(full[k]))
                for k in ('local', 'row', 'fill', 'hard', 'joint'):
                    put('Blank' + k.title() + tag, rate(hidden[k]))
                put('Unique' + tag, rate(keep['forced']))
                put('Wrong' + tag, rate(keep['forced_wrong']))
                put('Critical' + tag, num(mask['critical']['median'], 4))
            else:
                put(label + 'Joint' + tag, rate(full['joint']))
                effect(label + 'Gain' + tag, gain, 'ci')
                effect(label + 'Lower' + tag, lower, 'ci')

    body('FineComplete', complete)
    body('FineBlank', blank)
    return out

"""Offline value of buying a missing heading. Entries are model-based policy values."""
def clarify_table_add(ctx,d):
    if 'clarify' not in d:return {}
    out={}
    build,num=ctx['row'],ctx['arnum']
    def put(name,value):
        assert 'measure'+name not in out
        out['measure'+name]=lambda d,x=str(value):[x+'%']
    def interval(v):
        assert v['alpha']==.0125 and v['draws']==10000
        assert v['adjusted'][0]<=v['ci'][0]<=v['ci'][1]<=v['adjusted'][1]
        return '['+','.join(num(y,3) for y in v['adjusted'])+']'
    def close(x,y):assert abs(x-y)<1.e-7
    lines=[]
    keys=[('none','No query',15),('random','Random',18),('mixed_random','Mixed',18),('fill','Conflict',18),
          ('margin','Margin',18),('raw','Raw',18),('calibrated','Fitted',18),
          ('exact','Exact',18),('exact_calibrated','Exact fitted',18),('critical','Threshold',18),('all','Both',21)]
    for key,title,calls in keys:
        line=[title,calls]
        for t in ('25','3'):
            a=d['clarify'][t]
            z=a['levels'][key]
            close(z['net']['point'],z['repair']['point']-z['spoil']['point'])
            line.extend([num(z['id']['point'],2),num(z['net']['point'],3),num(z['repair']['point'],3),num(z['spoil']['point'],3)])
        assert len(line)==10
        lines.append(build(*line))
    for t,tag in [('25','First'),('3','Second')]:
        a=d['clarify'][t]
        assert (a['n'],a['masks'],a['seed'],a['display_pairs']['point'])==(166,498,27123167,123255)
        close(a['beta'],d['realprob'][t]['calibrated']['t'])
        v={k:x['net']['point'] for k,x in a['levels'].items()}
        close(v['random'],.5*(v['all']+v['none']))
        for name,ref in [('Random','random'),('Margin','margin')]:
            val=a['primary'][ref]
            close(val['point'],v['calibrated']-v[ref])
            put('Extra'+name+tag,num(val['point'],3,True))
            put('Extra'+name+tag+'CI',interval(val))
        put('ExtraCount'+tag,a['changed_net'])
        if v['all']>v['none']:
            put('ExtraFrac'+tag,num(100.*(v['calibrated']-v['none'])/(v['all']-v['none']),1))
    out['ExtraRows']=lambda d,x=tuple(lines):list(x)
    return out

"""ARC-Easy transfer table. Four rows, raw then frozen for each reader.

Columns: reader, beta, NLL, Joint minus Local/Fill/Hard, 90% lower bounds
over Local/Hard, fixed blank/minority percentages, retained after 5/20.
The paired primary intervals are separate macros for the caption or text.
"""


def transferfit_table_add(ctx, d):
    if 'transferfit' not in d:
        return {}
    row, num, signed = (ctx[k] for k in ('row', 'arnum', 'sig'))
    models = ctx['MODELS']
    assert [t for t, _ in models] == ['25', '3']
    out, rows = {}, []

    def close(a, b):
        assert abs(a - b) <= 1.e-7, (a, b)

    def text(key, value):
        assert key.isalpha() and key not in out
        out[key] = lambda d, value=value: [value + '%']

    def test(name, leaf, digits, count):
        assert leaf['n'] == count and leaf['blocks'] == 98 and leaf['draws'] == 10000
        close(leaf['alpha'], .05 / 4.)
        lo, hi = leaf['adjusted']
        assert lo <= leaf['ci'][0] <= leaf['ci'][1] <= hi
        text(name, num(leaf['point'], digits))
        text(name + 'CI', '[' + num(lo, digits) + ',' + num(hi, digits) + ']')

    def rate(leaf, n):
        if n == 0:
            assert leaf is None
            return 'n/a'
        assert leaf['n'] == n and leaf['blocks'] == 98
        assert -1.e-7 <= leaf['point'] <= 100. + 1.e-7
        return num(leaf['point'], 2)

    for t, label in models:
        result = d['transferfit'][t]
        suffix = {'25': 'First', '3': 'Second'}[t]
        assert result['reader'] == t and result['sender'] != t
        assert result['n'] == 784 and result['blocks'] == 98 and result['masks'] == 3
        assert result['panels'] == result['headings'] == 2352
        assert result['mixed_panels'] == 3 * result['mixed']
        close(result['rho'], .90)
        raw, cal = result['raw'], result['calibrated']
        close(raw['beta'], 1.)
        close(cal['beta'], result['validation']['beta'])
        assert .01 <= cal['beta'] <= 5.
        tests = result['primary']
        close(tests['nll']['point'], raw['nll']['point'] - cal['nll']['point'])
        close(tests['lower']['point'], cal['lower_local']['point'])
        test('measureTransferNll' + suffix, tests['nll'], 3, 2352)
        test('measureTransferLower' + suffix, tests['lower'], 2, 784)
        text('measureTransferBeta' + suffix, num(cal['beta'], 3))
        for fit in (raw, cal):
            assert fit['nll']['n'] == 2352
            for rule in ('local', 'hard'):
                assert fit['lower_' + rule]['point'] <= fit['joint_' + rule]['point'] + 1.e-7
            fields = [label, num(fit['beta'], 3), num(fit['nll']['point'], 3)]
            for key in ('joint_local', 'joint_fill', 'joint_hard', 'lower_local', 'lower_hard'):
                assert fit[key]['n'] == 784 and fit[key]['draws'] == 10000
                fields.append(signed(fit[key]))
            fields += [rate(fit['fixed_blank'], 2352),
                       rate(fit['fixed_minority'], result['mixed_panels'])]
            for step in ('5', '20'):
                data = fit['rounds'][step]
                close(data['retained']['point'], 100. * data['n_retained'] / 2352.)
                assert data['n_certified'] <= data['n_retained']
                fields.append(rate(data['retained'], 2352))
            assert len(fields) == 12 and all(field.strip() for field in fields)
            rows.append(row(*fields))
    assert len(rows) == 4
    out['TransferFitRows'] = lambda d, values=tuple(rows): list(values)
    return out

"""Numerically resolved ARC-Easy critical fractions and unique-leader rates."""


def rival_table_add(ctx, d):
    import math
    if 'rivals' not in d:
        return {}
    data = d['rivals']
    row, num, models = (ctx[k] for k in ('row', 'arnum', 'MODELS'))
    assert [t for t, label in models] == ['25', '3']
    sizes, levels = (3, 4, 6, 8), (25, 45, 50, 60, 75, 90, 99)
    result, rows, gaps = {}, [], []
    panels = 0

    def text(key, value):
        key = 'measureRival' + key
        assert key.isalpha() and key not in result
        result[key] = lambda d, v=value: [v + '%']

    def resolved(bracket, digits, maximum):
        lo, hi = bracket
        assert 0. <= lo <= hi <= maximum
        assert num(lo, digits) == num(hi, digits)
        return num(lo, digits)

    for t, label in models:
        suffix = {'25': 'First', '3': 'Second'}[t]
        for n in sizes:
            entry = data[t][str(n)]
            total, sharp = entry['all'], entry['sharp']
            assert entry['size'] == n and entry['n'] == total['n'] == 2352
            assert 0 < sharp['n'] == entry['n'] - entry['rest']['n']
            assert entry['unresolved'] == 0 and entry['triple_residual'] <= 1.e-8
            assert 0. <= entry['gap'] < 1.e-7 and 0. <= entry['cgap'] < 1.e-7
            gaps.append(entry['gap'])
            panels += entry['n']
            fields = [label, str(n), num(1. - math.log(2.) / math.log(n), 4),
                      resolved(total['median'], 4, 1.), str(sharp['n']),
                      resolved(sharp['mae'], 4, 1.)]
            previous = 0.
            for level in levels:
                rates = entry['rates'][str(level)]
                assert previous <= rates[0] == rates[1] <= 100.
                count = rates[0] * entry['n'] / 100.
                assert abs(count - round(count)) < 1.e-8
                previous = rates[0]
                fields.append(resolved(rates, 2, 100.))
                if level == 60 and n in (4, 8):
                    text(('Four' if n == 4 else 'Eight') + suffix, fields[-1])
            assert len(fields) == 13 and all(x.strip() for x in fields)
            rows.append(row(*fields))
    assert panels == 18816 and len(rows) == 8
    text('Displays', format(panels, ','))
    mantissa, exponent = format(max(gaps), '.2e').split('e')
    text('Gap', mantissa + r'\times10^{' + str(int(exponent)) + '}')
    result['RivalRows'] = lambda d, lines=tuple(rows): list(lines)
    return result


def compose(d):
    TABLES.update(cert_table_add(globals(),d))
    TABLES.update(fine_table_add(globals(),d))
    TABLES.update(clarify_table_add(globals(),d))
    TABLES.update(transferfit_table_add(globals(),d))
    TABLES.update(rival_table_add(globals(),d))
    TABLES.update(real_table_add(globals(),d))
    TABLES.update(size_table_add(globals(),d))
    TABLES.update(gain_table_add(globals(),d))
    TABLES.update(context_table_add(globals(),d))
    TABLES.update(matched_reader_table_add(globals(),d))
    TABLES.update(signed_reader_table_add(globals(),d))
    TABLES.update(attendance_table_add(globals(),d))
    TABLES.update(cq_table_add(globals(),d))
    TABLES.update(appraisal_table_add(globals(),d))
    TABLES.update(attr_table_add(globals(),d))
    TABLES.update(forecast_table_add(globals(),d))
    TABLES.update(cost_table_add(globals(),d))
    TABLES.update(social_table_add(globals(),d))
    TABLES.update(bridge_tables_add(globals(),d))
    TABLES.update(main_numbers_add(globals(),d))
    TABLES.update(revision_tables_add(globals(),d))
    TABLES.update(word_tables_add(globals(),d))
    TABLES.update(action_tables_add(globals(),d))
    TABLES.update(primary_tables_add(globals(),d))
    TABLES.update(new_tables_add(globals(),d))
    TABLES.update(contrast_tables_add(globals(),d))
    TABLES.update(tables_extra_add(globals(),d))

    out={}
    for k,h in EXPECT.items():
        s='\n'.join(TABLES[k](d))
        assert hashlib.sha256(s.encode()).hexdigest()==h, k
        # Preserve the independent check on canonical output before applying print labels.
        if k=='ProtectionChecks':
            assert s.count(' & CPU E &')==s.count(' & CPU F &')==2
            s=s.replace(' & CPU E &',' & Affect &').replace(' & CPU F &',' & Factual &')
        out[k]=s
    return out
EXPECT={'measureQuickRawFirst': 'fa2175d6bd172f2d82b0073dd73b586af55ec08256d22e18899a5f7535afe62d', 'measureQuickRawSecond': 'e1125af67c6b8a05b21312d89570786d45a4683a5f34624cca9636ba4c3bf879', 'CheckEarly': '12a86d1166170c89ce0dd6a2912d325f3e1632b498999238068f458bba2bc13c', 'CheckFast': 'de10d48690cd77e83f6ee1bc41cc43c281328ea0cb7d128d507d17242328a0ce', 'CheckExtended': 'f629d4f2e87ad3bea3b75229e544b8aad30a24a554c39d56942a9e896d949dcb', 'CheckScale': '230b2dc8309f6373ccc73bb3a0c92ea8550fe892705b9bb129ff65fa393194ec', 'measureFineGainFirst': '852e15f5f4a53aa7da5cf6359911ccf460440e06171a8388c51fb335a824e465', 'measureFineLowerFirst': '6fd36d72e95fe21835cf7426313c59141c214095d89ca949d1731490bb9ae18a', 'measureFineWrongFirst': 'd85973b843185a06144351e5cad29217cdf23918733017c72b4e5e382820469e', 'measureFineGainSecond': 'c41473b1827a34fcf8b1adf572ea168889f5cb8f3836a0439d99eb049dbd4f6f', 'measureFineLowerSecond': 'f30649c35b7017c4c261a413663598ffc9e078cc7ef4303d445769a32fc63f22', 'measureFineWrongSecond': '34d57804447ffb0fba4df8f6da88960d5ba970f84414616ddd07a5afb9e1633c', 'FineComplete': 'd11e4bb2b508288067e3288ed3d90273f3975631212afe0b603c93007dd9c8ca', 'FineBlank': '37aba236346ff9469667d7a7add59c50df1d06ef4b1bfd3def0ba2e9675f5e5e', 'measureExtraRandomFirst': '75ba47396f9b81eabd6e614da884b66a18cf460640638ee24091f5d937a16678', 'measureExtraRandomFirstCI': '480356825c6987312d7a66b68d67872bd9a668301151cf0d000869b3bca0694c', 'measureExtraMarginFirst': 'bcddd1c2a90078a1af86fa4cc2247a51b94e967beab79c76b4b1db9f83b9a607', 'measureExtraMarginFirstCI': 'f6cacc69f2fe07caa8d1edbdb0625343e39763d641390ecc778a7fd9df327e86', 'measureExtraCountFirst': 'd1ce334b6a7f364b1e97ebb9e661f6d4cf6e20aa741aba4b8f198417aea18326', 'measureExtraRandomSecond': '86048117094147ea4b236bb96b7d223cbd3f323e5ecf4c0753818b434134224d', 'measureExtraRandomSecondCI': '80afb810b1f89da6aff975a784a39a203a296462362baa9f9441a0ad56386e3b', 'measureExtraMarginSecond': 'b159e165fb5caa197ba1fcbf414a3d0769f49bb6030b223390e0078c028a75d9', 'measureExtraMarginSecondCI': '60d5516909e203ab37254ff7c8054591a14a857205eb9e31fd8419ce6eb2b4b1', 'measureExtraCountSecond': '1137d6133e74fa34175c38d9e45e9baa1ae4cffef0209f2385e93ee01c90bb8e', 'ExtraRows': 'dc3d0a3dc11d7cb29efb3476495d90985c952d0743e48ccd13f3dc6680ad3468', 'measureTransferNllFirst': '994222301de1273e183bdbfb8714f8564b0d377d9edba9cb4d5883d74eb3145b', 'measureTransferNllFirstCI': '26426fcf534026748649c9b13fb5466c65cf45f8ec7271dce7ea03c7543c560d', 'measureTransferLowerFirst': '32959039076bf6e18666ac44ad22a2ebd4e4040a60acaeb0ffb06859050dc084', 'measureTransferLowerFirstCI': 'd76c9d386338ef0cfcfd77ade02b5b56e08d713cbf16adc79ce754e9fbda07f6', 'measureTransferNllSecond': '4dc0691fbdea4f52d5a82feb7a82191de14e71a4abfd11942eb71a9848b341aa', 'measureTransferNllSecondCI': '885e5c812b685cc8207f24f4a57caf7caef60c67aa7eba4ec0b20fa6ed2c48d6', 'measureTransferLowerSecond': '2d48888ce65a89635e207f8859218c897e5d02743679b43e6941d15ec7357b54', 'measureTransferLowerSecondCI': '2d23b0b7baf859da48fb6144653644b6189b5dbf028aaf762f1e7d21776ed7e7', 'TransferFitRows': '578c2aeec7ebe876430b1e4eb6769e8f850a09a3a2ba7df854c9d9090c73f878', 'measureRivalFourFirst': '6abe53189d06f7d1e4ecc2336ff50258e00e6ac153135cc6b5600236d9ad9972', 'measureRivalFourSecond': '95cd74615f428af317d5ff273a7827cb8f84257c99b9aa550a361acb082f6cf6', 'measureRivalDisplays': '89a0ea02114e4ac44af94fa209e905013232c87fb102c64f52107bb4f7eafa8c', 'measureRivalGap': '167faffd3120253a77539f6e91d78051e3f49ea2673db4a6b45615790db676c0', 'RivalRows': '0c834c45cd2a54078c1fff6398df9e531d7891472123ae9a96fe1578eb89e01f', 'measurePracticalMixedPanelsFirst': 'b09301c56a34c9bd981060ce06d95a339b173b362fa9278ac88d7df17136dfb0', 'measurePracticalMixedPanelsSecond': 'c81e3574d9578c5d66bd15727a5a8d9751ab9ec58e8476613926caa953c7f7f0', 'PracticalRows': '85255f9365292200a4ec1212a1e7e6ff66b36bd425b1aad0c4a4ee29fe423246', 'PracticalSteps': '007a69885c01972aa230fefffac1ac486069d6bb85aabc5a2136be289f04ce14', 'ThresholdRows': '57908f36e9e13ee16828318f4c6c59293c38e28926fd600fe8e22f5cda03c246', 'ScaleRows': '4e3cc91bd451dfcd55955ca486dfdbeadebc7990456f90214585d38152370259', 'ScaleDetails': 'a355a12bbee3ae0cd0730b1766fae85bef9dd87010512095c3cc1edfe2ed91f8', 'ScaleTests': '48bb3a1effaadef09d9509b8d7e772896ff255d617474ab71b204567f58961b8', 'measureProtectFirst': '4f4fa6768f402e201cfe7aaa01a00d29717a8ae52c895cb2216cc0cc29d4881c', 'measureProtectFirstCI': '35843b81e8dd9e62544410b53d866a201a367c57ae9bccc1a4fc21c63adb2cca', 'measureProtectSecond': 'a52688cd4602136deafc4ff3a876538f0bcd8d63d95f52f207fd83443bcd15a2', 'measureProtectSecondCI': '6bb83fc8815dde8ea1bcfc3de293022081c891f68ba546cc7805fdc279e0d178', 'ProtectionRows': '2aa25490b5f4b95219538c51e349e03a4569b27ccf14ad5e118be5bcd727a083', 'ProtectionChecks': '291d87710d99d78d2987ce7b4c70c1cb8821faa98605e2930239d49716d3cdf8', 'measureScaleGainFirst': 'f1fce29c726d79555331c8689c1b2d5ed2bd1d1be74399bfcf01eb366192774c', 'measureScaleGainSecond': 'd21177ffa724b0dbe17af4936a81a1d303764b59f294b8b4ce985bfc930a77c0', 'ScaleValueRows': 'ef12a19cf0de19096a61660dc8371218d040989118a0db875262d8b2aa8391f4', 'ScaleIDRows': '8a6bee00abc81c5db699eefa49aed612b94a1f3e0766f7b19e65857ec099b69c', 'OddsFormRows': '8548949b6705794269cf847a163c08edf6ec1afcd417b5c12e63b643fbe4e178', 'OddsOriginalRows': 'c1a8ac07dfdaf70a889f92a6f6d5c60268b0fe93d4e60306ce34178e911f89aa', 'EligibilityRows': '721fbcbed4106e216860974cf099a44e7426004ea5f8f3a203ce64179937ace7', 'EligibilityScopeRows': '042ddbf340ae16728429bf4358ebe1062fbf8564d844b84e38cfd708dab0b5c9', 'measureMatchPlatform': '15f303d8c29e16b03bc6f4f84bc412ec63d1496b959cb50adff769f44190f4ae', 'measureMatchNetSecond': 'ce606271d5d3c74b683bc792498d0e26824c6794fe221a93c00a1e683edc1c94', 'measureMatchLocalSecond': 'e3c4bac93d0e0a5fd03a80fad35acf51fd65c9ba94222831b57bf980620dd35b', 'measureMatchGainSecond': '93876f3a35041f26fa8f4b7b2e507b65ce606199a7fe4eb386dc234f1c52ced2', 'measureMatchMidGainSecond': '460bcd3652ae050813ef7826464182917ab8c16e936935007c1ec0cb3cc7d21f', 'CQMatchedReader': 'aceea164b81f955962dbab187054f37cca78303084e42a995da80d552c828f1e', 'measureBitWordingFirst': '7ce7d873ad80dfdcd8ece4fa45db5ea629f284dab123fd9257881b8e056c5d2f', 'measureBitSwapFirst': '26a1a05c682758c14b3981cad3fef5037d6ec4806575a5d101d3ab781266258e', 'measureAffectSwapFirst': '697a0000442eb87d02f295cfebba6da5219cdc1919ef795d76550ed9499447fd', 'measureAffectSwapCIFirst': '63807b69543c7aad16bd4eee9512b030100852c8c0809f424b7412378cc20886', 'measureAffectGainFirst': 'f074483ea8cd93748eedf5140b0e1ec7269a232d575b3e5726a314746df67dab', 'measureAffectGainCIFirst': 'f9e44e4461b3aedd14679a7216dcf073f65120ca55f2afa8354dd7fce8dd16d4', 'measureBitWordingSecond': '12c79023350efa927b4fc140e9b98f441720c498fe29991bac2d3246c8767295', 'measureBitSwapSecond': '7ac1329b1ee98f78952613ad7c84e438f391c647d0a10ccbfc10649de7196ca9', 'measureAffectSwapSecond': 'ce4fe30c3eeab09ac43dc5ce47a672f6f321b4aa4218c95a3c3032590e451d6e', 'measureAffectSwapCISecond': '08f0039ae52f0deaae27339c90fc5e91dc189721fcd5195008b27388d7aad465', 'measureAffectGainSecond': '3cc95feb6e55a7f4f783e82880f41b3e1183fb0ec47cce220c5676e028500572', 'measureAffectGainCISecond': '76b1f50f2838f2d95019b51b97dd5b569a435064e0f1a1424a3b28777de359b2', 'BitWordingReader': '9e813bb655c9db094f749aaa67b8c7c88f9dddd0cba28f6470585d055662101a', 'SignedReaderMain': '2b567aac83409b534443ae0da14c296f90b22597fe8c86f8f34e72a516703a52', 'SignedReaderChecks': 'f6678a264c05d58ee7b0f35bf88029bb8942a2289166cedaeb35ab264b8d307c', 'measureCheckValueFirst': '3e80e7d1db7e95516b477de796826ef1308e7c6567fb5732b09f7a564b0c4ee3', 'measureCheckRandomFirst': '81428639d9efe8c23cc5d809c84c1d9559a4758b1beb9f0d17e9a19b7a593850', 'measureCheckValueSecond': '985dc6f819f524a48a4e90c232c29ffc81589120cfc35c5bdc76c3eee0e86320', 'measureCheckRandomSecond': 'efd6d5867d68341d60ac4b2ff05390a56f504de2d0997c212802fede6db72c5f', 'CQRecord': '2c6110ccbba128b01317492c03156964a2d9e89a51a1ee1ed958639408dfc5f7', 'measureCQGainFirst': 'a0f14bee2680881f7120fb10b804daf4e8ae23416ce8b255d9625d87c90af5d8', 'measureCQDirectFirst': '02c97cfee1a6e8823c15561263b03fdb0596048d5e19ebf87702d43825cf6972', 'measureCQGainSecond': 'd15a6b609544a893134c5c34e512e78ebedb34a9b42adfb319fc4a3809af0e3c', 'measureCQDirectSecond': 'c7cbcf65b36e9f97a514b06976196d56a3ff1a2b0193e58fc8d55aa5721a4629', 'CQReviews': 'fe950f420ca36b7f52fd29ad6ef7d3cef8a1567a4b76535ee7106a660599a234', 'CQPrimary': 'd56f784d19b03e16ab125c817548ca9dc0cebbc9c8f64475a8f102bb2ef32c32', 'CQPolicies': '3f33dbd8c3f73270da9e6b62891b80e928a7d4f216026919834c3a2aae928c30', 'CQActions': '587ebdf86c2cf3479d76c43fdc6f765039d81541ea515570c71803de48d477c6', 'measureProxyNFirst': 'd8262d34376e9081e5863558afe011c34a2932d00e2e0e910a38c9876d605253', 'measureProxyMeanFirst': 'fe4d629132d7e53b2ca9726ea5be45f97b9202417c7fcbd41ed7f2b8a5da5259', 'measureProxyNSecond': '18a90d31ffc3c5ddcec1c7bda5f193180cd625acc957b34bdaa20fb64ada99dc', 'measureProxyMeanSecond': 'ca463749727adde6614b939fbcd256fc12f0d83ba920fe370c745e8c77a03165', 'AppraiseEffects': 'ffdb7e2aaf94936a2e43b289a8d94d8a35a6dda070ef084a78489e5574ece1de', 'AppraiseWords': '62ac2806a17f9ecd4f30fc452e8f6c2898305cce13e0cfd6c7dde29ef51fe0d7', 'measureFlipBoth': '80a49661b4c9e3a4b51d72a4c888a7f0702cbf057df09bc1f5621f02469e1402', 'DecisionValue': '7fe6cca242f99491d86dacda46d43d02c8e175ea8644a19bb031708a981ec250', 'StrictModal': '1f3692250985ec047d647857fddd4daf66cca89a5bea5bbeb427cf5e293604eb', 'measureChatFullLossFirst': '531885c027500e31e0635e1c6ab89bafd220a8a71cd0b265779683964c861262', 'measureChatFullLossSecond': '138bbf752f6c981b00a0b4a4ae322bd062daba5a8f2e79f1484455a3aea0451c', 'ShareRepeat': '33fde5b1dcdc93b1d50f2b2c0d82a86c0fc3ca41d534c43fee84a54f8b9ab1de', 'measureChatFloorFirst': 'bcf980776bdb680ce047d80a6a7d4a369641786fd36028c5ace69933896fc465', 'measureShareScaleFirst': 'b8ca8212f144bb17075a1f0fa2d413099a47bcc368513c0d15949884556f81de', 'measureChatFloorSecond': '138bbf752f6c981b00a0b4a4ae322bd062daba5a8f2e79f1484455a3aea0451c', 'measureShareScaleSecond': '7157499b3c69299f40afae6f8acc6a1c0bde38a1ff2f18b1a037240dff8c4552', 'measureOpenGainFirst': 'b3a0de62345f6c880132b4421a9bf48c56f062bd50ead7200e112263bd726767', 'measureOpenGainSecond': '933090c889889fc4a3edd8858fb0cbc5d3d91ce6bd6069fbac382f8c3d65a443', 'OpenAnchor': 'c0b45f0830c4c14b25ff8b7d68ca60fc0d708667de1874a34fae765670ee71b4', 'OpenSplits': '7d2d217b30a84037d7a0386f1009c505795de07d14cd0a45203e370cc4f4dcc4', 'OpenVariants': '8167ffd6c6f1f13347eeaa4720b16e5d2dbb495f5e5b8b8789ee49705ccf89f2', 'RelayEffect': '14993102e3a023b0d899dc31d40f5b353a0309840d23cfe232ebd20d0f806f65', 'DecisionsGiven': 'b9c9855cf2a051b75d2f0c3b9e2b1f8cf72bd5a0c7ec1ce3326ba427f507f2c5', 'ControlsGiven': 'b32fade3ebb1f0c5eefb371186c1654875f653cf0ba48028c3712aeb0c634427', 'TraceRows': 'a4035641a796043e0068c9e5645ff337b377a371c47eef41804462349bdfc4aa', 'CorrectionPaths': '70efc91e9a1de172018370b3bcb45fa4a4ca75af2ec8d73faca0b0b552380822', 'FairHead': 'db1fc1308c883112c7a19f03db556854e70a2e0e8aa4695b9a1bfb84803d5a7c', 'FairTable': 'f4857f9524f6f66c03ed9c13a0df1c6538bb82763129ba03c2acfa1969d1d39d', 'VerdictRows': '350248de752392784952f6b1fb1340b11988c3b891cec5c91718f091e114544f', 'HeadingParts': 'fa2f201e55858c986030fa08c0a0f2eb85d769f7aff8a969147b257ac3f065d1', 'FillCompare': 'cd55ede1aae35120f340b41dc9edbe88409463b687525a8147c3c35281315d2d', 'measureHeadingHiddenFirst': 'a3f10ec7fbed2e2c484b903d963977253c1fcc8968c2884b79b08ffa70bd3814', 'measureHeadingHiddenSecond': 'a8625d8b1560c58e3fd55904648c5651a0bb93914f9d68f1408f1741c84c7e07', 'NearLabels': 'd2130b56904793b7ff05e6ef45739c3a3986d5e85c5a1158d15d1f12c959d90c', 'SwapValue': '2edbc606a2da28ad83292126555d15520741171995a6874e85bf90bb97a6dd17', 'OpenCentered': 'e1b6fdd09e521f1e7e191bd6a1a6b6d34fd97f1368f0703332c6ee9dd41e85f9', 'measureOpenCountFirst': '1b9b9666f7e9dfe567e117945ebaaa62f2bad99c312a6757deaed4ba2cd83a70', 'measureOpenCountSecond': 'c7a57e8268338487103404972ca6c0ea1a4043cbd5ab3ec94c8590110f19612a', 'SwapExtend': 'd2f741f1467a0f9ac51beca1f2b7d4448d16f95b3ae944e93e5adf69e1ecdf87', 'measureLateCacheFirst': '159325404f77493d1624ea20c7bf21006f91f9aea1ef981502a27984ef1a59bf', 'measureLateCacheSecond': '31be3c5b6e8703a0ac66ad19a66d703059982200b1e1dcba48a24b67a0a1cfb4', 'GoalPrecision': 'bf2eb98487378088c19a7a15b680d2a52fed9a179e8df162b4ee22e1001c5c14', 'FirstRows': '7c87a0b2888895344696875e1ad35cdb6448d39662ea8bdb1b97fe43eb4bc145', 'measureExampleLocal': 'bdc2c4ef7048a2501a0b762197d2f11e62592701435253f03e3d164ef1ee6df8', 'measureExampleJoint': '6f7a8594183b87f9ea7b22abe0d6ba7bd45dcae3cd9c086b93fc94be509caeb3', 'measureExampleGain': '275767a681308612bc110197ef369af9daebc0473c688caf5036eb5b43e16ad1', 'measureObjectFirst': '52e38a9898aa3911acc7402e225417fb30a82fa54d9fed51e5507dc2e108fd79', 'measureObjectSecond': 'fea37af9985909df3f70fb8134306c44217ff864bd7dd338dc788df076c75d0f', 'measureNameLevel': '0b787b872f5570fb31c9e57c7ff49ad7f0895412e7cfde5710845c290379f508', 'measureBeforeMove': '69ced08bb61c0797bc6bc728d40d0ae628ed3beebc49776328816259536fa35c', 'measureAfterMove': '32ee9ec69edb854ae8d373740552e1781b98a2cdb3f03def18af59a18bd5b846', 'measureWithinField': 'a63b8ecfbf604016c41b03de7d3979c82641280ff8d638b3473a500955c0b195', 'measureFixedBias': '5025a8525831d94153c56a26079e39d95094e661fd49b487c65182915710e105', 'measurePriorityPart': 'ca163125b85073c0ad5c6afa4067b59ee037e6ba15b304a3934b5e9a5aaf45f1', 'measureMovement': '6b3a0afa6ff0ad8b9888306873e246e6aca36f2e068201df1df37cfa3b6036eb', 'TopicByWord': 'fb6a2acff99e18cc79aa06889876561fbf045561bf39688cb36b38c9cc817069', 'SwapSource': '783af6d90e7113501c7f310c1ca45962edb4cc9331213648b6ff2dcc874a5f50', 'WithinCode': '2dac2ed047dbbc5766e6f8f30db16892337aedd5dd5c9b6dca9e8a8ad01fac7f', 'CodeTransfer': 'd59bc5019171bd693d298df239a59ad947f7ec014052c24266e1f3b3b2a97eb3', 'PairLookup': 'd2c412da512d8bdc3f6220c73afc50bef47580a23d90b2dd52e435d41f8ef73c', 'PrimaryRows': '575218b629ab88e9cb5bcfa319201e3aa3df1b56610db73922eff595bedb9add', 'ControlRows': '78996a355166b6d720eb0e573fe493b92d128a866bc9c52c93bb7aaef9697f7d', 'TopicRows': '009feaff7b22d8e87fd051150e0b0c385418fc41db67ebba7ae3f369de60c0bd', 'MainDecomp': 'af4114fde8b92690ea7165e38d5431bf4821eef63fcc6c8e2debb3fbf00f66f1', 'HoldReport': 'cc699bd682cb67cb8da51fd178b7a82c40f158b023f1272197fa8cf0ee3d914f', 'FixedComparison': '8796deb16954fb33c9fbf3af0d7b7b2b72b6a6e132d0800111a4bba1edb656cc', 'RelocationRows': 'd2c1274c3d41fd4777c4b82aec9d2c6cdb48e05b3a075c75fce62240819c254e', 'DialogGaps': 'd67020a4e896b1016de167d0261949943051b30dbe8add3a5446d4d28ad03988', 'BranchTable': '09a4badf069146402a39ca75f2a888fd5485ea24dc4650e78ce43b2a5c28a5d9', 'QuizTable': 'b32471067e418ef1d9cd066c3e0c45638e7f8e7a255ccbfcf689d02389f33dea'}

if __name__=='__main__':
    # Print a table body by giving its macro name, e.g. python tables.py PrimaryRows
    computed=compose(json.loads((Path(__file__).resolve().parent/'results.json').read_text()))
    for key in sys.argv[1:]:
        if key=='--list':print(' '.join(computed))
        else:print(key+'\n'+computed[key])
    prose=sum(k.startswith('measure') for k in computed)
    print('Verified',len(computed)-prose,'table bodies and',prose,'numerical references from the full precision results. Static entries are outside this test.')
