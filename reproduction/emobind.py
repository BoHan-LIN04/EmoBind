"""EmoBind. Self-contained reference implementation. Python 3.9+, NumPy and SciPy.

Rows are candidate sources. Columns are reactions. Call forecast(S, m) on finite
pair scores, or consult(updates, reactions, reader) with a two-letter scoring
callback. The latter has the form reader(messages) -> (logit_A, logit_B).
Call python emobind.py to replay the frozen teams and an individual example.

For a source weight cap, call share_forecast. Use response_slopes, response_model,
request_forecast and request_threshold for the decision experiments.

For a panel with one missing heading, pass raw source-by-message log odds.
The checks mask the specified zero-based column. Run selfcheck() without data.

>>> S = [[12, 0, 0], [0, 11, 0], [0, 0, 10]]
>>> one_row_check(S, blank=2)['labels']
(0, 1, 2)
>>> early = iterate_check(S, blank=2, cycles=5)
>>> early['prediction'], early['label']
(2, None)
>>> iterate_check(S, blank=2, cycles=10)['label']
2

A certified label agrees with full balancing. It can still be incorrect.
The probability guarantee is for averaging log probabilities over at least m
distinct, valid pairs. It is not a lower bound on consultation accuracy.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize,linprog

def columns(S):
    return S-logsumexp(np.ascontiguousarray(np.sort(S,axis=0)),axis=0,keepdims=True)

def scores(logits):
    """Last two dimensions are rotations (Yes=A, Yes=B), then letters (A,B)."""
    x=np.asarray(logits,float)
    if x.shape[-2:]!=(2,2) or not np.isfinite(x).all():
        raise ValueError('Expected two finite logits per rotation and two rotations.')
    return np.stack([x[...,0,0]-x[...,0,1],x[...,1,1]-x[...,1,0]],-1)

def positive_fraction(d):
    return np.exp(-np.logaddexp(0.,-np.asarray(d,float))).mean(-1)

def vote(X,axis=0):
    supported=(np.abs(X-X.max(axis=axis,keepdims=True))<1.e-10).astype(float)
    return supported/supported.sum(axis=axis,keepdims=True)

def cut_balance(z,W=None):
    """Refine a near-doubly-stochastic assignment without subtracting from 1.

    Use indicators of the subtrees of a maximum spanning tree to parameterize
    the dual Newton step, up to a shared additive constant. Each cut compares
    two *positive* flows. The Hessian is computed as an edge sum, never as the
    difference of two nearly equal entries. A rare edge may have a tiny mass
    yet make a finite contribution to the requested log score.
    """
    z=np.array(z,dtype=float,copy=True)
    B,n,_=z.shape
    if n<2:return z
    if W is None:W=np.ones((B,1,n))
    e1,e2=np.triu_indices(n,k=1)
    remain=np.arange(B)
    for iteration in range(48):
        # Prim's algorithm in parallel on the current weighted graphs.
        u=z[remain];p=np.exp(u);w=W[remain]
        A=(p/w)@p.swapaxes(1,2)
        r=np.arange(len(p));visited=np.zeros((len(p),n),bool);visited[:,0]=True
        paths=np.zeros_like(p)
        for k in range(1,n):
            basis=np.where(visited[:,:,None]&~visited[:,None,:],A,-1.).reshape(len(p),-1)
            a,b=np.divmod(np.argmax(basis,1),n)
            visited[r,b]=True
            paths[r,b]=paths[r,a];paths[r,b,k]=1.
        # A row of T is the indicator of one side of a tree edge.
        T=paths[:,:,1:].swapaxes(1,2)
        positive=T@p;negative=(1.-T)@p
        inquiry=np.argsort(np.argsort(-positive,axis=-1),axis=-1)<T.sum(-1,keepdims=True)
        outgoing=(positive*~inquiry).sum(-1);incoming=(negative*inquiry).sum(-1)
        res=outgoing-incoming
        ok=(abs(res)/(outgoing+incoming)).max(1)<3.e-12
        remain=remain[~ok]
        if not len(remain):return z
        T=T[~ok];res=res[~ok];w=w[~ok]
        edges=A[~ok][:,e1,e2]
        C=T[:,:,e1]-T[:,:,e2]
        hess=(C*edges[:,None,:])@C.swapaxes(1,2)
        scale=np.sqrt(np.diagonal(hess,axis1=1,axis2=2))
        H=hess/scale[:,None,:]/scale[:,:,None]
        step=np.linalg.solve(H,(-res/scale)[...,None])[:,:,0]/scale
        y=(step[:,None,:]@T).swapaxes(1,2)
        y-=y.mean(1,keepdims=True)
        y/=np.maximum(1.,np.max(abs(y),axis=(1,2),keepdims=True))
        updated=u[~ok]+y/w
        z[remain]=updated-logsumexp(updated,axis=1,keepdims=True)
    raise ArithmeticError(('relative mass residual',remain[:5]))

def balance(L):
    """Full assignment. Column normalization is implicit in each row correction.
    Start with alternating scaling and use damped Newton steps near the solution.
    """
    n=len(L);shift=np.zeros(n)
    for j in range(1000):
        Q=columns(L+shift[:,None])
        p=np.exp(Q)
        gradient=p.sum(1)-1.
        if n==3:
            # A row total close to one can hide large *relative* errors on
            # very small off-diagonal probabilities. Express the residual
            # as outflow minus inflow at the row's largest entry instead.
            main=p.argmax(1)
            f=(1.-np.eye(3)[main])*p
            a=f.sum(1)
            b=((1.-np.eye(3))@p)[np.arange(3),main]
            if np.any(a+b==0.):raise ArithmeticError('Underflow in source weights.')
            gradient=a-b
            if np.max(abs(gradient)/(a+b))<3.e-12:return Q
        elif np.max(abs(gradient))<3.e-12:return cut_balance(Q[None])[0]
        if j<14:
            step=-np.log(p.sum(1))
        elif n==3:
            # The Hessian is a Laplacian. Pin the vertex of highest degree.
            flow=(p@p.T)*(1.-np.eye(3))
            degree=flow.sum(1)
            root=int(degree.argmax())
            h=np.eye(3)-flow/degree[:,None]
            h[root]=np.eye(3)[root]
            g=-gradient/degree;g[root]=0.
            step=np.linalg.solve(h,g)
            step/=max(1.,np.abs(step).max()/.65)
        else:
            jac=np.diag(p.sum(1)+1.e-12)-p@p.T
            step=np.linalg.solve(jac+1./n,-gradient)
            step/=max(1.,np.abs(step).max()/.65)
        shift+=step-step.mean()
    raise ArithmeticError('Projection has not converged. Check the numerical scale.')

def threshold(L):
    """Maximum mass that an unadjusted matrix can carry with unit row capacities."""
    n=len(L)
    v=linprog(-np.ones(n),A_ub=np.exp(L),b_ub=np.ones(n),bounds=(0.,1.),method='highs',
              options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    if not v.success:raise ArithmeticError(v.message)
    return float(-v.fun)

def worst_gain(L,Q,m):
    """Evaluate the guaranteed improvement for forecasts with additive log offsets."""
    change=Q-L
    row=change.mean(1)
    col=change[0]-row[0]
    if not np.allclose(change,row[:,None]+col[None,:],rtol=0,atol=1.e-8):
        raise ValueError('Expected a scaled matrix.')
    return float((np.sort(row)[:m]+np.sort(col)[:m]).mean())

def feasible_counts(prob,cost,m):
    """Find a mixture for the upper bound. Different LP bases can be ill-conditioned
    when a row is almost deterministic. Retry on an equilibrated equivalent LP.
    All solutions are checked for feasibility again after restoring cardinality.
    """
    n=len(prob)
    A=np.c_[prob,-np.ones(n)];E=np.r_[np.ones(n),0.][None,:]
    objective=np.r_[cost,1000.]
    for alg,scale,pre in [('highs',1.,True),('highs-ds',1024.,False),('highs-ipm',64.,False)]:
        res=linprog(objective,A_ub=scale*A,b_ub=np.full(n,scale),A_eq=scale*E,
              b_eq=[m*scale],bounds=(0.,1.),method=alg,options={'presolve':pre,
              'dual_feasibility_tolerance':1.e-9,'primal_feasibility_tolerance':1.e-9})
        if res.success and np.min(res.x)>=-1.e-8 and np.max(res.x)<=1.+1.e-8 and abs(res.x[:-1].sum()-m)<1.e-8:
            return res.x[:-1]
    # The full uniform assignment of column loads is a feasible initial point
    # with a nonnegative row allowance. Solve the same linear problem by SQP.
    b=np.full(n,m/n)
    initial=np.r_[b,max(0.,(prob@b).max()-1.)]
    c=objective/1000.
    res=minimize(lambda x:c@x,initial,jac=lambda x:c,method='SLSQP',
          bounds=[(0.,1.)]*(n+1),options={'ftol':1.e-13,'maxiter':500},
          constraints=(dict(type='eq',fun=lambda x:E@x-m,jac=lambda x:E),
                       dict(type='ineq',fun=lambda x:1.-A@x,jac=lambda x:-A)))
    if not np.isfinite(res.x).all():raise ArithmeticError('Invalid column loads')
    return res.x[:-1]

def certificate(L,Q,m):
    """A feasible mixture of size-m partial matchings gives an upper bound.
    Use b in [0,1]^n with sum b=m. Move surplus within columns if necessary.
    """
    low=worst_gain(L,Q,m)
    n=len(L)
    if m==n:
        hi=np.sum(np.exp(Q)*(Q-L))/n
        if not np.allclose(np.exp(Q).sum(1),1.,atol=1.e-8,rtol=0.):raise ArithmeticError('Capacity error.')
        return low,float(hi)
    if m==1:return low,0.
    prob=np.exp(Q)
    cost=(prob*(Q-L)).sum(0)
    loads=feasible_counts(prob,cost,m)
    # Restore the total after clipping the LP's tiny box residuals.
    # Both operations stay inside the box. Enforce the row bound below.
    b=np.clip(loads,0.,1.)
    mass=b.sum()
    if mass>m:b=b*(m/mass)
    elif mass<m:b=b+(1.-b)*((m-mass)/(len(b)-mass))
    assert np.all((b>=0.) & (b<=1.)) and abs(b.sum()-m)<2.e-12
    flow=prob*b[None,:]
    # Remove excess from overloaded rows and transfer that mass within its
    # original column to rows with spare capacity. The final loads still sum
    # to m and stay below one since total spare capacity exceeds excess.
    load=flow.sum(1)
    cap=np.maximum(1.-load,0.)
    clipped=flow/np.maximum(load[:,None],1.)
    freed=(flow-clipped).sum(0)
    flow=clipped+(cap/cap.sum())[:,None]*freed[None,:]
    B=flow
    if max(B.sum(0).max(),B.sum(1).max())>1.+1.e-8 or abs(B.sum()-m)>1.e-8:raise ArithmeticError('Invalid certificate.')
    i,j=np.nonzero(B>0)
    hi=(B[i,j]*(np.log(B[i,j]/B.sum(0)[j])-L[i,j])).sum()/m
    return low,float(hi)

def compact(L,m):
    """Maximize the sum of the m smallest c_j by introducing a scalar cutoff.
    We minimize sum(penalties) + sum(excess) - m*cutoff. Each excess must
    exceed cutoff - c_j and zero. No subsets of a matrix are enumerated.
    """
    n=len(L)
    cvec=np.r_[np.ones(n),-float(m),np.ones(n)]
    def parts(x):
        h=L-x[:n,None]
        c=-logsumexp(h,axis=0)
        return c,np.exp(h+c)
    def constraint(x):
        c,_=parts(x)
        return c-x[n]+x[n+1:]
    def derivative(x):
        _,q=parts(x)
        return np.column_stack((q.T,-np.ones(n),np.eye(n)))
    def solve(u):
        c=-logsumexp(L-u[:,None],axis=0)
        cut=np.sort(c)[m-1]
        x0=np.r_[u,cut,np.maximum(0.,cut-c)]
        z=minimize(lambda x:cvec@x,x0,jac=lambda x:cvec,method='SLSQP',
                bounds=[(0.,None)]*n+[(None,None)]+[(0.,None)]*n,
                constraints={'type':'ineq','fun':constraint,'jac':derivative},
                options={'ftol':3.e-13,'maxiter':400})
        # A common decrease while m or more penalties are positive
        # weakly improves the lower bound. Apply it before certification.
        u=np.maximum(z.x[:n],0.)
        u=np.maximum(u-np.sort(u)[-m],0.)
        return columns(L-u[:,None])
    y=solve(np.zeros(n));lo,hi=certificate(L,y,m)
    if hi-lo>1.e-6 or lo<-1.e-9:
        init=(L-balance(L)).mean(1)
        z=solve(init-init.min())
        if worst_gain(L,z,m)>lo:y=z
    return y

def forecast(S,m=None,verify=True):
    """Output probabilities, log probabilities and a certificate in natural units.
    Omitting m enforces full coverage. m=1 leaves the independent forecast alone.
    """
    S=np.asarray(S,dtype=float)
    if S.ndim!=2 or not 0<len(S)==S.shape[1] or not np.isfinite(S).all():
        raise ValueError('Use a nonempty square matrix of finite scores.')
    n=len(S)
    if m is None:m=n
    if not isinstance(m,(int,np.integer)) or not 1<=m<=n:raise ValueError('Specify an integer m from 1 through n.')
    L=columns(S)
    if m==1:Q=L
    elif m==n:Q=balance(L)
    elif m==2:
        others=np.array([logsumexp(np.delete(L,i,axis=0),axis=0) for i in range(n)])
        u=np.maximum(0.,np.sort(L-others,axis=1)[:,:2].mean(1))
        Q=columns(L-u[:,None])
    else:
        # Deterministic variable order based on sorted scores, never labels.
        i=np.lexsort(np.sort(L,axis=1).T)
        j=np.lexsort(L[i,:])
        Q=compact(np.ascontiguousarray(L[i][:,j]),m)
        Q=Q[np.argsort(i)][:,np.argsort(j)]
    low,high=certificate(L,Q,m) if verify else (worst_gain(L,Q,m),None)
    if low<-2.e-8 or (high is not None and abs(high-low)>1.e-5):
        raise ArithmeticError('Check the convex optimum on this matrix before using it.')
    return dict(probability=np.exp(Q),log_probability=Q,independent=np.exp(L),gain=low,upper=high)

def prompts(stem,options):
    for first,second in (tuple(options),tuple(options[::-1])):
        text=stem+'\nA. '+first+'\nB. '+second+'\nReply with A or B only.'
        yield [dict(role='system',content='You are a careful reader. Use only the statements provided.'),
               dict(role='user',content=text)]

def request(S,emotion):
    result=forecast(S)
    w=vote(result['probability'])
    t=vote(positive_fraction(emotion))
    return dict(result,priority=t,authors=w,request=w@t)

def consult(updates,reactions,reader):
    """updates is an ordered sequence of (field, public_text) pairs.
    Reaction order is unrelated to update order. Calls for a group of three: 24.
    """
    n=len(updates)
    if len(reactions)!=n:raise ValueError('Expected one reaction per reviewer.')
    def ask(s,terms):
        return scores([reader(q) for q in prompts(s,terms)])
    S=np.empty((n,n))
    for i,(field,text) in enumerate(updates):
        for j,message in enumerate(reactions):
            q='One person reviewed the '+field+' field and sent this public update:\n'+text
            q+='\nAnonymous reaction:\n'+message+'\nIs this reaction likely to have been written by the same person as that update?'
            S[i,j]=ask(q,['Yes','No']).mean()
    e=np.stack([ask('Reaction: '+r+'\nWhich emotion does this reaction express more strongly?',
                     ['confusion','relief']) for r in reactions])
    return request(S,e)

def replay_calls(package,t,i):
    case=package['cases'][i];team=package['runs'][t];row=team['links'][i]
    def responses(k):return [team['calls'][j][-1].strip() for j in row[k]]
    order=[case['names'].index(name) for name in package['names']]
    status=responses('status');comments=responses('reaction')
    updates=[(package['fields'][j],status[j]) for j in order]
    reactions=[comments[j] for j in case['note_order']]
    calls=iter(row['pairs']+row['affect'])
    def reader(q):
        message,n,k,values=team['calls'][next(calls)]
        if q!=message or n<=0 or k!=0:raise ValueError('Request differs from the archived prompt.')
        return values
    ans=consult(updates,reactions,reader)
    assert next(calls,None) is None
    return ans

from scipy.special import expit
from scipy.optimize import brentq
def share_forecast(S,limit=2./3,scalar=False):
    """Maximize the guaranteed mean gain in log probability.
    The true weight carried by any one author is at most limit in [1/2,1].
    Input scores can be rectangular. No truth, sample weights or identities are needed.
    Return log probabilities, certified floor, penalized row (-1 when inactive), threshold.
    With scalar=True, restrict the update to a common row penalty across all messages.
    """
    x=np.asarray(S,dtype=float)
    if x.ndim!=2 or min(x.shape)<2 or not np.isfinite(x).all() or not(.5<=limit<=1):
        raise ValueError('Finite matrix with at least two rows and columns and 0.5<=limit<=1 required.')
    L=x-logsumexp(x,axis=0,keepdims=True)
    log_odds=np.stack([x[i]-logsumexp(np.delete(x,i,axis=0),axis=0) for i in range(len(x))])
    weakest=np.sort(log_odds,axis=1)[:,:2]
    row=int(np.argmax(weakest.mean(1)))
    left,right=weakest[row]
    threshold=float(expit((left+right)*.5))
    if limit>=threshold or limit==1.:return L,0.,-1,threshold
    k=limit/(1-limit)
    b=log_odds[row];pos=np.argsort(b,kind='stable')
    def bisect_root(f,lo,hi):
        u,v=f(lo),f(hi)
        if u>=0:return lo
        if v<=0:return hi
        return brentq(f,lo,hi,xtol=1.e-14,rtol=1.e-14)
    if scalar or k==1.:
        # Ordinary constant offset corresponds to preserving the row cross ratios.
        g=lambda w:limit*expit(w-left)-(1.-limit)*expit(right-w)
        offset=bisect_root(g,0.,(left+right)/2.)
        if offset<=0:return L,0.,-1,threshold
        z=b-offset
    else:
        def T(v):return v-(k-1.)*np.logaddexp(0.,-v)
        total=2.*np.log(k)
        y=bisect_root(lambda v:(T(v)-T(left))-(T(total-v)-T(right)),total-right,left)
        tau=T(left)-T(y)
        z=np.array([bisect_root(lambda w:T(w)-T(v)+tau,v-tau,v) for v in b])
    loss=np.logaddexp(0.,-b)-np.logaddexp(0.,-z)
    boost=np.logaddexp(0.,b)-np.logaddexp(0.,z)
    increment=np.broadcast_to(boost,L.shape).copy()
    increment[row]=loss
    out=L+increment
    floor=float(limit*loss[pos[0]]+(1.-limit)*boost[pos[1]])
    if np.max(np.abs(logsumexp(out,axis=0)))>1e-9 or floor < -1.e-9:
        raise ArithmeticError('normalization or bound')
    return out,max(floor,0.),row,threshold

def all_losses(change,s):
    # Any admissible weighting is a mixture of the oriented pairs tested here.
    m,n=change.shape
    return np.array([s*change[i,j]+(1.-s)*change[k,h] for i in range(m) for k in range(m)
                     if i!=k for j in range(n) for h in range(n) if j!=h])

def response_slopes(Q1,Q2):
    """Fit the two exchange coefficients for choices from three people.
    Each argument has axes group, requested person, minority author.
    Q1 is for one concerned person, Q2 for two. Uses no task outcomes.
    """
    Q1,Q2=(np.asarray(p,float) for p in (Q1,Q2))
    if Q1.shape!=Q2.shape or Q1.ndim!=3 or not len(Q1) or Q1.shape[-2:]!=(3,3):
        raise ValueError('Use two equally sized panels of three-by-three responses.')
    for q in (Q1,Q2):
        if np.any(q<0) or not np.allclose(q.sum(1),1.,rtol=0,atol=1.e-7):
            raise ValueError('Columns must be distributions of requests.')
    a=np.trace(Q1,axis1=1,axis2=2).mean()
    b=np.trace(Q2,axis1=1,axis2=2).mean()
    return np.clip(np.array([.5*(a-1.),1.-b]),0.,1.-1.e-6)

def response_model(slopes,k):
    """Calibrated 3x3 response model with uniform intercept and k adverse statements."""
    if k not in (1,2):raise ValueError('The three statements must include both reactions.')
    slopes=np.asarray(slopes,float)
    if slopes.shape!=(2,) or not np.all((slopes>=0)&(slopes<1)):raise ValueError('Invalid calibration.')
    a=slopes[k-1]
    F=np.eye(3) if k==1 else (1.-np.eye(3))/2.
    return a*F+(1.-a)/3.

def request_forecast(S,Q):
    """Forecast a reader given each possible minority thread, with a complete bijection.
    S is the author-by-thread score matrix. Q is action by author.
    Output columns specify probabilities for actions. The log guarantee covers
    all columns with the same Q. There is no bound on an individual action.
    """
    S=np.asarray(S,float);Q=np.asarray(Q,float)
    if S.ndim!=2 or not len(S) or S.shape[1]!=len(S) or not np.isfinite(S).all():
        raise ValueError('Expected a finite square source matrix.')
    if Q.ndim!=2 or Q.shape[1]!=len(S) or not np.all(Q>0.) or not np.allclose(Q.sum(0),1.,atol=1.e-10,rtol=0.):
        raise ValueError('Q must have one positive action distribution per author.')
    baseline=Q@np.exp(columns(S))
    if not np.all(baseline>0):raise ArithmeticError('Underflow in action forecast.')
    B=np.log(baseline)
    totals=Q.sum(1)
    if len(Q)==len(S) and np.max(np.abs(totals-1.))<1.e-13:
        H=balance(B)
    else:
        H=B.copy()
        for _ in range(20000):
            H+=np.log(totals)[:,None]-logsumexp(H,axis=1,keepdims=True)
            H=columns(H)
            if np.max(abs(np.exp(H).sum(1)-totals))<2.e-12:break
        else:raise ArithmeticError('Request forecast failed to converge.')
    delta=H-B
    r=delta.mean(1)
    if np.max(np.abs(delta-r[:,None]-delta.mean(0)[None,:]+r.mean()))>1.e-9:
        raise ArithmeticError('Request adjustment is inconsistent.')
    gain=float(np.mean((np.exp(H)*delta).sum(0)))
    if gain< -1.e-8:raise ArithmeticError('Unexpected negative mean gain.')
    return dict(probability=np.exp(H),independent=baseline,gain=max(gain,0.),offset=r-r.mean())

def request_threshold(S,Q):
    """Compute r_Q by linear programming. Structural threshold, not empirical accuracy.
    A nearly singular response matrix can make these equalities ill-conditioned.
    """
    S=np.asarray(S,float);Q=np.asarray(Q,float)
    if S.ndim!=2 or not len(S) or not np.isfinite(S).all():raise ValueError('Supply finite scores.')
    n,m=S.shape
    if not m or Q.ndim!=2 or Q.shape[1]!=n or np.min(Q)<0 or not np.allclose(Q.sum(0),1.,rtol=0,atol=1.e-9):
        raise ValueError('Provide a distribution over actions for every author.')
    # Parameterize the equality exactly. If L has tiny probabilities, passing
    # Q[:,i] - (QL)[:,j] as equality coefficients can lose a feasible column
    # to the LP solver's small-coefficient cutoff. Every feasible column is
    # L[:,j] * b[j] + N @ z[j], where N is a basis for ker Q.
    from scipy.linalg import null_space
    L=np.exp(columns(S));N=null_space(Q);r=N.shape[1]
    H=np.zeros((n,m,m+m*r))
    for j in range(m):
        H[:,j,j]=L[:,j]
        H[:,j,m+j*r:m+(j+1)*r]=N
    # Columns sum to b by stochasticity, so their capacities are box bounds.
    u=np.concatenate([H.sum(1),-H.reshape(n*m,-1)],axis=0)
    v=np.r_[np.ones(n),np.zeros(n*m)]
    z=linprog(np.r_[-np.ones(m),np.zeros(r*m)],A_ub=u,b_ub=v,
              bounds=[(0.,1.)]*m+[(None,None)]*(r*m),method='highs',
              options={'primal_feasibility_tolerance':1.e-9,'dual_feasibility_tolerance':1.e-9})
    if not z.success:raise ArithmeticError('Check the LP solution.')
    T=H@z.x
    if T.min() < -2.e-8 or max(T.sum(0).max(),T.sum(1).max())>1.+2.e-8 or np.max(abs(Q@T-(Q@L)*z.x[:m]))>2.e-8:
        raise ArithmeticError('Check the channel constraints and scale.')
    return float(-z.fun)

def _panel_local(S, blank):
    """Validate, mask a copy of the raw scores and return log L."""
    import numpy as np
    from scipy.special import logsumexp

    if np.ma.is_masked(S):
        raise ValueError('Use explicit finite scores and specify blank separately.')
    x = np.asarray(S)
    if (x.ndim != 2 or x.shape[0] != x.shape[1] or len(x) < 2 or
            x.dtype.kind not in 'fiu' or not np.isfinite(x).all()):
        raise ValueError('Expected a finite real n by n log-odds matrix, n >= 2.')
    if (isinstance(blank, (bool, np.bool_)) or
            not isinstance(blank, (int, np.integer)) or not 0 <= blank < len(x)):
        raise ValueError('blank must be a zero-based column index.')
    if x.dtype.kind in 'iu' and max(abs(int(x.min())), abs(int(x.max()))) > 2**53:
        raise ValueError('Integer log odds exceed exact float64 precision.')
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        z = x.astype(np.float64, copy=True)
        z[:, blank] = 0.
        # Center first so a large common column offset cannot swallow log Z.
        z -= z.max(axis=0, keepdims=True)
        if not np.isfinite(z).all() or np.spacing(max(1., -z.min())) > 1.e-9:
            raise ArithmeticError('Score range too large for the certificate tolerance.')
        return z - logsumexp(z, axis=0, keepdims=True)

def _panel_result(l, q, blank, gain, upper, other, candidate, completion=None,
                  skip=None):
    """Apply the same guarded comparisons to both types of upper bound."""
    import numpy as np
    from scipy.special import logsumexp

    tie, slack, rho = 1.e-10, 1.e-7, .9
    with np.errstate(under='ignore'):
        # Test the additive offsets that make gain common to all permutations.
        delta = q - l
        err = delta - delta[:, :1] - delta[:1, :] + delta[0, 0]
        if (not np.isfinite(q).all() or not np.isfinite([gain, upper]).all() or
                np.max(np.abs(logsumexp(q, axis=0))) > 1.e-9 or
                np.max(np.abs(err)) > 1.e-8 or abs(delta.mean() - gain) > 1.e-8 or
                upper + 1.e-8 < max(0., gain) or
                (other is not None and not (-1.e-8 <= other <= upper + 1.e-8))):
            raise ArithmeticError('Unreliable forecast or score bounds.')
    lower = max(0., float(gain))  # Local is also feasible.
    upper = max(lower, float(upper))
    other = None if other is None else max(0., float(other))
    top = q.argmax(axis=0)
    unique = ((q.max(axis=0) - q) < tie).sum(axis=0) == 1
    prediction = int(top[blank]) if unique[blank] else None
    agrees = candidate is not None and prediction == candidate
    if completion is not None:
        agrees = agrees and unique.all() and np.array_equal(top, completion)
    same = bool(agrees and gain > other + slack)
    forced = bool(same and rho * gain > other + slack)
    retained = bool(skip is None and gain >= rho * upper + slack)
    return dict(status=skip or ('certified' if same else 'unresolved'),
                scope='all' if skip or completion is not None else 'blank',
                prediction=prediction, candidate=candidate, completion=completion,
                label=candidate if same else None, labels=completion if same else None,
                same=same, forced=forced, retained=retained, log_q=q,
                gain=float(gain), lower=lower, upper=upper, other=other)

def one_row_check(S, blank):
    """Try to certify every column by changing one source's weight.

    S[i,j] is a finite raw log odds for source i and message j, averaged
    over answer orders. Both indices start at zero. We zero column blank
    before normalizing. Assume exactly one message from each source.

    The returned prediction is the proposed forecast's unique blank leader,
    or None on a tie. candidate is the source left by the visible winners
    and completion lists their proposed source indices in column order.
    Only label and labels require certification. They are None on failure.
    If visible winners tie or collide, we return Local with a loose upper
    bound from uniform permutation weights. No full solve is run here.

    same proves agreement with the unique leaders of the balanced solution.
    forced proves agreement for every forecast with gain >= 0.90 C, ruling
    out even tied alternatives. Both cover the entire panel in this check.
    retained separately proves the current forecast earns >= 0.90 C.
    False means unresolved. None of these flags proves correct authorship.

    log_q contains the proposed log probabilities. Keep logs for scoring,
    since exponentiating very small entries may round them to zero.
    gain is their worst mean log score gain over Local in nats per message.
    lower and upper bracket its optimal value C. other caps the gain of
    forecasts allowing a competing leader in any column of completion.
    Tests use a 1e-7 numerical guard, without directed interval arithmetic.
    """
    import numpy as np
    from scipy.special import logsumexp

    l = _panel_local(S, blank)
    n = len(l)
    vis = np.arange(n) != blank
    best, winners = l.max(axis=0), l.argmax(axis=0)
    used = np.bincount(winners[vis], minlength=n)
    tied = np.any(((best[vis] - l[:, vis]) < 1.e-10).sum(axis=0) > 1)
    if tied or used.max() > 1:
        return _panel_result(l, l, blank, 0., -np.log(n) - l.mean(), None, None,
                             skip='visible_tie' if tied else 'collision')
    left = int(used.argmin())
    winners[blank] = left
    with np.errstate(under='ignore', invalid='raise', over='raise'):
        # log t stays finite even when the unclaimed row has tiny leakage.
        shift = .5 * (np.log(n - 1.) - logsumexp(l[left, vis]))
        z = l.copy()
        z[left] += shift
        normal = logsumexp(z, axis=0)
        q = z - normal
        # Evaluate the blank term directly to avoid subtracting large shifts.
        B = np.log(n) - np.logaddexp(0., np.log(n - 1.) - shift) - normal[vis].sum()
        U = np.log(n) - best[vis].sum()
    return _panel_result(l, q, blank, B / n, U / n, (U - np.log(2.)) / n,
                         left, tuple(winners.tolist()))

def iterate_check(S, blank, cycles=5):
    """Check the blank after exactly cycles row/column normalization pairs.

    Inputs and outputs follow one_row_check. Here same and forced certify
    only the blank, so labels and completion are always None. prediction
    comes from the current iterate Q. candidate is the unique blank leader
    of the doubly stochastic bound D. other caps the gain if a different
    source can lead the blank, including a tie. A tie in D leaves candidate
    and other unset. retained still concerns the whole mean score of Q.

    Inspect label for a certified source and prediction for an unverified
    choice. These flags describe this cycle only. An unresolved check can
    be followed by more cycles or full balancing. Probability underflow
    while forming D raises ArithmeticError.
    """
    import numpy as np
    from scipy.special import logsumexp, xlogy

    if (isinstance(cycles, (bool, np.bool_)) or
            not isinstance(cycles, (int, np.integer)) or cycles < 1):
        raise ValueError('cycles must be a positive integer.')
    l = _panel_local(S, blank)
    q, n = l, len(l)
    with np.errstate(under='ignore', invalid='raise', over='raise', divide='raise'):
        for _ in range(cycles):
            q = q - logsumexp(q, axis=1, keepdims=True)
            q -= logsumexp(q, axis=0, keepdims=True)
        p = np.exp(q)
        if np.any(p == 0.):
            raise ArithmeticError('Underflow while constructing the dual bound.')
        s = p.sum(axis=1, keepdims=True)
        h = s.max()
        D = (p + (h - s) / n) / h
        if (np.any(D <= 0.) or np.max(np.abs(D.sum(axis=0) - 1.)) > 1.e-12 or
                np.max(np.abs(D.sum(axis=1) - 1.)) > 1.e-12):
            raise ArithmeticError('Unreliable doubly stochastic bound.')
        u = (xlogy(D, D) - D * l).sum() / n
        b, a = np.sort(D[:, blank])[-2:]
        candidate = other = None
        if a - b >= 1.e-10:
            candidate = int(D[:, blank].argmax())
            m = (a + b) / 2.
            d = max(0., xlogy(a, a / m) + xlogy(b, b / m))
            other = u - d / n
    return _panel_result(l, q, blank, (q - l).mean(), u, other, candidate)

def selfcheck():
    """Demonstrate that predicting a source can precede certifying it."""
    import numpy as np

    S = np.diag([12., 11., 10.])
    fast = one_row_check(S, 2)
    early = iterate_check(S, 2)
    later = iterate_check(S, 2, cycles=10)
    if fast['labels'] != (0, 1, 2) or not fast['forced'] or not fast['retained']:
        raise AssertionError('Expected a certified completion.')
    if early['prediction'] != 2 or early['label'] is not None:
        raise AssertionError('Expected a prediction without a certificate.')
    if later['label'] != 2 or later['labels'] is not None or later['retained']:
        raise AssertionError('Expected only a blank certificate, no score proof.')
    tied = np.zeros((3, 3))
    collision = tied.copy()
    collision[0, :2] = 8.
    for scores, reason in ((tied, 'visible_tie'), (collision, 'collision')):
        if one_row_check(scores, 2)['status'] != reason:
            raise AssertionError('Expected the one-row test to abstain.')
        if iterate_check(scores, 2)['label'] is not None:
            raise AssertionError('Symmetric blank leaders cannot be certified.')
    return {'one_row': fast, 'cycle_5': early, 'cycle_10': later}

def submission_checks(A,R):
    import itertools
    # All orientations in a real report panel, including possible repeated authors.
    total=0
    for label in ['25','3','ll']:
        r=label+'reports__yes'
        if r not in A:continue
        for S in A[r].mean(-1):
            v,b,_,_=share_forecast(S,limit=2./3)
            assert np.max(abs(np.exp(v).sum(0)-1.))<1.e-8
            floor=all_losses(v-columns(S),2./3).min()
            np.testing.assert_allclose(floor,b,rtol=0.,atol=1.e-8)
            assert floor>=-1.e-8
            total+=1
    print('Verified the weighted author guarantee for',total,'report panels.')
    for label in ['25','3']:
        p='openbook__'
        if 'predicted'+label not in R or p+'link'+label not in A:continue
        raw=A[p+'choice'+label][:166,0]
        slots=np.exp(raw-logsumexp(raw,axis=-1,keepdims=True))
        aligned=sum(np.roll(slots[:,:,k],k,axis=-1) for k in range(3))/3
        a=response_slopes(aligned[:,[4,2,1]].transpose(0,2,1),aligned[:,[3,5,6]].transpose(0,2,1))
        np.testing.assert_allclose(a,R['predicted'+label]['alpha'],rtol=0.,atol=1e-8)
        nt=0
        for i,matrix in enumerate(scores(A[p+'link'+label][166:]).mean(-1)):
            for h in range(3):
                S=matrix.copy();S[:,h]=0.
                for k in (1,2):
                    Q=response_model(a,k)
                    ans=request_forecast(S,Q)
                    P=ans['probability'];L=ans['independent']
                    for o in itertools.permutations(range(3)):
                        np.testing.assert_allclose((Q[:,o]*np.log(P/L)).sum()/3.,ans['gain'],rtol=0.,atol=1e-8)
                    nt+=1
            if i<8:
                z=request_threshold(matrix,np.eye(3))
                np.testing.assert_allclose(z,threshold(columns(matrix)),rtol=0.,atol=5e-7)
                q=request_threshold(matrix,np.ones((3,3))/3)
                np.testing.assert_allclose(q,3.,rtol=0.,atol=5e-7)
                for ix in range(3):
                    partition=np.zeros((2,3));partition[0,ix]=1.;partition[1]=1.-partition[0]
                    z=linprog(-np.ones(3),A_ub=partition@np.exp(columns(matrix)),b_ub=np.array([1.,2.]),bounds=(0.,1.),method='highs')
                    assert z.success
                    np.testing.assert_allclose(request_threshold(matrix,partition),-z.fun,rtol=0.,atol=5e-7)
        print('Reader',label,'verified',nt,'calibrated request forecasts and all six permutations.')


def main():
    import gzip
    root=Path(__file__).resolve().parent
    A=np.load(root/'scores.npz',allow_pickle=False)
    R=json.loads((root/'results.json').read_text())
    selfcheck()
    submission_checks(A,R)
    test=queried=0
    package=json.loads(gzip.decompress((root/'reports.json.gz').read_bytes()))
    for t in ['25','3','ll']:
        p=t+'reports__'
        if p+'yes' not in A:continue
        l=[];b=[];y=[]
        for s,e,src,success in zip(A[p+'yes'].mean(-1),A[p+'emotion'],A[p+'source'],A[p+'strict']):
            out=request(s,e);u=forecast(s,2,verify=False)
            if t in package['runs']:
                copied=replay_calls(package,t,len(l))
                for field in ('probability','request','priority'):
                    np.testing.assert_allclose(out[field],copied[field],atol=1.e-8,rtol=0.)
                queried+=24
            truth=np.eye(3)[src]
            q=np.sum((u['log_probability']-columns(s))*truth,axis=0)
            assert np.sort(q)[:2].mean()>=-1.e-8
            l.append((out['authors']*truth).sum()/3);y.append(out['request']@success)
            b.append(u['gain']);test+=1
        metrics=R['primary'][t]['metrics']['soft']
        np.testing.assert_allclose([100*np.mean(l),100*np.mean(y)],[metrics['author'],metrics['final']],atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(np.mean(b),R['two_targets'][t]['methods']['partial']['cert'],atol=1.e-7,rtol=0.)
        print('Team',t,'author accuracy %.4f, final %.4f, mean guarantee for two %.6f'%(100*np.mean(l),100*np.mean(y),np.mean(b)))
        if t+'panels__ell' in A:
            # Independently check the compact solver on the first item at each registered size.
            z=A[t+'panels__ell'][0].mean(-1)
            rho=threshold(columns(z))
            for m in (1,2,3,4,5,6,7,8):
                out=forecast(z,m)
                if m<=rho-1.e-6:assert abs(out['gain'])<1.e-7
            print('Eight labels, maximum mass before adjustment %.5f'%rho)
    print('Replayed',queried,'binary calls with checked prompt and order.')
    print('Verified reference decisions and two-target protection for',test,'panels.')
if __name__=='__main__':main()
