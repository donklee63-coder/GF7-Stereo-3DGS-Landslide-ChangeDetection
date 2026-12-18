"""Patch-wise fusion. Input rows must cover one motion family and one common mask.
No truth, IDs, alarm outcome, or comparator data enter ranking. Pure Python.
"""
import math
from statistics import median
from dataclasses import dataclass

VIEWS=('F','B')
METHODS=('S9','avg','F','B','min','jacobian','adaptive')

def amplitude(row):
    return float(row['dz_m'] if row['motion']=='vertical' else row['s_m'])

def gains(row):
    return tuple(100*(float(row[v+'_zero'])-float(row[v+'_loss']))/
                 max(1.e-12,float(row[v+'_zero'])) for v in VIEWS)

@dataclass(frozen=True)
class Patch:
    j: tuple
    weight: tuple
    observable: bool

    @classmethod
    def fit(cls,rows,n_F,n_B):
        """One robust secant slope per view. Fit once before comparing bins."""
        if min(n_F,n_B)<=0 or len({r['motion'] for r in rows})!=1:
            raise ValueError('invalid support or mixed motion models')
        nonzero=[r for r in rows if amplitude(r)]
        if len(nonzero)+1!=len(rows) or not nonzero:raise ValueError('missing grid or null')
        for v in VIEWS:
            if len({float(r[v+'_zero']) for r in rows})!=1:raise ValueError('changing reference loss')
            if not all(math.isfinite(float(r[v+k])) and float(r[v+k])>=0
                       for r in rows for k in ('_shift','_zero','_loss')):raise ValueError('invalid observation')
        j=tuple(median(float(r[v+'_shift'])/abs(amplitude(r)) for r in nonzero) for v in VIEWS)
        r=tuple(s*math.sqrt(n) for s,n in zip(j,(n_F,n_B)))
        total=sum(r)
        w=tuple(.25+.5*t/total for t in r) if total else (.5,.5)
        return cls(j,w,max(j)*5>=.45)

    def score(self,row,method='adaptive'):
        if method not in METHODS:raise ValueError(method)
        if method=='adaptive' and not self.observable:return None
        if not amplitude(row):return 0.
        f,b=gains(row)
        if method=='adaptive':return self.weight[0]*f+self.weight[1]*b
        if method=='avg':return .5*(f+b)
        if method=='F':return f
        if method=='B':return b
        if method=='min':return min(f,b)
        if method=='jacobian':
            return (self.j[0]*f+self.j[1]*b)/sum(self.j) if sum(self.j) else None
        w=[max(0,min(1,(float(row[v+'_shift'])-.25)/.25)) for v in VIEWS]
        primary=[v for weight,v in zip(w,(f,b)) if weight>=.8]
        return min((w[0]*f+w[1]*b)/sum(w),min(primary)) if primary else None

    def rank(self,rows,method='adaptive'):
        scored=[(self.score(r,method),r) for r in rows]
        viable=[(s,r) for s,r in scored if s is not None]
        if not viable:return None
        score,best=max(viable,key=lambda pair:(pair[0],-abs(amplitude(pair[1]))))
        return dict(peak=score,peak_z=float(best['dz_m']),peak_s=float(best['s_m']),
                    weak=bool(amplitude(best)) and max(float(best[v+'_shift']) for v in VIEWS)<.45)

def reversals(scored):
    """Ordered better/worse pairs, both gains strictly larger but score smaller.
    Count only comparable candidates. Numerical tolerance is in percentage points.
    """
    values=[(s,*gains(r)) for s,r in scored if s is not None]
    better=[(x,y) for x in values for y in values if x[1]>y[1]+1e-9 and x[2]>y[2]+1e-9]
    return len(better),sum(x[0]<y[0]-1e-9 for x,y in better)

def amplitude_after_detection(sign,values):
    """values = [(signed vertical change, horizontal travel, F gain, B gain)].
    Choose the equal-mean best amplitude conditional on detected direction.
    Flag competing sign, weak evidence and split view preferences separately.
    """
    pool=[r for r in values if r[0]*sign>0]
    order=lambda r:(sum(r[2:])/2,-abs(r[0]))
    best=max(pool,key=order)
    score=order(best)[0]
    margin=score-max([0.]+[order(r)[0] for r in pool if r!=best])
    return dict(z=best[0],s=best[1],mean_score=score,margin=margin,
                flag_conflict=score<=0 or any(order(r)[0]>=score for r in values if r[0]*sign<0),
                flag_split=any(max(r[j] for r in pool)>best[j] for j in (2,3)))

def decide(center,neighbors,cut,method="adaptive"):
    """End-to-end decision on prequalified S9-style loss rows.
    center / each neighbor is (rows, n_F, n_B) or None for unavailable support.
    Provide a separately calibrated threshold per method, arm and motion.
    two_step preserves S9 alarm/sign then selects the same-sign mean-best bin.
    """
    if not math.isfinite(cut) or cut<=0:raise ValueError("need positive calibrated threshold")
    if center is None:return None
    def predict(item):
        if item is None:return None
        return Patch.fit(*item).rank(item[0],"S9" if method=="two_step" else method)
    peak=predict(center)
    if peak is None:return None
    adjacent=[p for x in neighbors if (p:=predict(x)) is not None]
    if not adjacent:return None
    agree=sum(p['peak']>cut and p['peak_z']*peak['peak_z']>0 for p in adjacent)
    alarm=bool(peak['peak']>cut and agree)
    res=dict(**peak,alert=alarm,agree=agree,z=peak['peak_z'] if alarm else 0.,s=peak['peak_s'] if alarm else 0.)
    if alarm and method=='two_step':
        motion=[(float(r['dz_m']),float(r['s_m']),*gains(r)) for r in center[0]]
        res.update(amplitude_after_detection(res['z'],motion))
    if alarm:
        chosen=next(r for r in center[0] if float(r['dz_m'])==res['z'] and float(r['s_m'])==res['s'])
        res['weak']=max(float(chosen[v+'_shift']) for v in VIEWS)<.45
    else:res['weak']=False
    return res
