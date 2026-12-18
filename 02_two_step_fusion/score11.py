"""Use frozen decision functions. No label, coordinate or test loss enters calibration."""
from env11 import *
from collections import defaultdict
from statistics import mean
from scipy.stats import binomtest
from fusion import decide,gains,amplitude
check()
cuts={(r['model'],r['method']):float(r['cut']) for r in rows(T/'summary.csv') if r['arm']=='native'}
def consensus(center,neighbors,cut):
    """Veto S9 slope alarms unless both views independently prefer this distance."""
    y=decide(center,neighbors,cut,'S9')
    if y and y['alert']:
        for j in (0,1):
            best=max(center[0],key=lambda r:(gains(r)[j],-abs(amplitude(r))))
            if amplitude(best)!=y['s']:
                return dict(y,alert=False,z=0.,s=0.)
    return y
def run(base,prefix):
    data=defaultdict(list)
    for r in rows(base/(prefix+'_losses.csv')):
        if r['arm']=='native':
            data[r['parent'],r['neighbor'],r['scenario'],r['motion']].append(r)
    support={(r['parent'],r['neighbor']):r for r in rows(base/(prefix+'_support.csv')) if r['arm']=='native'}
    truth=defaultdict(list)
    for r in rows(base/('truth.csv' if base==S9 else 'challenge_truth.csv')):
        truth[r['parent']].append(r)
    for (i,tag),c in support.items():
        if tag!='0':continue
        if base==S9 and c['role'] not in ('new_stable','heldout'):continue
        for target in [None]+truth[i]:
            tz,ts=(float(target['z']),float(target['s'])) if target else (0,0)
            case=target['scenario'] if target else 'observed'
            group=('stable' if base==S9 else 'background') if not target else ('slope10' if ts else 'main' if abs(tz) in [5,10] else 'weak' if abs(tz)==2 else 'offgrid')
            for mode in ['vertical','downslope']:
                if target and (mode=='vertical')==bool(ts):continue
                def item(j):
                    x=data.get((i,str(j),case,mode))
                    if not x:return
                    s=support[i,str(j)]
                    assert s['eligible']=='True'
                    assert len(x)==len(set(amplitude(a) for a in x))==(7 if mode=='vertical' else 4)
                    return x,int(s['n_F']),int(s['n_B'])
                center=item(0)
                adjacent=[item(j) for j in range(1,5)]
                for alg in ['S9','avg','adaptive','two_step']+(['consensus'] if mode=='downslope' else []):
                    cut=cuts[mode,'S9' if alg in ['two_step','consensus'] else alg]
                    y=consensus(center,adjacent,cut) if alg=='consensus' else decide(center,adjacent,cut,alg)
                    val=None if y is None else y['z' if mode=='vertical' else 's']
                    wanted=tz if mode=='vertical' else ts
                    yield dict(parent=i,block=c['block'],case=case,group=group,model=mode,method=alg,cut=cut,
                           support=min(int(c['n_F']),int(c['n_B'])),valid=y is not None,truth=wanted if target else None,
                           pred=val,z=y and y['z'],alarm=y and y['alert'],hit=bool(val and val*wanted>0) if target else None,
                           abs_error=abs(val-wanted) if target and y else None,weak=y and y['weak'],margin=y and y.get('margin'),split=y and y.get('flag_split'))
def stats(rr):
    bins=defaultdict(list)
    for r in rr:
        bins[r['group'],r['model'],r['method']].append(r)
        if r['group']=='background' and r['support']>=80:bins['bg80',r['model'],r['method']].append(r)
        if r['group']=='main':bins[r['case'],r['model'],r['method']].append(r)
    for (group,mode,alg),allr in bins.items():
        a=[q for q in allr if q['valid']]
        est=allr[0]['truth'] is not None
        yield dict(group=group,model=mode,method=alg,planned=len(allr),valid=len(a),alarms=sum(q['alarm'] for q in a),
               correct_direction=sum(q['hit'] for q in a) if est else None,
               exact=sum(q['abs_error']==0 for q in a) if est else None,
               mae=mean(q['abs_error'] for q in a) if est and a else None,
               dz_rms=mean(q['z']**2 for q in a)**.5 if a and not est else None,
               blocks=len({q['block'] for q in a}) if group=='stable' else None,
               alarm_blocks=len({q['block'] for q in a if q['alarm']}) if group=='stable' else None)
def compare(rr):
    sites=defaultdict(list)
    for r in rr:
        if r['group']=='main' and r['valid']:sites[r['parent'],r['method']].append(r['abs_error'])
    pairs=[];tests=[]
    for ref in ['S9','avg']:
        for i in sorted(set(k[0] for k in sites)):
            a,b=sites[i,'two_step'],sites[i,ref]
            if len(a)==len(b)==4:pairs.append(dict(site=i,ref=ref,new_mae=mean(a),ref_mae=mean(b),benefit=mean(b)-mean(a)))
        v=[q['benefit'] for q in pairs if q['ref']==ref]
        w=sum(x>0 for x in v);l=sum(x<0 for x in v)
        tests.append(dict(ref=ref,n=len(v),wins=w,losses=l,ties=len(v)-w-l,benefit=mean(v) if v else None,p=binomtest(w,w+l).pvalue if w+l else 1.))
    tests.sort(key=lambda q:q['p'])
    tests[0]['holm']=min(1.,2*tests[0]['p'])
    tests[1]['holm']=max(tests[0]['holm'],tests[1]['p'])
    return pairs,tests
if __name__=='__main__':
    rr=list(run(S9,'test'))+list(run(P,'challenge'))
    result=list(stats(rr))
    for a in result:
        if a['group']=='stable' and a['method']=='S9':
            assert (a['blocks'],a['alarm_blocks'])==(10,1 if a['model']=='vertical' else 3)
    for i in range(0,len(rr)):
        a=rr[i]
        if a['method']=='two_step':
            b=rr[i-3]
            assert b['method']=='S9' and b['alarm']==a['alarm'] and (not a['alarm'] or a['pred']*b['pred']>0)
    pairs,tests=compare(rr)
    write('decisions.csv',rr)
    write('summary.csv',result)
    if pairs:write('pairs.csv',pairs)
    put('metrics.json',dict(results=result,tests=tests,geometry=read(P/'geometry.json')))
    print(tests)

