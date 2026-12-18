from score11 import *
import math
from collections import Counter
def verify():
    assert sha(P/'sites.json')=='5c04a8569d4706129e66e608f1c01ac185455a4891aa24fd0380ae3a58e9ac1d'
    ss=read(P/'sites.json')
    assert all(s['track_m']>65 and s['clean']>=.4 and 5<=s['slope_deg']<=50 for s in ss)
    assert all(math.dist([a['e'],a['n']],[b['e'],b['n']])>=120 for a in ss for b in ss if a!=b)
    rec=rows(P/'stamp_checks.csv')
    assert len(rec)==18*len(ss) and all(r['outside_equal']=='True' and int(r['changed_dn'])>0 for r in rec)
    rr=list(run(S9,'test'))+list(run(P,'challenge'))
    def same(name,data):
        assert rows(P/name)==[{k:str(v) if v is not None else '' for k,v in q.items()} for q in data],name
    same('decisions.csv',rr)
    same('summary.csv',list(stats(rr)))
    pairs,tests=compare(rr)
    same('pairs.csv',pairs)
    assert read(P/'metrics.json')==dict(results=list(stats(rr)),tests=tests,geometry=read(P/'geometry.json'))
    old={(q['parent'],q['motion']):q for q in rows(S9/'center_decisions.csv') if q['arm']=='native' and q['scenario']=='observed'}
    for q in rr:
        if q['group']=='stable' and q['method']=='S9':
            x=old[q['parent'],q['model']]
            assert x['alert']==('' if not q['valid'] else str(q['alarm']))
            assert x['z']==('' if not q['valid'] else str(q['z']))
    g=read(P/'extra_geometry.json')
    if g['thinned']:
        used={q['block'] for q in rows(S8/'collar_tracks.csv')+rows(S9/'fresh_observations.csv')}
        extra=rows(P/'extra_closure.csv')
        assert not used&{q['block'] for q in extra}
        for k in ['all','kept','passed']:
            a=[float(q['post_dz_m']) for q in extra if k=='all' or q[k]=='True']
            assert len(a)==g[k]['n'] and (not a or math.isclose(mean(t*t for t in a)**.5,g[k]['rmse']))
    print('PASS',len(rec),'injection receipts,',len(rr),'decisions, archived controls, paired tests, geometry counts')
if __name__=='__main__':verify()
