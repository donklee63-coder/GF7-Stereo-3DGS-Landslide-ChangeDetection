from base20 import *
from match import far,med
from collections import defaultdict
pairs=defaultdict(dict)
for r in rows(next(R.glob('exp_stage17*'))/'matches.csv'):
    if r['group']=='post' and r['ref_ok']=='True' and r['width']=='150' and r['d1'].startswith('2020-07') and '2020-08-01'<=r['d2']!='2020-08-27':
        pairs[r['d1'],r['d2'],r['band']][r['id']]=float(r['E'])
out=[]
for k in ['1007','1005','15020']:
    for (d1,d2,band),p in sorted(pairs.items()):
        v=[p[i] for i in far if i in p and i!=k]
        if k in p and len(v)>=4:
            out.append(dict(id=k,d1=d1,d2=d2,band=band,rawE=p[k],nref=len(v),E=p[k]-med(v)))
    for r in rows(D/'same_scale_optical.csv'):
        if (r['id'],r['width'],r['omit15020'])==(k,'150','False'):
            vals=[a['E'] for a in out if a['id']==k and a['band']==r['band']]
            assert np.isclose(med(vals),float(r['E']))
if __name__=='__main__':table('date_pairs.csv',out)

