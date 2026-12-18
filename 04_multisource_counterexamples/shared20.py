from dates20 import pairs,far,med,table
out=[]
for k in ['1007','1005','15020']:
    for d1,d2 in sorted(set((a,b) for a,b,c in pairs)):
        u,v=pairs[d1,d2,'B04'],pairs[d1,d2,'B08']
        shared=[i for i in far if i!=k and i in u and i in v]
        if len(shared)>=4 and k in u and k in v:
            out.append(dict(id=k,d1=d1,d2=d2,nref=len(shared),red=u[k]-med([u[i] for i in shared]),nir=v[k]-med([v[i] for i in shared])))
table('shared_dates.csv',out)
