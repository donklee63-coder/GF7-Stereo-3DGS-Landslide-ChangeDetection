from common9 import *
from io8 import io7
import numpy as np
from camera8 import Scene
from patch8 import Images
from scipy.stats import spearmanr
sc=Scene(True);sc.coeff=np.array(read(D/"camera9.json")["coeff"]);im=Images(sc)
out=[]
g=np.load(io7.B4/"real_renderer_evidence.npz")
with np.load(io7.S6/"outputs/injections/unaltered_T2.npz") as f:
    for j,k in enumerate(io7.LOOKS):
        a=im.coarse[j+2][0];b=f[k];sel=(g[k+"_score_mask"].astype(bool))&(im.coarse[j+2][1]>0)
        out.append(dict(view=k,n=int(sel.sum()),spearman=float(spearmanr(a[sel],b[sel]).statistic),archive_saturated_fraction=float(((b[sel]<=0)|(b[sel]>=1)).mean()),T2_native_crop=im.box[j+2],T1_native_crop=im.box[j]))
save("sampling_check.json",out)
print(out)
