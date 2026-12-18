"""Fixed-support local descriptors with exact positive-affine invariance in non-flat windows."""
import cv2
import numpy as np
import torch


def box_sum(x,k):
    return cv2.boxFilter(x, cv2.CV_64F, (k,k), normalize=False, borderType=cv2.BORDER_CONSTANT)


def zncc_loss(a,b,visible):
    w=visible.astype(float)
    count=np.maximum(1.,box_sum(w,7))
    # Centre first to avoid cancellation in bright, nearly constant neighborhoods.
    x=a-a.mean(); y=b-b.mean()
    sx=box_sum(w*x,7); sy=box_sum(w*y,7)
    xy=box_sum(w*x*y,7)-sx*sy/count
    xx=np.maximum(0.,box_sum(w*x*x,7)-sx*sx/count)
    yy=np.maximum(0.,box_sum(w*y*y,7)-sy*sy/count)
    stable=(xx>1e-12)&(yy>1e-12)
    corr=np.divide(xy,np.sqrt(xx*yy),out=np.zeros_like(xy),where=stable)
    return 1.-np.clip(corr,-1.,1.)


def census_loss(a,b,visible):
    ap,bp,mp=(np.pad(q,2) for q in (a,b,visible))
    h,w=a.shape
    bad=np.zeros_like(a);num=np.zeros_like(a)
    for y in range(5):
        for x in range(5):
            if x==2 and y==2:continue
            sl=np.s_[y:y+h,x:x+w]
            ok=mp[sl]
            bad+=ok&((ap[sl]>a)!=(bp[sl]>b))
            num+=ok
    return np.divide(bad,num,out=np.full_like(a,.5),where=num>0)


def loss_image(name,pred,target,visible,model):
    if name=="zncc":return zncc_loss(pred,target,visible)
    if name=="census":return census_loss(pred,target,visible)
    if name!="photometric":raise ValueError(name)
    device=model.xyz.device
    a=torch.as_tensor(np.ascontiguousarray(pred[None]),dtype=torch.float32,device=device)
    b=torch.as_tensor(np.ascontiguousarray(target[None]),dtype=torch.float32,device=device)
    return model.loss(a,b)[0].cpu().numpy()


def self_check():
    rng=np.random.default_rng(1202)
    x=rng.random((31,29));y=rng.random((31,29));mask=rng.random(x.shape)>.13
    checks={}
    for name,func in (("zncc",zncc_loss),("census",census_loss)):
        d=np.max(np.abs(func(x,y,mask)-func(.37*x+.61,y,mask)))
        identical=np.max(np.abs(func(x,x,mask)[mask]))
        assert d<1e-10 and identical<1e-10,(name,d,identical)
        assert np.isfinite(func(np.ones_like(x),y,mask)).all()
        checks[name]=dict(affine_invariance_max_abs=float(d),identity_loss_max=float(identical))
    return checks
