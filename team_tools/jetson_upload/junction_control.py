"""Image-only outer-route preview for the printed mat. No pose, camera calibration or odometry input."""
import numpy as np


def features(grid):
    # The first two rows mostly see the remote room rather than the printed mat.
    g=np.asarray(grid,dtype=np.float32)[...,2:,:,:]
    rgb=np.moveaxis(g,-1,0)
    r,bg,b=rgb[0],rgb[1],rgb[2]
    lum=.213*r+.715*bg+.072*b
    lo=np.percentile(lum,8,axis=(-2,-1),keepdims=True).astype(np.float32)
    hi=np.percentile(lum,85,axis=(-2,-1),keepdims=True).astype(np.float32)
    scale=np.maximum(hi-lo,48.)
    return np.stack((np.clip((hi-lum)/scale,-.25,1.35),np.clip((r-bg)/scale,-1,1)*2,
        np.clip((bg-b)/scale,-1,1)*2,np.clip((np.minimum(r,bg)-b)/scale,0,1)*2,
        np.clip((np.maximum(np.maximum(r,bg),b)-np.minimum(np.minimum(r,bg),b))/scale,0,1)*2),axis=-3).astype(np.float32)


def conv2(x,weight,bias):
    a=np.pad(x,((0,0),(1,1),(1,1)),mode="constant")
    c,h,w=x.shape;shape=((h+1)//2,(w+1)//2,c,3,3)
    st=a.strides
    view=np.lib.stride_tricks.as_strided(a,shape=shape,strides=(2*st[1],2*st[2],st[0],st[1],st[2]))
    y=np.dot(np.ascontiguousarray(view).reshape(-1,c*9),weight.T)+bias
    return np.maximum(y,0.).reshape(shape[0],shape[1],-1).transpose(2,0,1)


class Servo:
    def __init__(self,path):
        with np.load(str(path),allow_pickle=False) as data:self.weights={k:data[k] for k in data.files}
    def predict(self,rgb,direction):
        grid=rgb.reshape(28,8,28,8,3).mean((1,3),dtype=np.float32)
        return self.predict_grid(grid,direction)

    def predict_grid(self,grid,direction):
        w=self.weights;x=features(grid)
        for k in ("c1","c2"):
            x=conv2(x,w[k+"_w"],w[k+"_b"])
        x=np.maximum(np.dot(w["fc_w"],x.ravel())+w["fc_b"],0.)
        y=np.dot(w["out_w"],x)+w["out_b"]
        offset=6*(direction=="reverse")
        self.branch_probability=float(np.clip(y[offset+4],0.,1.))
        turn=float(np.clip(y[offset],-1.,1.))
        if "corner_first" in w:
            hidden=np.maximum(w["corner_first"].dot(x)+w["corner_bias"],0.)
            delta,logit=(w["corner_out"].dot(hidden)+w["corner_out_bias"])[2*(direction=="reverse"):2*(direction=="reverse")+2]
            probability=1./(1.+np.exp(-np.clip(logit,-35.,35.)))
            confidence=np.clip((probability-.50)/.36,0.,1.)
            turn=float(np.clip(turn+np.clip(delta,-.55,.55)*confidence,-1.,1.))
        logits=y[12:].reshape(3,29)
        prob=np.exp(logits-logits.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        return turn,prob
