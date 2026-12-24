"""Vectorized nearest-segment lookup for the original lap evaluator."""
import math
import numpy as np
from sim_core import Episode


class VectorEpisode(Episode):
    """Same segment projection and first-minimum tie rule as geometry.nearest_path."""
    def __init__(self,frame,*args,**kwargs):
        self.a=np.asarray(frame["layout"]["points"],float)[:,:2]
        self.ab=np.roll(self.a,-1,axis=0)-self.a
        self.l2=(self.ab**2).sum(axis=1)
        self.angle=np.arctan2(self.ab[:,1],self.ab[:,0])
        super().__init__(frame,*args,**kwargs)

    def nearest(self):
        xy=np.array([self.pose["x"],self.pose["y"]])
        d=xy-self.a
        t=np.clip(np.einsum("ij,ij->i",d,self.ab)/np.maximum(self.l2,1e-16),0,1)
        q=self.a+t[:,None]*self.ab
        diff=xy-q
        ds=np.einsum("ij,ij->i",diff,diff)
        ds[self.l2<1e-16]=np.inf
        i=int(ds.argmin());h=float(self.angle[i])
        return math.sqrt(float(ds[i])),i,float(t[i]),q[i],h,float(-diff[i,0]*math.sin(h)+diff[i,1]*math.cos(h))
