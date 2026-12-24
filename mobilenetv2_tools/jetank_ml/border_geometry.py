"""Estimate a clipped stripe centre from its RGB boundary and calibrated ground-plane width."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .camera import pixels_to_ground


class BorderGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        positions,slopes=np.meshgrid(np.arange(1.,52.),np.linspace(-2.0,2.0,33),indexing="ij")
        positions=positions.ravel();slopes=slopes.ravel()
        offsets=np.array([-18,-12,-6,0,6,12,18])
        cols=np.rint(positions[:,None]+slopes[:,None]*offsets).astype(int)
        valid=(cols>=2)&(cols<76)
        self.register_buffer("rows",torch.tensor(offsets+48,dtype=torch.long))
        self.register_buffer("samples",torch.tensor((np.clip(cols,0,79)+80*np.arange(len(offsets))).ravel(),dtype=torch.long))
        weights=valid.astype(float)*np.array([.55,.8,1.,1.5,1.,.8,.55])
        weights/=np.maximum(weights.sum(1,keepdims=True),1.)
        self.register_buffer("weights",torch.tensor(weights,dtype=torch.float32))
        self.register_buffer("u",torch.tensor(positions,dtype=torch.float32))
        self.register_buffer("positions",torch.zeros(len(positions)))
        self.register_buffer("rgb_weights",torch.tensor([.2126*.229,.7152*.224,.0722*.225]).view(1,3,1,1))

    def calibrate(self,cam,width):
        # Lens/mount calibration and printed width suffice. No world pose or track map is needed.
        centers=np.arange(-46.,69.,.12)
        ground=pixels_to_ground(np.column_stack((centers,np.full(len(centers),200.5))),cam)
        boundaries=[]
        for u in range(1,52):
            for slope in np.linspace(-2.,2.,33):
                q=pixels_to_ground([[u,200.5],[u+.3*slope,200.8],[u+.3,200.5]],cam)
                tangent=q[1]-q[0];normal=np.array([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
                if normal@(q[2]-q[0])<0:normal=-normal
                offset=(ground-q[0])@normal
                boundaries.append(centers[np.argmin(abs(offset+width/2))])
        self.positions.copy_(torch.tensor(boundaries,dtype=torch.float32))

    def forward(self,crops,prior):
        data=(crops.index_select(2,self.rows)*self.rgb_weights).sum(1)
        # Each template follows the brightward edge of the dark stripe at seven rows.
        pad=F.pad(data,(3,2),mode="replicate")
        avg=F.avg_pool1d(pad,3,stride=1)
        grad=(avg[:,:,3:]-avg[:,:,:-3]).clamp(-.08,.25)
        vals=grad.flatten(1).index_select(1,self.samples).reshape(-1,self.weights.shape[0],7)
        response=(vals*self.weights).sum(2)
        diff=(self.positions-prior[:,None]).abs()
        scores=torch.where(diff<18.,response-.0016*diff,torch.full_like(response,-1.))
        win=scores.argmax(1,keepdim=True)
        pos=self.positions.expand_as(scores).gather(1,win)
        nearby=(self.positions-pos).abs()<3.
        weight=(scores-scores.gather(1,win)+.024).clamp(0,.024)*nearby.float()
        dist=(weight*self.positions).sum(1)/weight.sum(1).clamp_min(1e-5)
        strength=response.gather(1,win).squeeze(1)
        return dist,strength
