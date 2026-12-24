"""High-resolution near-row evidence for a stripe cut by the image boundary."""
import torch
from torch import nn
from torch.nn import functional as F


def edge_crops(image):
    strip=image[:,:,152:224,:]
    return torch.cat((strip[:,:,:,:80],torch.flip(strip[:,:,:,-80:],dims=[3])),dim=0)


class StripeCenter(nn.Module):
    """Align an already predicted coordinate with two dark-to-floor boundaries in the RGB row."""
    def __init__(self):
        super().__init__()
        col=torch.arange(224)
        widths=torch.tensor([3,4,5,6,7,8,9,11,13,16,20,24])[:,None]
        self.register_buffer("left",(col-widths).clamp(0,223).flatten())
        self.register_buffer("right",(col+widths+1).clamp(0,223).flatten())
        self.register_buffer("inside",(col-widths>=3)&(col+widths+1<=221))
        self.register_buffer("columns",col.float()+.5)
        self.register_buffer("rows",torch.tensor([199,200,201,139,140,141,79,80,81]))
        self.register_buffer("luma",torch.tensor([.2126*.229,.7152*.224,.0722*.225]).view(1,3,1,1))

    def forward(self,image,prior):
        # The normalization offset cancels in a spatial difference.
        strip=(image.index_select(2,self.rows)*self.luma).sum(1).reshape(-1,3,3,224).mean(2)
        padded=F.pad(strip,(3,2),mode="replicate")
        means=F.avg_pool1d(padded,3,stride=1)
        grad=means[:,:,3:]-means[:,:,:-3]
        entering=-grad.index_select(2,self.left).reshape(-1,3,12,224)
        leaving=grad.index_select(2,self.right).reshape(-1,3,12,224)
        contrast=torch.where(self.inside,torch.minimum(entering,leaving),torch.full_like(entering,-2.)).max(2).values
        delta=(self.columns-prior[:,:,None]).abs()
        score=torch.where(delta<=17.,contrast-.0017*delta,torch.full_like(contrast,-2.))
        best=score.argmax(2,keepdim=True)
        keep=(self.columns-(best.float()+.5)).abs()<2.8
        weight=(score-score.gather(2,best)+.038).clamp(0,.038)*keep.float()
        center=(weight*self.columns).sum(2)/weight.sum(2).clamp_min(.00001)
        clear=(contrast.gather(2,best).squeeze(2)>.046)&(score.gather(2,best).squeeze(2)>.026)
        return center,clear


class EdgeRefiner(nn.Module):
    def __init__(self,revision="near_border_v1"):
        super().__init__()
        self.revision=revision
        if revision in ("near_border_v2","near_border_v3"):
            self.stripe=StripeCenter()
        if revision=="near_border_v3":
            from .border_geometry import BorderGeometry
            self.boundary=BorderGeometry()
        self.features=nn.Sequential(nn.Conv2d(3,12,5,2,2),nn.BatchNorm2d(12),nn.ReLU(),
                                    nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),
                                    nn.Conv2d(20,28,3,1,1),nn.BatchNorm2d(28),nn.ReLU())
        self.mask=nn.Conv2d(28,1,1)
        self.summary=nn.Sequential(nn.Conv2d(28,24,3,2,1),nn.ReLU(),nn.Flatten(),
                                   nn.Linear(24*9*10,64),nn.ReLU(),nn.Linear(64,3))

    def evidence(self,crops):
        f=self.features(crops)
        pred=self.summary(f)
        # The signed distance to each border is an auxiliary training target.
        # Only an in-frame, visible coordinate is returned to the steering interface.
        return pred[:,0]*24.+12.,pred[:,1],pred[:,2],self.mask(f)

    def forward(self,image,xy,wp,road):
        crops=edge_crops(image)
        distance,visible,relevant,_=self.evidence(crops)
        left,right=torch.chunk(distance,2,dim=0)
        lg,rg=torch.chunk(visible,2,dim=0)
        lr,rr=torch.chunk(relevant,2,dim=0)
        u=xy[:,0,0]
        near=wp[:,0]
        # A distant black stripe is common at junctions. Require either spatial
        # agreement with the global head or decisive local evidence when it loses the near row.
        can_l=(lr>1.65)&(left<48.)&((u<67.)|((near<.40)&(lr>3.6)&(u<127.)))
        can_r=(rr>1.65)&(right<48.)&((u>157.)|((near<.40)&(rr>3.6)&(u>97.)))
        if self.revision in ("near_border_v2","near_border_v3"):
            # Keep a confident global near point inside the frame when the local
            # crop sees a different branch or only the edge of the printed mat.
            can_l=can_l&((u<12.)|(near<1.5)|((lg>.41)&(torch.abs(left-u)<8.)))
            can_r=can_r&((u>212.)|(near<1.5)|((rg>.41)&(torch.abs(224.-right-u)<8.)))
        if self.revision=="near_border_v3":
            near_distance=torch.cat((u,224.-u))
            hint=.65*distance+.35*near_distance.clamp(-20.,55.)
            local_x,strength=self.boundary(crops,hint)
            support=(relevant>1.5)&(strength>.052)&(near_distance<52.)&(local_x<34.)&((local_x-distance).abs()<14.)
            adjusted=torch.where(support,.87*local_x+.13*distance,distance)
            allowed=torch.where(support,.78*(local_x/.95).clamp(-9.,9.)+.22*visible.clamp(-5.,5.),visible)
            left,right=torch.chunk(adjusted,2,dim=0)
            lg,rg=torch.chunk(allowed,2,dim=0)
            sa,sb=torch.chunk(support,2,dim=0)
            can_l=can_l|sa
            can_r=can_r|sb
        choose_l=can_l&(~can_r|(lr>=rr))
        choose_r=can_r&(~choose_l)
        nx=torch.where(choose_l,left,torch.where(choose_r,224.-right,u)).clamp(.5,223.5)
        ng=torch.where(choose_l,lg,torch.where(choose_r,rg,near))
        # Retain the independent global road visibility gate.
        points=torch.stack((torch.stack((nx,xy[:,0,1]),dim=1),xy[:,1],xy[:,2]),dim=1)
        gates=torch.cat((ng[:,None],wp[:,1:]),dim=1)
        if self.revision in ("near_border_v2","near_border_v3"):
            close,clear=self.stripe(image,points[:,:,0])
            corrected=torch.where(clear&(gates>.4055),close,points[:,:,0])
            points=torch.stack((corrected,points[:,:,1]),dim=2)
        if self.revision=="near_border_v3":
            # A fully bounded stripe in the predicted fringe independently supports a visible near row.
            full,clear=self.stripe(image,xy[:,:,0])
            fx=full[:,0]
            agrees=(fx-u).abs()<12.
            plausible=((u<47.)&(fx<48.)&(lr>1.3))|((u>177.)&(fx>176.)&(rr>1.3))
            use=clear[:,0]&agrees&plausible&(road[:,0]>0.)&((near>.15)|(gates[:,0]>0.))
            nx=torch.where(use,fx,points[:,0,0])
            ng=torch.where(use,torch.maximum(gates[:,0],torch.full_like(ng,2.2)),gates[:,0])
            points=torch.stack((torch.stack((nx,points[:,0,1]),dim=1),points[:,1],points[:,2]),dim=1)
            gates=torch.cat((ng[:,None],gates[:,1:]),dim=1)
        return points,gates,road
