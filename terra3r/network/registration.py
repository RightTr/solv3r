import torch
import torch.nn.functional as F
from torch import nn
from terra3r.network.rope import RotaryPositionEmbedding2D
from terra3r.network.sah import rotate_xy


class Cross(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.q=nn.Linear(d,d)
        self.kv=nn.Linear(d,2*d)
        self.out=nn.Linear(d,d)
        self.rope=RotaryPositionEmbedding2D()
        self.rope.sparse=True

    def forward(self,x,y,pos,reverse=False,bias=None):
        def split(z):
            return z.reshape(len(z),z.size(1),2,-1).transpose(1,2)
        q=split(self.q(x))
        k,v=map(split,self.kv(y).chunk(2,-1))
        if reverse:
            q=self.rope(q,pos)
        else:
            k=self.rope(k,pos)
        # Softmax removes row constants. Add unnormalized matching logits for log A.
        att=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        return self.out(att.transpose(1,2).flatten(2))


class Registration(nn.Module):
    def __init__(self,mode,d=48):
        super().__init__()
        self.mode=mode
        self.z=nn.Linear(768,d)
        self.s=nn.Linear(768,d)
        self.ray=nn.Linear(2,d)
        self.loc=nn.Linear(2,d)
        self.u_self=nn.MultiheadAttention(d,2,batch_first=True)
        self.s_self=nn.MultiheadAttention(d,2,batch_first=True)
        self.u_read=Cross(d)
        self.s_read=Cross(d)
        self.fuse=nn.Sequential(nn.LayerNorm(d*2),nn.Linear(d*2,d),nn.GELU(),nn.Linear(d,d))
        self.queries=nn.Parameter(torch.randn(1,2,d)*.02)
        self.read=nn.MultiheadAttention(d,2,batch_first=True)
        self.out=nn.Sequential(nn.LayerNorm(2*d),nn.Linear(2*d,64),nn.GELU(),nn.Linear(64,3 if mode=='Y' else 2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        if mode=='K':
            self.camera=nn.Linear(768,d)
            self.reg=nn.TransformerEncoderLayer(d,2,2*d,dropout=0.,batch_first=True,norm_first=True)

    def forward(self,x,error,ablate=None,return_yaw=False):
        n=len(error)
        yaw=x['yaw']
        # Subtract the actual or synthetic prior before exposing positions to the probe.
        local=rotate_xy(x['xy']-error[:,None],yaw[:,None],inverse=True)
        pos=local.flip(-1)/2.8
        def hidden(k):
            z=x[k]
            return z[:,torch.randperm(z.size(1),device=z.device)] if ablate==k else z
        u=self.z(hidden('u'))+self.ray(x['ray'])
        s=self.s(hidden('s'))+self.loc(local/100)
        per=u.reshape(n*x['cam'].size(1),-1,u.size(-1))
        u=u+self.u_self(per,per,per,need_weights=False)[0].reshape_as(u)
        s=s+self.s_self(s,s,s,need_weights=False)[0]
        b=bt=None
        if self.mode in ('J','K') and ablate!='off':
            logits=x['bias']
            if ablate=='shuffle':
                logits=logits[:,torch.randperm(u.size(1),device=u.device)]
            b=(4*logits[:,None]).to(u.dtype)
            bt=b.transpose(-1,-2).contiguous()
        a=self.u_read(u,s,pos,bias=b) if self.mode!="L" else torch.zeros_like(u)
        c=self.s_read(s,u,pos,reverse=True,bias=bt) if self.mode!="L" else torch.zeros_like(s)
        tokens=self.fuse(torch.cat([torch.cat((u,a),-1),torch.cat((s,c),-1)],1))
        q=self.queries.expand(n,-1,-1)
        if self.mode=='K':
            cam=self.camera(hidden('cam'))
            q=q+cam.mean(1,keepdim=True)
        h=self.read(q,tokens,tokens,need_weights=False)[0]
        if self.mode=='K':
            h=self.reg(torch.cat((h,cam),1))[:,:2]
        raw=self.out(h.flatten(1)).float()
        xy=rotate_xy(raw[:,:2]*5,yaw)
        return (xy,raw[:,2]*.03) if return_yaw else xy



@torch.no_grad()
def candidates(matching, mask, keep, limit=512):
    valid = mask[0].bool().nonzero().flatten()
    if not len(valid):
        raise ValueError("No valid map tokens")
    if len(valid) <= limit:
        return valid
    q = matching['uav'].flatten(0, 1)[keep].float()
    k = matching['satellite'][valid].float()
    hits = (q @ k.T).argmax(1).unique()
    if len(hits) >= limit:
        return valid[hits[torch.linspace(0,len(hits)-1,limit,device=q.device).round().long()]]
    remaining = torch.ones(len(valid), device=q.device, dtype=torch.bool)
    remaining[hits] = False
    rest = remaining.nonzero().flatten()
    fill = torch.linspace(0,len(rest)-1,limit-len(hits),device=q.device).round().long()
    return valid[torch.cat((hits, rest[fill])).sort().values]


def registration_inputs(matching, mask, uav, spatial, cameras, rays, pos, location, initial, yaw, gsd):
    row, col = (pos.reshape(-1, 2).long()-1).unbind(-1)
    keep = ((row % 3 == 1) & (col % 4 == 1)).nonzero().flatten()
    if not len(keep):
        keep = torch.arange(len(row), device=row.device)
    ids = candidates(matching, mask, keep)
    def norm(x):
        return F.layer_norm(x.float(), (x.size(-1),))
    return dict(u=norm(uav.flatten(0,1)[keep])[None], s=norm(spatial[:,ids]),
                cam=norm(cameras[:,0])[None], ray=rays.reshape(-1,2)[keep][None],
                xy=(location[:,ids]-initial[6:])*gsd, yaw=yaw.detach()[None])
