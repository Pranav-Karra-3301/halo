import torch
from torch.nn import functional as F
from halo.kernels.grouped_mm import grouped_mm
torch.manual_seed(45); kw=dict(dtype=torch.bfloat16,device='cuda')
import quack.gemm_interface as qi
assert hasattr(qi.gemm_tuned,'fn')
def one(k,n,tr,count,empty,expanded):
 a=torch.randn(count,k,**kw,requires_grad=True)
 b=torch.randn(128,n,k,**kw).mT if tr else torch.randn(128,k,n,**kw)
 h=torch.randint(0,64 if empty else 128,(count,),device='cuda')
 ofs=torch.bincount(h,minlength=128).cumsum(0,dtype=torch.int32)
 dy=torch.randn(1 if expanded else count,n,**kw).expand(count,n)
 def check():
  z=grouped_mm(a,b,offs=ofs)
  dr=torch.autograd.grad(z,a,dy)[0]
  ref=F.grouped_mm(a.detach(),b,offs=ofs)
  dx=F.grouped_mm(dy.contiguous(),b.mT,offs=ofs)
  assert torch.equal(z,ref) and torch.equal(dr,dx),(float((z-ref).abs().max()),float((dr-dx).abs().max()))
  return z,dr
 z,dr=check()
 if not expanded:
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   z=grouped_mm(a,b,offs=ofs);dr=torch.autograd.grad(z,a,dy)[0]
  with torch.no_grad():
   a.normal_();dy.normal_();ofs.copy_(torch.bincount((127-h),minlength=128).cumsum(0,dtype=torch.int32))
  graph.replay()
  rz,rd=check()
  assert torch.equal(rz,z) and torch.equal(rd,dr)
 print('ok',k,n,tr,count,empty,expanded)
with torch.cuda.stream(torch.cuda.Stream()):
 for tr in [True,False]:
  for k,n in [(2304,2304),(1152,2304),(2304,1152)]:
   for ct,empty,bc in [(8192,False,False),(16384,False,False),(1231,True,False),(32768,False,False),(8192,False,True)]:one(k,n,tr,ct,empty,bc)
print('All 30 checks passed')
