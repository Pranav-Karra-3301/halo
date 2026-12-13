import torch,statistics as st,importlib.metadata
import torch.nn.functional as F
from quack.gemm_interface import gemm_tuned,GemmConfig
print('quack',importlib.metadata.version('quack-kernels'))
torch.manual_seed(42)
kw=dict(device='cuda',dtype=torch.bfloat16)
def bench(f):
 for _ in range(4): f()
 a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 times=[]
 for _ in range(5):
  a.record()
  for step in range(20): f()
  b.record();b.synchronize()
  times.append(a.elapsed_time(b)/20)
 return st.median(times)
for rows in [8192,32768,131072,229376]:
 counts=torch.bincount(torch.randint(0,128,(rows,)),minlength=128)
 cu=F.pad(counts.cumsum(0).to(device='cuda',dtype=torch.int32),(1,0))
 for k,n in [(2304,2304),(1152,2304),(2304,1152)]:
  a=torch.randn(rows,k,**kw)
  for tr in [False,True]:
   b=torch.randn(128,n,k,**kw).mT if tr else torch.randn(128,k,n,**kw)
   base=lambda: F.grouped_mm(a,b,offs=cu[1:].contiguous())
   ref=base()
   torch.cuda.synchronize()
   bt=bench(base)
   for tile_n in [128,192,256]:
    try:
     c=GemmConfig(tile_m=128,tile_n=tile_n,cluster_m=1,cluster_n=1,device_capacity=10)
     def attempt():
      out=torch.empty_like(ref)
      gemm_tuned.fn(a,b,out,cu_seqlens_m=cu,config=c)
      return out
     candidate=attempt();torch.cuda.synchronize()
     exact=torch.equal(ref,candidate)
     err=None if exact else float((candidate-ref).abs().max())
     t=bench(attempt)
     print('TILE',rows,k,n,int(tr),tile_n,round(bt,5),round(t,5),round(bt/t,4),exact,err,flush=True)
    except Exception as e:
     print('FAIL',rows,k,n,tr,tile_n,type(e).__name__,str(e)[:110],flush=True)
     if rows==8192 and tile_n==128:
      import traceback;traceback.print_exc(limit=3)
