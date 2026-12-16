import os,struct,concurrent.futures
def check(e):
 with open(e.path,'rb',buffering=0) as f:
  n,h,l,r=struct.unpack('<HQBB',f.read(12))
  assert (h,l,r)==(0xbc9ffae2ee20a672,33,175) and 0<n<=8192 and os.fstat(f.fileno()).st_size==4096+8192*156,e.path
 return int(e.name.split('_')[-1],16),n
with concurrent.futures.ThreadPoolExecutor(12) as t:
 a={}
 for d in ('0','1'):
  it=os.scandir('.pool/'+d)
  import itertools
  while entries:=list(itertools.islice(it,2048)):
   a.update(t.map(check,entries))
assert set(a)==set(range(290009)) and sum(a.values())==2375747481
print('Verified 290009 CSD 142 headers and sizes, 2375747481 vectors')
