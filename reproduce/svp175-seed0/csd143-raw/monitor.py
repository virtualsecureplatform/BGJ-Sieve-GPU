import pathlib,time,sys
p=pathlib.Path('/proc')/sys.argv[1]
print('time,rss_kib,available_kib,swap_free_kib,read_bytes,write_bytes',flush=True)
while p.exists():
 try:
  d=dict(s.split(':',1) for f in (p/'status',p/'io',pathlib.Path('/proc/meminfo')) for s in f.read_text().splitlines() if ':' in s)
  print(int(time.time()),*(d[k].split()[0] for k in ['VmRSS','MemAvailable','SwapFree','read_bytes','write_bytes']),sep=',',flush=True)
 except (OSError,KeyError): pass
 time.sleep(10)
