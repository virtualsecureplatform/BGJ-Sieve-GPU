import pathlib, re, sys
raw = [list(map(int, re.findall(r'-?\d+', s))) for s in pathlib.Path('../L_175_0.raw').read_text().splitlines()]
raw = [r for r in raw if r]
best = 12296107
for match in re.finditer(r'\[pos 0\].*?vec = \[([^\]]+)\]', re.sub(r'\x1b\[[0-9;]*m', '', pathlib.Path(sys.argv[1]).read_text(errors='replace'))):
    v = list(map(int, re.findall(r'-?[0-9]+', match[1])))
    if len(v) != 175 or not any(v):
        continue
    n2 = sum(x*x for x in v)
    if n2 < best and (v[0] - sum(x*r[0] for x,r in zip(v[1:],raw[1:]))) % raw[0][0] == 0:
        best = n2
        pathlib.Path(f'../solution_run7_{n2}.txt').write_text('['+' '.join(map(str,v))+']\n')
        print(f'Verified squared norm {n2}')
sys.exit(0 if best <= 12275397 else 1)
