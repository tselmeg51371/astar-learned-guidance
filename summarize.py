import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import json, pandas as pd, sys
pd.set_option('display.width', 200)
r = pd.concat([pd.DataFrame(json.load(open(f))).assign(src=f.split('_')[-1][:-5]) for f in sys.argv[1:]])
base = r[r.method == 'A*-Octile'][['i', 'exp']].drop_duplicates('i').rename(columns={'exp': 'base'})
r = r.merge(base, on='i'); r['eratio'] = r.exp / r.base
r['mname'] = r.src + ':' + r.method
g = r.groupby('mname').agg(exp=('exp', 'mean'), eratio=('eratio', 'mean'), ratio=('ratio', 'mean'),
     maxr=('ratio', 'max'), opt=('ratio', lambda x: (x < 1 + 1e-6).mean()), time=('time', 'mean'))
print(g.round(3).sort_values('exp'))
print(r.pivot_table(index='mname', columns='type', values='eratio', aggfunc='mean').round(2))
print(r.pivot_table(index='mname', columns='type', values='ratio', aggfunc='mean').round(3))
