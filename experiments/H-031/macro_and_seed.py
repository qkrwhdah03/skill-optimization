import json,statistics,glob,os
d=json.load(open('experiments/H-031/noise-b91.json'))['by_skill']['gepa-i1-c0']
common=set.intersection(*[set(v['runs']) for v in d.values()]); print('runs covering all 9 benches',len(common))
mac=[statistics.mean(v['acc'][v['runs'].index(r)] for v in d.values()) for r in sorted(common)]
tok=[sum(v['tok_mean'][v['runs'].index(r)] for v in d.values()) for r in sorted(common)]
print('macro',[round(m,3) for m in mac],'sd',round(statistics.stdev(mac),4),'range',round(max(mac)-min(mac),3)); print('sum-tok cv',round(statistics.stdev(tok)/statistics.mean(tok),4))
S="C:/Users/virgi/AppData/Local/Temp/claude/25d56858f00b5e29/3ecf1f19-06d6-4d88-ba36-d012061e5747/scratchpad/h028/runs/autoresearch/"
for sk in ("rep-state","rp-i1-compress-c0"):
  a={};b={}
  for i,dd in ((0,a),(1,b)):
    for f in glob.glob(S+f"*val-s{i}*/results/val/*/{sk}.jsonl"):
      bench=os.path.basename(os.path.dirname(f))
      for l in open(f,encoding='utf-8'):
        r=json.loads(l); dd[(bench,r['example_id'])]=r['correct']
  ks=a.keys()&b.keys(); print(sk,'seed0 vs seed1 val flip',round(sum(a[k]!=b[k] for k in ks)/len(ks),4),len(ks))
