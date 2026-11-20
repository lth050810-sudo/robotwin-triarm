from pathlib import Path
import json,collections
J=Path(__file__).resolve().parent
es=json.loads((J/'coverage.json').read_text()); s=collections.defaultdict(collections.Counter);eps=collections.defaultdict(set);err=collections.Counter();bad=collections.defaultdict(set)
for e in es:
 for r in e['rows']:
    if not r['pos']:continue
    ph=r['phase'];s[ph]['rows']+=1;s[ph]['true_hold']+=r['k']==4;s[ph]['pred_hold']+=r['pred']==4;s[ph]['correct_kind']+=r['pred']==r['k'];s[ph]['members_wrong']+=r['members']!=r['predmembers']
    if r['k']!=r['pred']:
        err[(r['k'],r['pred'])]+=1;bad[(r['k'],r['pred'])].add(e['id'])
        if r['k']==4 or r['pred']==4:eps[ph].add(e['id'])
out=dict(phases=s,episodes_with_hold_confusion={k:sorted(v) for k,v in eps.items()},confusions=[dict(teacher=a,pred=b,count=v,episodes=len(bad[(a,b)])) for (a,b),v in err.most_common()])
(J/'audit.json').write_text(json.dumps(out,indent=2));print(dict(s));print([(k,len(v)) for k,v in eps.items()]);print(out['confusions'][:10])

