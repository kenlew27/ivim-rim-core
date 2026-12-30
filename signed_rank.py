"""Rebuild every reported family from aligned paired scores, without pooling independent starts."""
import numpy as np, scipy, json,csv,sys,hashlib
from scipy.stats import wilcoxon
from pathlib import Path
if not __debug__:
    raise RuntimeError("Run without -O to keep study checks enabled.")
proj=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
base=Path(sys.argv[2]) if len(sys.argv)>2 else proj/"runs"/"statistics"
base.mkdir(exist_ok=True,parents=True)
read=lambda p:json.loads(p.read_text())
r=proj/'results';total='composite_total'
x=read(r/'evaluation_detailed.json');y=read(r/'nlls_subset_results.json')
z=read(r/'ood_evaluation.json');co=read(proj/'runs/direct_comparison/summary.json')
cpu=read(proj/'runs/overnight_checks/network.json')
assert y['patient_indices']==cpu['patient_indices']==list(range(801,1001))
out=[]
def add(f,c,key,pair,a,b,p,fac):
 d=np.asarray(a)-np.asarray(b)
 assert d.shape==(200,) and np.isfinite(d).all()
 stats=wilcoxon(d,alternative='two-sided',zero_method='wilcox',correction=False,method='auto')
 assert np.isclose(stats.pvalue,p,atol=1e-55,rtol=1e-7),(f,c,key,pair,stats.pvalue,p)
 out.append(dict(family=f,condition=c,outcome=key,pair=pair,W=float(stats.statistic),p=float(p),padj=min(1.,fac*p),lower=int((d<0).sum()),ties=int((d==0).sum()),delta=d.mean(),sd=d.std()))
for pair,v in y['wilcoxon_tests'].items():
 if pair=='ivim_net_vs_nlls':continue # excluded historical baseline, distinct from the independently trained IVIM-NEToptim comparator
 for i,s in enumerate(v['noise_levels']):
    j=x['noise_levels'].index(s)
    add(1,str(round(1/s)),'total',pair,x['methods'][pair.split('_vs_')[0]][total]['per_patient'][j],y['nlls'][total]['per_patient'][str(s)],v['p_values'][i],16)
for c,tests in z['statistical_tests'].items():
 if c=='id':continue
 for pair,values in tests.items():
    a,b=pair.split('_vs_')
    for k,h in values.items():
        arr=lambda m:z['conditions'][c][m][k]['per_patient']
        add(2,c,k[10:],pair,arr(a),arr(b),h['p_value'],72)
for pair,tests in co['contrasts'].items():
 a,b=pair.split('_vs_')
 path=proj/'runs/direct_comparison'/(a+'_cases.csv')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==read(path.with_name(a+'_evaluation.json'))['csv_sha256']
 with path.open() as f:allrows=list(csv.DictReader(f))
 for sigma,vals in tests.items():
    s=float(sigma)
    rows=[l for l in allrows if float(l['sigma'])==s and l['condition']=='id']
    assert [(int(row['case']),int(row['seed'])) for row in rows]==[(i,j) for i in range(801,1001) for j in co['training_seeds']]
    v=np.array([float(l[total]) for l in rows]).reshape((200,5)).T.mean(0)
    w=cpu['methods'][b][total]['per_patient'][cpu['noise_levels'].index(s)]
    add(3,str(round(1/s)),'total',pair,v,w,vals['p'],16)
    assert abs(out[-1]['delta']-vals['mean'])<1e-12
assert len(out)==104
for i in [1,2,3]:
 v=[d for d in out if d['family']==i]
 print(i,len(v),min(a['W'] for a in v),max(a['W'] for a in v),max(a['padj'] for a in v),max(a['ties'] for a in v))
print([o for o in out if (o['condition']=='ood_hypervascular' and o['outcome']=='tumor' and o['pair'] in ('cnn_vs_nlls','cnn_ref_vs_cnn')) or (o['condition']=='20' and 'unet' in o['pair'])])
print(np.__version__,scipy.__version__)
with (base/'paired_tests.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
