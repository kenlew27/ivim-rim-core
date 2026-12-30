"""Reproduce the paired additions from saved case scores. No inference or fitting.
Python, NumPy. Pass the directory holding the three named CSVs and an output path.
"""
import csv, json, hashlib, sys
if not __debug__:
    raise RuntimeError("Run without -O to keep study checks enabled.")
from pathlib import Path
import numpy as np
cases=list(range(801,1001))
seeds=['42','123','456','789','2026']
params=['f','Dt','Dstar']
draws=np.random.default_rng(1241).integers(0,200,(10000,200))
def read(f):
    with f.open('r',encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def ci(v):
    return np.percentile(v[draws].mean(axis=1),[2.5,97.5])
def paired(a,b):
    d=b-a
    assert a.shape==b.shape==(200,) and np.isfinite(d).all()
    return [a.mean(),a.std(),b.mean(),b.std(),d.mean(),*ci(d)]
def analyze(src,out):
    out.mkdir(exist_ok=True,parents=True)
    names=['noise_cases.csv','supplied_cases.csv','cpu_shift_cases.csv']
    data={'sha256':{n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in names},
          'numpy':np.__version__,'components':{},'contrast':{},'tumor':{},'sensitivity':{}}
    for n in names[:2]:
        obs={}
        for row in read(src/n):
            if row['model'] not in ['unet','cnn_ref'] or row.get('draw','0')!='0':continue
            key=(row['model'],int(row['case']),row['seed'])
            assert key not in obs
            t,u=float(row['composite_total']),float(row['composite_tumor'])
            obs[key]=[t,u,t-u]
        assert len(obs)==1200
        c=np.array([obs['cnn_ref',i,''] for i in cases])
        u=np.array([[obs['unet',i,s] for s in seeds] for i in cases]).mean(axis=1)
        data['components'][n]=[paired(c[:,j],u[:,j]) for j in range(3)]
        assert np.allclose((u-c)[:,0],(u-c)[:,1]+(u-c)[:,2])
    # Each pair uses the identical phantom, noise and region definition.
    raw=read(src/names[2])
    def values(enc,tag):
        rows=[z for z in raw if z['encoder']==enc and z['run']==tag and z['condition']=='ood_heterogeneous']
        assert [int(z['case']) for z in rows]==cases
        score=np.array([float(z['composite_tumor']) for z in rows])
        ratio=np.array([[float(z['recovery_'+p]) for p in params] for z in rows])
        assert np.isfinite(score).all() and np.isfinite(ratio).all()
        return score,100*ratio,100*np.abs(ratio-1)
    pts=[]
    for enc in ['cnn','mlp']:
        a,r,e=values(enc,'stage1')
        for tag in ['original',*[f'{enc}_paired_s42_g{j}' for j in [2,5,10]],f'{enc}_original_order_s42_g5']:
            b,s,h=values(enc,tag)
            joint=(b[:,None]<a[:,None]) & (h>e)
            data['sensitivity'][enc+'_'+tag]=[int((b<a).sum()),*map(int,joint.sum(axis=0))]
            if tag!='original':continue
            data['tumor'][enc]=paired(a,b)
            for j,p in enumerate(params):
                data['contrast'][enc+'_'+p]=dict(error=paired(e[:,j],h[:,j]),
                    recovery=paired(r[:,j],s[:,j]),joint=[int(joint[:,j].sum()),*ci(joint[:,j]*100)])
                for i,case in enumerate(cases):
                    pts.append([enc,p,case,b[i]-a[i],h[i,j]-e[i,j],int(joint[i,j])])
    (out/'paired_summary.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'figure2_points.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['encoder','parameter','case','delta_tumor','delta_abs_contrast_pp','joint'])
        w.writerows(pts)
    print('Verified 200 cases per comparison, 5 U-Net starts and 12 heterogeneous-tumor model outputs per case.')
if __name__=='__main__':
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
