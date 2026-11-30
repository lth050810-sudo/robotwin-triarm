"""Archived sensor-only consistency audit, including rejected wide unions."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label

def main():
    p=argparse.ArgumentParser();p.add_argument('runs',type=Path);p.add_argument('output',type=Path);a=p.parse_args();results=[]
    for folder in sorted(a.runs.glob('*/attempt/sensors')):
        row={'case':folder.parent.parent.name,'pixel_conventions':{}}
        for offset in (0.,.5):
            clouds=[[] for _ in range(3)];views=[[] for _ in range(3)]
            for view in range(4):
                path=folder/f'fine-{view}.npz'
                if not path.exists():continue
                f=np.load(path);rgb=f['rgb'].astype(float);d=f['depth'];k=f['intrinsic'];e=f['extrinsic']
                v,u=np.indices(d.shape);rays=np.stack((u+offset,v+offset,np.ones_like(u)),axis=-1)@np.linalg.inv(k).T
                world=(rays*d[:,:,None]-e[:,3])@np.linalg.inv(e[:,:3]).T
                valid=np.isfinite(world).all(axis=-1)&(d>0)&(abs(world[:,:,0])<.5)&(abs(world[:,:,1])<.5)&(world[:,:,2]>.65)&(world[:,:,2]<1.15)
                for i,c in enumerate((2,0,1)):
                    mask=valid&(rgb[:,:,c]>60)&(rgb[:,:,c]>rgb[:,:,[j for j in range(3) if j!=c]].max(axis=-1)*1.5+10)
                    labels,n=label(mask)
                    if not n:continue
                    sizes=np.bincount(labels.ravel());sizes[0]=0;points=world[labels==sizes.argmax()]
                    if len(points)<20:continue
                    top=points[points[:,2]>=np.quantile(points[:,2],.995)-.0003]
                    if len(top)<20:continue
                    lo,hi=np.quantile(top,[.001,.999],axis=0)
                    if np.any((hi-lo)[:2]<.04) or np.any((hi-lo)[:2]>.051):continue
                    views[i].append(dict(view=view,center_xy_mm=((lo+hi)[:2]*500).tolist(),bounds_xy_mm=(np.array([lo,hi])[:,:2]*1000).tolist(),span_xy_mm=((hi-lo)[:2]*1000).tolist(),pixels=len(top)))
                    clouds[i].append(top)
            details=[]
            for i in range(3):
                if not clouds[i]:details.append({'missing':True});continue
                union=np.concatenate(clouds[i]);lo,hi=np.quantile(union,[.001,.999],axis=0)
                rawlo=union.min(axis=0);rawhi=union.max(axis=0)
                details.append(dict(color=['blue','red','green'][i],views=views[i],
                    raw_union_span_mm=((rawhi-rawlo)[:2]*1000).tolist(),quantile_union_span_mm=((hi-lo)[:2]*1000).tolist(),
                    raw_union_exceeds_50mm=bool(np.any((rawhi-rawlo)[:2]>.05)),
                    center_intersection_lo_mm=np.max([np.array(v['bounds_xy_mm'])[1]-25 for v in views[i]],axis=0).tolist(),
                    center_intersection_hi_mm=np.min([np.array(v['bounds_xy_mm'])[0]+25 for v in views[i]],axis=0).tolist()))
            row['pixel_conventions'][str(offset)]=details
        results.append(row)
    with a.output.open('x') as f:json.dump(results,f,indent=2)
    for r in results:
        if r['case']=='2026112204-r1':print(json.dumps(r,indent=2))

if __name__=='__main__':main()
