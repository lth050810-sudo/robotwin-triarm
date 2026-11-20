"""Red bottom corner versus the blue top corner, measured after foundation completion."""
from pathlib import Path
import gzip,json,csv,sys,hashlib
import numpy as np
J=Path(__file__).resolve().parent
P=J.parent/'dp20-settle-nmDGa1/opportunity'
T=J.parent/'panda-teacher-20261116-ekwkkru_-data-v3/teacher-v3-0'
def read(p):return json.loads(p.read_text())
def stream(folder,lo,hi):
    with gzip.open(folder/'physical_trace.json.gz','rt') as f:
        dec=json.JSONDecoder();buf=''
        while True:
            buf=buf.lstrip(' \n\r\t[,')
            try:row,k=dec.raw_decode(buf)
            except ValueError:
                chunk=f.read(262144)
                if not chunk:return
                buf+=chunk;continue
            buf=buf[k:];s=row['step']
            if lo<=s<=hi:yield row
            if s>=hi:return
def collect(folder,name):
    decdir=folder/'decisions'
    ds=[read(p) for p in sorted(decdir.glob('decision-*.json')) if '-request' not in p.name]
    def op(d):
        p=d['payload']
        return p.get('action_type') or p['requests'][0]['op']
    def released(d,arm):
        cap=d['feedback']['policy_contact'];return op(d)=='continue_release' and d['returned_accepted'] and d['payload']['requests'][0]['arm']==arm and cap['pending'] is None
    start=next((d['index']+1 for d in ds if released(d,'arm_0')),None)
    if start is None or start>=len(ds):
        (J/(name+'-events.json')).write_text('[]')
        return []
    end=next((d['index'] for d in ds[start:] if released(d,'arm_1')),len(ds)-1)
    chosen=ds[start:end+1];by_step={}
    with (J/(name+'-physics.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['step','red_x_m','red_y_m','red_z_m','blue_x_m','blue_y_m','blue_z_m','gap_mm','xy_mm','red_vertical_velocity_mm_s']+[f'right_drive_{i}' for i in range(7)])
        for row in stream(folder,chosen[0]['observation_step'],chosen[-1]['end_step']):
            blue,red=np.asarray(row['poses'][:2]);b=blue[:3,3];r=red[:3,3]
            gap=1000*(r[2]-.025*abs(red[2,:3]).sum()-b[2]-.025*abs(blue[2,:3]).sum())
            xy=1000*np.linalg.norm(r[:2]-b[:2]);q=row['arm_feedback'][1]['tracking']['target'];by_step[row['step']]=(float(gap),float(xy),list(r),list(b))
            w.writerow([row['step'],*r,*b,gap,xy,row['velocities'][1][2]*1000,*q])
    events=[]
    for d in chosen:
        i=d['index'];payload=d['payload'];resp=d['feedback'];g,x,rc,bc=by_step[d['observation_step']];ge,xe,*_=by_step[d['end_step']]
        rows=payload.get('requests',payload.get('holding',[]));obs=decdir/d['observation_file']
        with np.load(obs) as z:
            q=z['control_target'].reshape(3,8)[1,:7];ee=z['ee'][1,:3]
        target=payload['action'][8:15] if payload.get('action_type')=='qpos' else None
        events.append(dict(i=i,op=op(d),accepted=d['returned_accepted'],start=d['observation_step'],end=d['end_step'],gap=g,xy=x,gap_end=ge,xy_end=xe,red=rc,blue=bc,right_ee=ee.tolist(),right_q=q.tolist(),right_target=target,members=[row['arm'] for row in rows],reason=resp.get('reason'),npz_sha=hashlib.sha256(obs.read_bytes()).hexdigest()))
    (J/(name+'-events.json')).write_text(json.dumps(events,indent=2))
    return events
if __name__=='__main__':
    if len(sys.argv)>1:collect(Path(sys.argv[1]),sys.argv[2])
    else:
        for n,f in [('teacher',T),('control',P/'retest')]:
            records=collect(f,n)
            for e in records:print(n,e['i'],e['op'],round(e['xy'],2),round(e['gap'],2),round(e['xy_end'],2),round(e['gap_end'],2))

