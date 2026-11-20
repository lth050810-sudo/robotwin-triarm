"""One-request-at-a-time local inference server; checkpoint-only action selection."""
import argparse,io,json,os,socket,zipfile
from pathlib import Path
import numpy as np
import torch
from .train import load_checkpoint
from .transport import send_reply,receive_frame,MAX_BYTES
from .observation import CAMERAS,LOW_DIM

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--socket',required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--release-grammar', action='store_true');p.add_argument('--audit-dir',type=Path);args=p.parse_args()
    torch.set_num_threads(4);model,metadata=load_checkpoint(args.checkpoint,'cuda:0')
    generator=torch.Generator(device='cuda:0').manual_seed(args.seed)
    address=Path(args.socket)
    if address.exists():raise FileExistsError(address)
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);server.bind(str(address));os.chmod(address,0o600);server.listen(1)
    print(json.dumps(dict(ready=True,checkpoint=args.checkpoint,step=metadata.get('step'))),flush=True)
    index=0
    try:
        while True:
            connection,_=server.accept()
            with connection:
                connection.settimeout(120);transaction=None
                try:
                    header=json.loads(receive_frame(connection));transaction=header['transaction_id'];raw=receive_frame(connection)
                    if header.get('rotation_representation','quaternion')!=model.config.get('rotation_representation','quaternion'):raise ValueError('Rotation representation does not match checkpoint')
                    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                        if sum(v.file_size for v in archive.infolist())>MAX_BYTES:raise ValueError('Expanded input too large')
                    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
                        lag_keys = {'copy_lag_feedback'} if model.config.get('copy_lag_feedback') else set()
                        if model.config.get('opening_targets'):lag_keys.add('opening_view')
                        if set(f.files)!=set(CAMERAS)|{'low'}|lag_keys:raise ValueError('Unexpected model inputs')
                        obs={}
                        for k in f.files:
                            a=f[k];shape=(3,model.low_center.numel()) if k=='low' else (3,3,240,320)
                            if k == 'opening_view':shape=(2305,)
                            if k == 'copy_lag_feedback':
                                shape = (5,)
                            if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError('Invalid tensor')
                            obs[k]=torch.from_numpy(a).unsqueeze(0).to('cuda:0')
                    contact = header['release_contact'] if args.release_grammar else None
                    audit = {} if args.audit_dir else None
                    prediction=model.predict_request(obs,generator,release_contact=contact,audit=audit)
                    if audit is not None:
                        audit.update(index=index,contact=contact,selected_kind=prediction['kind'],selected_members=prediction['members'].tolist(),duration=prediction['duration'])
                        with (args.audit_dir/'heads.jsonl').open('a') as log:
                            log.write(json.dumps(audit)+'\n')
                        if index == 49:
                            (args.audit_dir/'wire49.npz').write_bytes(raw)
                    index+=1
                    reply=dict(transaction_id=transaction,prediction={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in prediction.items()})
                except Exception as exc:reply=dict(transaction_id=transaction,error=str(exc))
                send_reply(connection,json.dumps(reply,allow_nan=False).encode())
    finally:
        server.close();address.unlink(missing_ok=True)

if __name__=='__main__':main()
