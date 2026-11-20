"""Local-only bounded framing. No task logic or fallback actions."""
import io,json,socket,uuid
import numpy as np
from .observation import encode_observation

MAX_BYTES=16*1024*1024
def _exact(sock,count):
    result=bytearray()
    while len(result)<count:
        chunk=sock.recv(count-len(result))
        if not chunk:raise ConnectionError('Inference connection closed')
        result.extend(chunk)
    return bytes(result)
def send_frame(sock,payload):
    if len(payload)>MAX_BYTES:raise ValueError('Oversized inference message')
    sock.sendall(len(payload).to_bytes(4,'big')+payload)
def receive_frame(sock):
    length=int.from_bytes(_exact(sock,4),'big')
    if length>MAX_BYTES:raise ValueError('Oversized inference message')
    return _exact(sock,length)
def send_reply(sock,payload):
    try:
        send_frame(sock,payload)
        return True
    except (ConnectionError,TimeoutError,OSError):
        return False
def validate_reply(reply,transaction_id):
    if reply.get('transaction_id')!=transaction_id:raise ValueError('Stale inference response')
    if 'error' in reply:raise ValueError(reply['error'])
    return reply['prediction']

class PolicyClient:
    def __init__(self,path,timeout=120,include_time=False,rotation_representation='quaternion'):
        self.path=path;self.timeout=timeout;self.history=[];self.include_time=include_time;self.rotation_representation=rotation_representation
    def reset(self):self.history=[]
    def predict(self,obs):
        value=encode_observation(obs,include_time=self.include_time,rotation_representation=self.rotation_representation);self.history.append(value);self.history=self.history[-3:]
        sequence=[self.history[0]]*(3-len(self.history))+self.history
        arrays={k:np.stack([v[k] for v in sequence]) for k in value}
        transaction=uuid.uuid4().hex;buffer=io.BytesIO();np.savez(buffer,**arrays)
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout);sock.connect(self.path)
            send_frame(sock,json.dumps(dict(transaction_id=transaction,rotation_representation=self.rotation_representation)).encode())
            send_frame(sock,buffer.getvalue())
            return validate_reply(json.loads(receive_frame(sock)),transaction)
