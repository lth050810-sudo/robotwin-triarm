"""Local-only bounded framing. No task logic or fallback actions."""
import io,json,socket,uuid
import numpy as np
from .opening import view_descriptor
from .observation import encode_observation
from .lag_feedback import feedback_vector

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
    def __init__(self,path,timeout=120,include_time=False,rotation_representation='quaternion',copy_lag_feedback=False,opening_targets=False,foundation_settle=None):
        self.path=path;self.timeout=timeout;self.history=[];self.include_time=include_time;self.rotation_representation=rotation_representation
        from .hold_cycle import HoldCycle
        from .red_transport import TriarmPlacement
        self.hold_cycle = HoldCycle() if isinstance(foundation_settle, TriarmPlacement) else None
        self.foundation_settle = foundation_settle
        self.opening_targets = opening_targets
        self.first_view = None
        self.before_contact = True
        self.copy_lag_feedback = copy_lag_feedback
        self.feedback_history = []
    def reset(self):
        if self.hold_cycle is not None:
            self.hold_cycle.reset()
        if self.foundation_settle is not None:
            self.foundation_settle.reset()
        self.first_view = None
        self.before_contact = True
        self.history = []
        self.feedback_history = []
    def predict(self,obs):
        value=encode_observation(obs,include_time=self.include_time,rotation_representation=self.rotation_representation);self.history.append(value);self.history=self.history[-3:]
        sequence=[self.history[0]]*(3-len(self.history))+self.history
        arrays={k:np.stack([v[k] for v in sequence]) for k in value}
        if self.copy_lag_feedback:
            self.feedback_history.append(feedback_vector(obs))
            self.feedback_history = self.feedback_history[-4:]
            arrays['copy_lag_feedback'] = self.feedback_history[0]
        if self.opening_targets:
            if self.first_view is None:
                self.first_view = view_descriptor(obs['images']['head_camera'])
            cap = obs['contact']
            self.before_contact &= cap.get('pending') is None and all(v=='FREE' for v in cap['states'].values())
            arrays['opening_view'] = np.append(self.first_view,np.float32(self.before_contact))
        contact = {key: obs['contact'].get(key) for key in ('states', 'pending')}
        if self.hold_cycle is not None:
            contact['hold_cycle'] = self.hold_cycle.observe(obs)
        transaction=uuid.uuid4().hex;buffer=io.BytesIO();np.savez(buffer,**arrays)
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout);sock.connect(self.path)
            send_frame(sock,json.dumps(dict(transaction_id=transaction,rotation_representation=self.rotation_representation,release_contact=contact)).encode())
            send_frame(sock,buffer.getvalue())
            prediction = validate_reply(json.loads(receive_frame(sock)),transaction)
        if self.foundation_settle is not None:
            prediction = self.foundation_settle.apply(obs,prediction)
        if self.hold_cycle is not None:
            self.hold_cycle.record(prediction)
        return prediction
