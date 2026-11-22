"""Verify which tensors changed in the trained checkpoint."""
import json
import torch
from protocol import B,J,read,sha

original=B/"panda-blue-correction-R10/trained.pt"
new=J/"trained.pt"
training=read(J/"training.json")
assert sha(original)==training["parent_sha256"] and sha(new)==training["weights"]
def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)
a,b=load(original),load(new)
assert a["config"]==b["config"] and a["state"].keys()==b["state"].keys()
changed=[]
for k,x in a["state"].items():
    y=b["state"][k]
    assert x.dtype==y.dtype and x.shape==y.shape
    if torch.equal(x,y):continue
    assert torch.isfinite(y).all() and (k.startswith("unet.") or k in ("discrete.weight","discrete.bias")),k
    if k.startswith("discrete."):
        delta=(x!=y).reshape(8,-1,*x.shape[1:])
        delta[2,:19]=False
        assert not delta.any(),k
    changed.append(k)
assert any(k.startswith("unet.") for k in changed) and "discrete.weight" in changed
(J/"weights-check.json").write_text(json.dumps(dict(parent_sha256=sha(original),new_sha256=sha(new),
    unet_tensors_changed=sum(k.startswith("unet.") for k in changed),discrete=[k for k in changed if k.startswith("discrete.")],
    total_tensors=len(a["state"]),changed_tensors=len(changed),config_equal=True),indent=2))
