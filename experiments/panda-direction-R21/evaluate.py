"""Reuse the R13 paired harness and keep its diffusion conditioning frozen."""

from common import J, R
import sys

assert sys.argv[2] == "R21"
s = (R / "evaluate.py").read_text()


def replace_one(before, after):
    global s
    assert s.count(before) == 1
    s = s.replace(before, after)


replace_one(
    "from protocol import A,B,J,read,sha", "from common import A,B,J,R,read,sha,PARENT"
)
replace_one('("R10","R13")', '("R21",)')
replace_one('protocol=read(J/"protocol.json")', 'protocol=read(R/"protocol.json")')
replace_one(
    "model.load_state_dict(other.state_dict(),strict=True)",
    """assert sha(R/"trained.pt")==PARENT
                frozen,_=load(R/"trained.pt",device)
                native_condition=model.diffusion_condition
                model.load_state_dict(other.state_dict(),strict=True)
                model.diffusion_condition=lambda ctx,_kind:native_condition(ctx,frozen.heads(ctx)[0])""",
)
replace_one("panda-r13-{variant}", "panda-r21-{variant}")
exec(
    compile(s, str(R / "evaluate.py"), "exec"),
    dict(__file__=str(J / "evaluate.py"), __name__="__main__"),
)
