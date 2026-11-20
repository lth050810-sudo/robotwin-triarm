from pathlib import Path
import json
J=Path(__file__).resolve().parent
D=J.parent.parent/'panda-dp-20261116-SayUOp'
def read(p):return json.loads(p.read_text())
