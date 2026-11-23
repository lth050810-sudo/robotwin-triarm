"""Example intervention on true camera pixels, annotated with the actual three-frame scores."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
read=lambda n:json.loads((HERE/n).read_text())
windows=read("windows.json")
scores=read("right-view.json")
teacher="horizontal-1-a"
sheet=Image.new("RGB",(4*320,2*298),"white")
pen=ImageDraw.Draw(sheet)
def image(key):
    with np.load(BASE/windows[key]["frames"][3]["observation"]) as z:
        return z["right_camera"].copy()
def mask(img):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    return (r>90)&(r-g>45)&(r-b>45)
def legend(s):
    arms="".join("1" if b else "0" for b in s["members"])
    return f"{s['kind']}   arms {arms}"
for row,case in enumerate(["2201-R21","2202-R21"]):
    a,b=image(case),image(teacher)
    red=mask(a)|mask(b)
    union=np.where(red[:,:,None],b,a)
    bg=np.where(red[:,:,None],a,b)
    p=scores[case+"__"+teacher]["masks"]
    for col,(label,img,line) in enumerate([
        (case+(" recovered view" if row==0 else " archived view"),a,legend(p["none"])),
        (teacher+" teacher view",b,"first release: arm_0"),
        ("replace red region",union,legend(p["red_union"])),
        ("replace outside red region",bg,legend(p["outside_red"]))]):
        x,y=col*320,row*298
        sheet.paste(Image.fromarray(img),(x,y+22))
        pen.text((x+5,y+3),label,fill="black")
        pen.text((x+5,y+267),line,fill="black")
sheet.save(HERE/"right-view-example.png")

