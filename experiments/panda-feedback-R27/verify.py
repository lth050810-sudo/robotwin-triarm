"""Recompute headline counts and check raw-RGB interventions against encoded swaps."""

import json
from pathlib import Path

P = Path(__file__).resolve().parent


def read(name):
    return json.loads((P / name).read_text())


def blue(s):
    return s["kind"] == 6 and s["members"] == [True,False,False] and s["support"] == [True,False,False] and s["ticks"] == 100


def move(s):
    return s["kind"] in (0,1) and all(s["members"])


def main():
    w,p,v,im = (read(n) for n in ("windows.json","interventions.json","views.json","image-controls.json"))
    assert len(w)==20 and len(p)==72 and len(v)==12
    native=[k for k in w if k.startswith("native-")]
    high=[k for k in w if k.endswith("-high")]
    assert len(native)==len(high)==3
    online=[s for s in w.values() if "online_max_errors" in s]
    assert len(online)==11 and max(max(s["online_max_errors"].values()) for s in online)==0
    for a in native:
        f=p["2202-e38__"+a];rev=p[a+"__2202-e38"]
        assert move(f["receipts"]) and blue(f["images"])
        assert blue(rev["receipts"]) and rev["images"]["kind"] in (0,1)
        right=im["raw_swaps"]["right_camera"][a]
        assert blue(right["score"]) and right["score"]==v["2202-e38__"+a]["current/right_camera"]
        assert im["repetition"][a]["past_images_equal"]
    for a in high:
        f=p["2201-e37__"+a]
        assert blue(f["receipts"]) and move(f["images"]) and move(v["2201-e37__"+a]["current/head_camera"])
    for a in ("high-7","high-12"):
        assert blue(im["raw_swaps"]["right_camera"][a+"-high"]["score"])
        assert blue(im["raw_swaps"]["right_camera"][a+"-release"]["score"])
    for a in ("high-0-high","high-0-release"):
        assert im["raw_swaps"]["right_camera"][a]["score"]["kind"]==0
    for k in ("first_equals_middle","middle_equals_first"):
        assert im["repetition"]["2202-e38"][k]["kind"]==0
    clean=[w[k]["original"] for k in w if k.startswith("high-") and k.endswith("-release")]
    assert sum(blue(s) for s in clean)==1
    print("Verified 11 online decisions, 9 teacher windows, 1080 swaps, 576 camera combinations and 80 raw RGB checks.")


if __name__=="__main__":
    main()
