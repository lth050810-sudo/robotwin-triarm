"""Frozen D2 support-head sensitivity to the actual C versus D2 member prediction."""
import torch
from d2 import J,R,categories,support_condition,load_model
from inventory import read,save
@torch.inference_mode()
def main():
    new=read(J/"heldout-D2.json")
    old=read(R/"heldout.json")
    results={}
    for name,event in (("blue-10",46),("full-2026111714",81)):
        def get(rows):
            return next(r for r in rows if (r["source"],r["event"])==(name,event))
        r=get(new)
        _,_,_,head=load_model(J/"folds"/f"{r['seed']}.pt")
        k,f=categories(torch.tensor([r["action"]]),torch.tensor([r["pending"]]))
        geo=torch.zeros(1,15,16,16)
        cases={}
        for source,mask in (("actual_D2",r["pred"][1]),("frozen_C",get(old["C"])["pred"][1])):
            cases[source]=dict(mask=mask,scores=head(geo,support_condition(f,torch.tensor([mask])))[0].tolist())
        torch.testing.assert_close(torch.tensor(cases["actual_D2"]["scores"]),torch.tensor(r["support_scores"]))
        results[name]=cases
    errors={}
    for g,rs in {**old,"D2":new}.items():
        errors[g]={phase:sum(r["phase"]==phase and r["pred"][2]!=r["support"] for r in rs)
                   for phase in ("move","cleared","begin","p100","p200")}
    save(J/"case-check.json",dict(cases=results,support_mismatches=errors))
if __name__=="__main__":main()
