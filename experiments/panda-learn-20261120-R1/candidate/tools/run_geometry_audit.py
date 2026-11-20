"""Passively log actual closure geometry while running the unchanged evaluator."""
import argparse,hashlib,json,runpy,sys
from pathlib import Path
import numpy as np


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else str(value)
    return value


def wrap_geometry(original,rows,context):
    def audited(start,contact_q,limits,*,slow=.010):
        row=dict(context)
        try:
            result=original(start,contact_q,limits,slow=slow)
            row['accepted']=True
            return result
        except Exception as error:
            row.update(accepted=False,error=type(error).__name__+': '+str(error))
            raise
        finally:
            try:
                values=np.asarray(contact_q,dtype=float)
                row.update(start=plain(start),contact_q=plain(contact_q),limits=plain(limits),slow=plain(slow),contact_q_spread_m=plain(float(np.ptp(values))) if values.size else None)
            except Exception as error:row['audit_error']=str(error)
            rows.append(row)
    return audited


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--audit-output',type=Path,required=True)
    args,forward=parser.parse_known_args();source=args.source.resolve();destination=args.audit_output.resolve()
    if destination.exists():raise FileExistsError(destination)
    sys.path[:0]=[str(source),str(source/'tests')]
    from envs.task_support.stack_blocks_triarm import closing_curve,policy_contact
    original_curve=closing_curve.staged_targets;original_screen=policy_contact.PolicyContactController._screen_closure
    rows=[];context={};old_argv=sys.argv
    def screen(controller,entry):
        previous=dict(context);context.update(arm=entry['arm'],arm_index=entry['index'],sim_step=controller.task._sim_step)
        try:return original_screen(controller,entry)
        finally:context.clear();context.update(previous)
    closing_curve.staged_targets=wrap_geometry(original_curve,rows,context)
    policy_contact.PolicyContactController._screen_closure=screen
    try:
        sys.argv=[str(source/'scripts/run_panda_dp.py'),*forward]
        runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        closing_curve.staged_targets=original_curve;policy_contact.PolicyContactController._screen_closure=original_screen;sys.argv=old_argv
        result=dict(scope='passive geometry audit; original function called once with identical arguments; no model-input or execution-rule changes',instrument_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
        with destination.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':main()
