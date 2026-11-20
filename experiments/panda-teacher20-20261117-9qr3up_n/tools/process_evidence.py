"""Bound only experiment wall time; never change physics/query budgets."""
from pathlib import Path
import json,os,signal,subprocess,time,traceback

def run_recorded(command,log_path,exit_path,*,cwd,env,timeout_s=3600):
    evidence=dict(command=command,started_at=time.time(),timeout_s=timeout_s,pid=None,returncode=None,timed_out=False,error=None)
    proc=None
    # Reserve terminal evidence before starting; never overwrite a previous run.
    with Path(exit_path).open('x') as terminal:
        try:
            with Path(log_path).open('x') as log:
                proc=subprocess.Popen(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                evidence['pid']=proc.pid
                try:evidence['returncode']=proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:evidence['timed_out']=True
        except BaseException:evidence['error']=traceback.format_exc()
        finally:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            if proc is not None:evidence['returncode']=proc.returncode
            evidence['finished_at']=time.time();json.dump(evidence,terminal,indent=2);terminal.flush();os.fsync(terminal.fileno())
    if evidence['timed_out']:return 124
    if evidence['error']:return 127
    return evidence['returncode'] if evidence['returncode'] is not None else 127
