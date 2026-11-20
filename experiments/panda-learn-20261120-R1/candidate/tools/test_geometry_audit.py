import importlib,importlib.util
from pathlib import Path
import numpy as np
import pytest


def curve_module():
    path=Path(__file__).resolve().parents[1]/'src/envs/task_support/stack_blocks_triarm/closing_curve.py'
    spec=importlib.util.spec_from_file_location('audit_test_curve',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_geometry_audit_preserves_actual_curve_and_records_context():
    wrapper=importlib.import_module('run_geometry_audit').wrap_geometry
    curve=curve_module().staged_targets;rows=[];context=dict(arm='left',sim_step=5055)
    audited=wrapper(curve,rows,context)
    kwargs=dict(start=.04,contact_q=[.020,.0204],limits=[0.,.04],slow=.015)
    np.testing.assert_array_equal(audited(**kwargs),curve(**kwargs))
    assert rows[0]['arm']=='left' and rows[0]['sim_step']==5055 and rows[0]['accepted']
    assert rows[0]['contact_q']==kwargs['contact_q']
    assert kwargs['contact_q']==[.020,.0204]


def test_geometry_audit_preserves_actual_rejection():
    wrapper=importlib.import_module('run_geometry_audit').wrap_geometry
    curve=curve_module().staged_targets;rows=[]
    with pytest.raises(ValueError,match='Invalid or uncentered cube closing geometry'):
        wrapper(curve,rows,{})(.04,[.020,.023],[0.,.04],slow=.015)
    assert rows[0]['accepted'] is False
    assert abs(rows[0]['contact_q_spread_m']-.003)<1e-12
