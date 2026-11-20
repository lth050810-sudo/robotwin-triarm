import importlib
import socket
import threading
import pytest

def mod():
    try:return importlib.import_module('policy.robofactory_dp_panda.transport')
    except ModuleNotFoundError:pytest.fail('Bounded inference transport not implemented')

def test_frame_roundtrip_and_size_limit():
    m=mod();a,b=socket.socketpair()
    try:
        m.send_frame(a,b'abc');assert m.receive_frame(b)==b'abc'
        a.sendall((2**32-1).to_bytes(4,'big'))
        with pytest.raises(ValueError):m.receive_frame(b)
    finally:a.close();b.close()

def test_inference_timeout_is_not_replaced_by_an_action():
    m=mod();a,b=socket.socketpair();a.settimeout(.01)
    try:
        with pytest.raises(TimeoutError):m.receive_frame(a)
    finally:a.close();b.close()

def test_stale_response_cannot_be_used():
    m=mod()
    with pytest.raises(ValueError):m.validate_reply(dict(transaction_id='old',prediction={}), 'new')

def test_disconnected_client_does_not_break_next_reply():
    m=mod();assert hasattr(m,'send_reply'), 'Connection-isolated reply missing'
    a,b=socket.socketpair();b.close()
    try:assert m.send_reply(a,b'first') is False
    finally:a.close()
    a,b=socket.socketpair()
    try:
        assert m.send_reply(a,b'second') is True
        assert m.receive_frame(b)==b'second'
    finally:a.close();b.close()

@pytest.mark.parametrize('count,success,want',[(255,True,'success'),(256,True,'success'),(256,False,'budget')])
def test_last_request_completion_is_counted(count,success,want):
    try:r=importlib.import_module('policy.robofactory_dp_panda.runtime')
    except ModuleNotFoundError:pytest.fail('Runtime boundary helper missing')
    assert r.terminal_status(success,False,count,256)==want
    assert r.terminal_status(True,True,count,256)=='safety'

def test_relative_paths_are_resolved_before_chdir(tmp_path,monkeypatch):
    try:r=importlib.import_module('policy.robofactory_dp_panda.runtime')
    except ModuleNotFoundError:pytest.fail('Runtime path helper missing')
    monkeypatch.chdir(tmp_path)
    result=r.resolve_paths('run','demo','inference.sock')
    assert result==tuple(str(tmp_path/v) for v in ('run','demo','inference.sock'))
