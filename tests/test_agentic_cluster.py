"""Real socket/race checks for permanent cross-server experiment ownership."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socketserver
import subprocess
import sys
import threading

import pytest

from w2s.agentic import cluster_claim as cluster


@pytest.fixture
def authority(tmp_path):
    token = tmp_path / 'token'
    token.write_text('a' * 64, encoding='ascii')
    state = tmp_path / 'authority'
    authority = cluster.ClaimAuthority(state, 'test-experiment')
    with cluster.ClaimServer(('127.0.0.1', 0), authority, token.read_bytes().strip()) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        config = dict(host='127.0.0.1', port=server.server_address[1],
                      token_file=str(token), experiment_id='test-experiment', node_id='old')
        yield authority, config
        server.shutdown()
        thread.join(timeout=3)


def test_real_concurrent_claims_grant_one_owner_and_survive_restart(authority):
    store, config = authority
    def claim(index):
        return cluster.claim_run(dict(config, node_id='node-' + str(index)),
                                 'attempt-' + str(index), '/project/runs/test')
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(claim, range(2)))
    assert sum(r['acquired'] for r in replies) == 1
    assert replies[0]['owner'] == replies[1]['owner']
    restarted = cluster.ClaimAuthority(store.directory, 'test-experiment')
    assert restarted.status()['owner'] == replies[0]['owner']
    assert restarted.claim(dict(node_id='replacement', attempt_id='new'))['acquired'] is False


def test_same_attempt_is_idempotent_but_a_new_attempt_cannot_replace_it(authority):
    _, config = authority
    first = cluster.claim_run(config, 'original', '/project/runs/test')
    assert first['acquired']
    assert cluster.claim_run(config, 'original', '/project/runs/test')['acquired']
    assert not cluster.claim_run(config, 'retry', '/project/runs/test')['acquired']
    assert cluster.request(config, 'status')['owner'] == first['owner']


def test_corrupt_claim_and_experiment_mismatch_fail_closed(tmp_path):
    directory = tmp_path / 'authority'
    directory.mkdir()
    (directory / 'claim.json').write_text('{', encoding='utf-8')
    with pytest.raises(ValueError):
        cluster.ClaimAuthority(directory, 'experiment').claim(dict(node_id='old', attempt_id='one'))
    (directory / 'claim.json').write_text(json.dumps(dict(experiment_id='other', owner={})), encoding='utf-8')
    with pytest.raises(ValueError):
        cluster.ClaimAuthority(directory, 'experiment').status()


def test_wrong_token_cannot_create_claim(authority, tmp_path):
    store, config = authority
    bad_token = tmp_path / 'bad-token'
    bad_token.write_text('b' * 64, encoding='ascii')
    with pytest.raises((OSError, ValueError)):
        cluster.claim_run(dict(config, token_file=str(bad_token)), 'one', '/project/runs/test')
    assert store.status()['owner'] is None


def test_experiment_mismatch_cannot_create_claim(authority):
    store, config = authority
    with pytest.raises(ValueError):
        cluster.claim_run(dict(config, experiment_id='different'), 'one', '/project/runs/test')
    assert store.status()['owner'] is None


def test_tampered_response_is_rejected(authority):
    _, config = authority
    class Tamper(socketserver.StreamRequestHandler):
        def handle(self):
            self.rfile.readline(8193)
            self.wfile.write(b'{"body":{"acquired":true},"signature":"invalid"}\n')
    with socketserver.TCPServer(('127.0.0.1', 0), Tamper) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(ValueError, match='authentication'):
                cluster.claim_run(dict(config, port=server.server_address[1]), 'one', '/project/runs/test')
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_lost_grant_reply_keeps_claim_and_blocks_replacement(authority):
    store, config = authority
    class LoseReply(socketserver.StreamRequestHandler):
        def handle(self):
            body = cluster._decode(self.rfile.readline(8193), b'a' * 64)
            store.claim(body['owner'])
    with socketserver.TCPServer(('127.0.0.1', 0), LoseReply) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(ValueError, match='Incomplete'):
                cluster.claim_run(dict(config, port=server.server_address[1]), 'lost', '/project/run')
            assert store.status()['owner']['attempt_id'] == 'lost'
            assert not cluster.claim_run(config, 'replacement', '/project/run')['acquired']
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_file_fsync_failure_never_returns_grant_and_record_blocks_others(tmp_path, monkeypatch):
    store = cluster.ClaimAuthority(tmp_path / 'authority', 'experiment')
    with monkeypatch.context() as patch:
        def fail(fd):
            raise OSError('simulated disk flush failure')
        patch.setattr(cluster.os, 'fsync', fail)
        with pytest.raises(OSError, match='disk flush'):
            store.claim(dict(node_id='one', attempt_id='original'))
    assert store.path.exists()
    assert not store.claim(dict(node_id='two', attempt_id='replacement'))['acquired']


def test_authority_real_process_restart_retains_permanent_owner(tmp_path):
    program = '''
import pathlib,sys,threading
from w2s.agentic.cluster_claim import ClaimAuthority,ClaimServer
directory=pathlib.Path(sys.argv[1])
authority=ClaimAuthority(directory,'restart-test')
if sys.platform != 'win32':
    import fcntl
    lock=(directory/'authority.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
with ClaimServer(('127.0.0.1',0),authority,b'a'*64) as server:
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    print(server.server_address[1],flush=True)
    sys.stdin.readline()
    server.shutdown()
    thread.join()
'''
    token = tmp_path / 'token'
    token.write_text('a' * 64, encoding='ascii')
    args = [sys.executable, '-c', program, str(tmp_path / 'state')]
    for attempt in range(2):
        child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
        try:
            line = child.stdout.readline()
            assert line, child.stderr.read()
            config = dict(host='127.0.0.1', port=int(line), token_file=str(token),
                          experiment_id='restart-test', node_id='node')
            if attempt == 0:
                assert cluster.claim_run(config, 'original', '/project/run')['acquired']
                if os.name == 'posix':
                    duplicate = subprocess.run(args, input='\n', capture_output=True, text=True, timeout=10)
                    assert duplicate.returncode != 0 and 'BlockingIOError' in duplicate.stderr
            else:
                assert cluster.request(config, 'status')['owner']['attempt_id'] == 'original'
                assert not cluster.claim_run(config, 'replacement', '/project/run')['acquired']
            _, errors = child.communicate('\n', timeout=10)
            assert child.returncode == 0, errors
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=10)
