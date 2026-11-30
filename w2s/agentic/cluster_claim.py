"""Permanent, authenticated ownership of one complete four-stage experiment."""
import argparse
import datetime as dt
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import socket
import socketserver
import threading
import uuid


LIMIT = 8192


def _signature(body, key):
    raw = json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hmac.new(key, raw, hashlib.sha256).hexdigest()


def _packet(body, key):
    return (json.dumps(dict(body=body, signature=_signature(body, key))) + '\n').encode()


def _decode(raw, key):
    if not raw.endswith(b'\n') or len(raw) > LIMIT:
        raise ValueError('Incomplete or oversized coordinator message')
    packet = json.loads(raw)
    if not isinstance(packet, dict):
        raise ValueError('Expected a coordinator JSON object')
    body, signature = packet.get('body'), packet.get('signature')
    if (not isinstance(body, dict) or not isinstance(signature, str)
            or not hmac.compare_digest(signature, _signature(body, key))):
        raise ValueError('Coordinator message authentication failed')
    return body


class ClaimAuthority:
    def __init__(self, directory, experiment_id):
        self.directory, self.experiment_id = Path(directory), experiment_id
        missing, cursor = [], self.directory
        while not cursor.exists():
            missing.append(cursor)
            cursor = cursor.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        if os.name == 'posix':
            # Persist every newly provisioned directory entry, including its parent.
            for path in dict.fromkeys([self.directory] + [p.parent for p in missing]):
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        self.path = self.directory / 'claim.json'
        self.lock = threading.Lock()

    def status(self):
        if not self.path.exists():
            return dict(experiment_id=self.experiment_id, owner=None)
        record = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(record, dict):
            raise ValueError('Invalid persistent experiment claim')
        owner = record.get('owner')
        if (record.get('experiment_id') != self.experiment_id or not isinstance(owner, dict)
                or not all(isinstance(owner.get(k), str) and owner[k] for k in ('node_id', 'attempt_id'))):
            raise ValueError('Invalid persistent experiment claim; manual inspection required')
        return record

    def claim(self, owner):
        if (not isinstance(owner, dict)
                or not all(isinstance(owner.get(k), str) and owner[k] for k in ('node_id', 'attempt_id'))):
            raise ValueError('Invalid experiment owner')
        with self.lock:
            record = self.status()
            if record['owner'] is None:
                record = dict(experiment_id=self.experiment_id, owner=owner,
                              claimed_at=dt.datetime.now(dt.timezone.utc).isoformat())
                # No expiry or deletion: a partial write also blocks all subsequent claims.
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                    json.dump(record, stream, sort_keys=True)
                    stream.flush()
                    os.fsync(stream.fileno())
                if os.name == 'posix':
                    directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            return dict(record, acquired=record['owner'] == owner)


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        request_id = None
        try:
            body = _decode(self.rfile.readline(LIMIT + 1), self.server.key)
            request_id = body.get('request_id')
            if body.get('experiment_id') != self.server.authority.experiment_id:
                raise ValueError('Experiment identity mismatch')
            if not isinstance(request_id, str) or not re.fullmatch(r'[0-9a-f]{32}', request_id):
                raise ValueError('Invalid coordinator request ID')
            if body.get('action') == 'claim':
                record = self.server.authority.claim(body.get('owner'))
            elif body.get('action') == 'status':
                with self.server.authority.lock:
                    record = self.server.authority.status()
            else:
                raise ValueError('Invalid coordinator action')
            reply = dict(record, ok=True, request_id=request_id)
        except (ValueError, TypeError, OSError, KeyError) as error:
            reply = dict(ok=False, request_id=request_id, error=type(error).__name__)
        self.wfile.write(_packet(reply, self.server.key))


class ClaimServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, authority, key):
        self.authority, self.key = authority, key
        super().__init__(address, _Handler)


def request(config, action, owner=None):
    key = Path(config['token_file']).read_bytes().strip()
    if not re.fullmatch(rb'[0-9a-f]{64}', key):
        raise ValueError('Invalid coordinator key file')
    body = dict(action=action, experiment_id=config['experiment_id'], request_id=uuid.uuid4().hex)
    if owner is not None:
        body['owner'] = owner
    with socket.create_connection((config['host'], config['port']), timeout=5) as connection:
        connection.sendall(_packet(body, key))
        with connection.makefile('rb') as stream:
            reply = _decode(stream.readline(LIMIT + 1), key)
    if (reply.get('ok') is not True or reply.get('request_id') != body['request_id']
            or reply.get('experiment_id') != body['experiment_id']):
        raise ValueError('Coordinator refused or mismatched experiment request')
    if action == 'claim' and (type(reply.get('acquired')) is not bool
            or not isinstance(reply.get('owner'), dict)
            or reply['acquired'] and reply['owner'] != owner):
        raise ValueError('Invalid experiment ownership grant')
    return reply


def claim_run(config, attempt_id, run_dir):
    owner = dict(node_id=config['node_id'], attempt_id=attempt_id, run_dir=str(run_dir),
                 hostname=socket.gethostname(), pid=os.getpid())
    return request(config, 'claim', owner)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--experiment-id', required=True)
    parser.add_argument('--token-file', type=Path, required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    root = Path('/root/data2/w2s_mvp')
    if (socket.gethostname() != 'cs-c58a3-afbe0-server' or root.resolve() != root
            or root not in args.directory.resolve().parents or root not in args.token_file.resolve().parents):
        raise ValueError('Coordinator identity or project path mismatch')
    key = args.token_file.read_bytes().strip()
    if not re.fullmatch(rb'[0-9a-f]{64}', key):
        raise ValueError('Invalid coordinator key file')
    authority = ClaimAuthority(args.directory, args.experiment_id)
    authority.status()  # Refuse damaged state before accepting any network request.
    import fcntl
    with (args.directory / 'authority.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ClaimServer((args.host, args.port), authority, key) as server:
            print(json.dumps(dict(status='listening', pid=os.getpid(), experiment_id=args.experiment_id,
                                  host=args.host, port=args.port)), flush=True)
            server.serve_forever()


if __name__ == '__main__':
    main()
