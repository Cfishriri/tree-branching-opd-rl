"""One synchronous connection per request, served in Unix listen-queue order."""
import array
import ctypes
from itertools import count
import json
import mmap
import os
import socket
import struct
import time

VERSION, VOCAB, ROWS, CONTEXT = 1, 151_936, 8, 6_144
BENCHMARKS = ('alfworld', 'scienceworld', 'musique')
SUPERVISOR = 'supervisor'
SEED_CLIENTS = ('alfworld_s0', 'alfworld_s1')
EAF_CLIENTS = ('A_s0', 'F_s0', 'A_s1', 'F_s1')
FORK_GRPO_CLIENT = 'D_s0'
NOPRIV_CLIENT = 'N_s0'
P1F_HARD_GATE_CLIENT = 'P1F_s0'
REQUESTS = count(1)
MAX_FRAME = 256 * 1024


def memfd():
    if hasattr(os, 'memfd_create'):
        return os.memfd_create('adopd-log-q', os.MFD_CLOEXEC)
    create = ctypes.CDLL(None, use_errno=True).memfd_create
    create.argtypes, create.restype = (ctypes.c_char_p, ctypes.c_uint), ctypes.c_int
    fd = create(b'adopd-log-q', 1)  # Linux MFD_CLOEXEC
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


def read_exact(conn, size):
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError('IPC peer disconnected')
        data.extend(chunk)
    return data


def send(conn, payload, fd=None):
    body = json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()
    if len(body) > MAX_FRAME:
        raise ValueError('IPC frame too large')
    frame = struct.pack('!I', len(body)) + body
    if fd is not None:
        rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array('i', [fd]))]
        frame = frame[conn.sendmsg([frame], rights):]
    conn.sendall(frame)


def receive(conn, *, expect_fd=False):
    fds = []
    try:
        if expect_fd:
            width = array.array('i').itemsize
            header, ancillary, flags, _ = conn.recvmsg(4, socket.CMSG_SPACE(width), socket.MSG_CMSG_CLOEXEC)
            for level, kind, content in ancillary:
                if (level, kind) == (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                    values = array.array('i')
                    values.frombytes(content[:len(content) // width * width])
                    fds.extend(values)
            if flags & socket.MSG_CTRUNC or len(fds) > 1:
                raise ValueError('Invalid ancillary descriptors')
            header += read_exact(conn, 4 - len(header))
        else:
            header = read_exact(conn, 4)
        size, = struct.unpack('!I', header)
        if not 0 < size <= MAX_FRAME:
            raise ValueError('Invalid frame size')
        data = json.loads(read_exact(conn, size))
        if not isinstance(data, dict):
            raise ValueError('IPC header must be an object')
        return data, fds.pop() if fds else None
    finally:
        for fd in fds:
            os.close(fd)


def metadata(request):
    return {key: request[key] for key in ('version', 'run_id', 'benchmark', 'forest', 'turn',
                                           'request_id', 'tokenizer_sha', 'model_sha')}


class Client:
    def __init__(self, path, contract, benchmark, vocab=VOCAB):
        self.path, self.contract, self.benchmark, self.vocab = path, contract, benchmark, vocab

    def header(self, forest, turn):
        return dict(version=VERSION, benchmark=self.benchmark, forest=forest, turn=turn,
                    request_id=f'{self.benchmark}:{os.getpid()}:{next(REQUESTS)}', **self.contract)

    def request(self, op, forest=-1, turn=-1, **body):
        header = self.header(forest, turn)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(300)
            conn.connect(str(self.path))
            sent = time.monotonic()
            send(conn, dict(header, op=op, **body))
            if op == 'done':
                reply, _ = receive(conn)
                if reply != dict(header, op='done'):
                    raise ValueError('DONE acknowledged for different request')
                return
            import numpy as np

            for offset in range(0, len(body['rows']), ROWS):
                rows = body['rows'][offset:offset + ROWS]
                shape = (len(rows), self.vocab)
                nbytes = len(rows) * self.vocab * 4
                reply, fd = receive(conn, expect_fd=True)
                try:
                    if fd is None or any(reply.get(k) != v for k, v in header.items()):
                        raise ValueError(f'Invalid teacher response: {reply.get("op")}')
                    if (reply.get('op'), reply.get('rows'), reply.get('shape'), reply.get('nbytes'),
                            reply.get('dtype'), os.fstat(fd).st_size) != ('rows', rows, list(shape), nbytes, '<f4', nbytes):
                        raise ValueError('Invalid teacher block metadata')
                    received = time.monotonic()
                    with mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ) as buffer:
                        values = np.frombuffer(buffer, dtype='<f4').reshape(shape).copy()
                finally:
                    if fd is not None:
                        os.close(fd)
                send(conn, dict(header, op='ack', rows=rows))
                yield rows, values, dict(queue_and_service_s=received - sent,
                                         mmap_ack_s=time.monotonic() - received, nbytes=nbytes)
                sent = time.monotonic()

    def done(self):
        list(self.request('done'))

    def propose_action(self, forest, turn, *, prompt, thought_prefix, legal_commands, excluded_command):
        header = self.header(forest, turn)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(300)
            conn.connect(str(self.path))
            send(conn, dict(header, op='propose_action', prompt=prompt, thought_prefix=thought_prefix,
                            legal_commands=legal_commands, excluded_command=excluded_command))
            reply, fd = receive(conn)
        if fd is not None or any(reply.get(key) != value for key, value in header.items()):
            raise ValueError('Invalid constrained-action response')
        if reply.get('op') != 'propose_action_result':
            raise ValueError('Teacher did not return a constrained action')
        return reply


def validate(request, contract, vocab):
    info = metadata(request)
    if info['version'] != VERSION or any(info.get(key) != value for key, value in contract.items()):
        raise ValueError('Teacher protocol or fingerprint mismatch')
    if (info['benchmark'] not in (*BENCHMARKS, *SEED_CLIENTS, *EAF_CLIENTS, FORK_GRPO_CLIENT, NOPRIV_CLIENT,
                                 P1F_HARD_GATE_CLIENT, 'health', SUPERVISOR) or type(info['forest']) is not int
            or type(info['turn']) is not int or not isinstance(info['request_id'], str)):
        raise ValueError('Invalid teacher request identity')
    if request.get('op') == 'done' and info['benchmark'] in (*BENCHMARKS, SUPERVISOR):
        return info
    if request.get('op') == 'propose_action' and info['benchmark'] in (SUPERVISOR, 'F_s0', 'F_s1', P1F_HARD_GATE_CLIENT):
        prompt, thought = request.get('prompt'), request.get('thought_prefix')
        commands, excluded = request.get('legal_commands'), request.get('excluded_command')
        if (not isinstance(prompt, list) or not prompt or not isinstance(thought, list)
                or not isinstance(commands, list) or not commands or not all(isinstance(c, str) for c in commands)
                or not isinstance(excluded, str) or len(prompt) + len(thought) > CONTEXT
                or any(type(v) is not int or not 0 <= v < vocab for v in prompt + thought)):
            raise ValueError('Invalid constrained-action request')
        return info
    if request.get('op') != 'forward' or info['benchmark'] == SUPERVISOR:
        raise ValueError('Unknown teacher request operation')
    if info['benchmark'] == FORK_GRPO_CLIENT and (not 0 <= info['turn'] < 8 or request['temperature'] != .8):
        raise ValueError('Arm D only scores the first eight trunk turns at T=0.8')
    prompt, raw, rows = (request[key] for key in ('prompt', 'raw', 'rows'))
    if (not all(isinstance(x, list) for x in (prompt, raw, rows)) or not all((prompt, raw, rows))
            or len(prompt) + len(raw) > CONTEXT or request['temperature'] not in (0.8, 1.0)
            or any(type(v) is not int or not 0 <= v < vocab for v in prompt + raw)
            or any(type(v) is not int or not 0 <= v < len(raw) for v in rows) or rows != sorted(set(rows))):
        raise ValueError('Invalid teacher context or response rows')
    return info


def serve(path, contract, forward, *, propose_action=None, vocab=VOCAB, ready=lambda: None,
          record=lambda row: None, expected_clients=BENCHMARKS, forward_clients=BENCHMARKS, stopped=None):
    expected = set(expected_clients)
    supervisor_owned = expected == {SUPERVISOR}
    forward_clients = set(forward_clients)
    if not supervisor_owned and (not expected or not expected <= set(BENCHMARKS)):
        raise ValueError('Invalid teacher client set')
    done = set()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        try:
            os.chmod(path, 0o600)
            listener.listen(8)
            if stopped is not None:
                listener.settimeout(.25)
            ready()
            while done != expected and not (stopped and stopped()):
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                accepted = time.monotonic()
                with conn:
                    if struct.unpack('3i', conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1] != os.getuid():
                        continue
                    conn.settimeout(300)
                    try:
                        req, _ = receive(conn)
                        info = validate(req, contract, vocab)
                        bench = info['benchmark']
                        if bench != 'health' and bench not in expected and not (supervisor_owned and bench in forward_clients):
                            raise ValueError('Unexpected teacher client')
                        if req['op'] == 'done':
                            if bench not in expected:
                                raise ValueError('DONE from a non-owner')
                            done.add(bench)
                            send(conn, dict(info, op='done'))
                            continue
                        if req['op'] == 'propose_action':
                            if not supervisor_owned or propose_action is None:
                                raise ValueError('Constrained action is unavailable to this client')
                            result = propose_action(req)
                            send(conn, dict(info, op='propose_action_result', **result))
                            record(dict(info, event='propose_action', teacher_gen_tokens=len(result['raw_ids']),
                                        no_deviation=result.get('no_deviation', False)))
                            continue
                        if bench in done:
                            raise ValueError('Request after DONE')
                        for rows, values in forward(req):
                            block = values.astype('<f4', copy=False).tobytes(order='C')
                            nbytes = len(rows) * vocab * 4
                            if len(block) != nbytes:
                                raise ValueError('Teacher produced unexpected block size')
                            fd = memfd()
                            try:
                                with os.fdopen(os.dup(fd), 'wb') as output:
                                    output.write(block)
                                sent = time.monotonic()
                                send(conn, dict(info, op='rows', rows=rows, dtype='<f4',
                                                shape=[len(rows), vocab], nbytes=nbytes), fd)
                                ack, _ = receive(conn)
                                if ack != dict(info, op='ack', rows=rows):
                                    raise ValueError('Invalid memfd acknowledgement')
                                record(dict(info, event='reply', nbytes=nbytes, ack_s=time.monotonic() - sent))
                            finally:
                                os.close(fd)
                        record(dict(info, event='served', duration_s=time.monotonic() - accepted,
                                    prompt_tokens=len(req['prompt']), rows=len(req['rows'])))
                    except (EOFError, OSError, ValueError, KeyError, TypeError) as exc:
                        record(dict(event='connection_error', error=type(exc).__name__))
                        try:
                            send(conn, dict(op='error'))
                        except OSError:
                            pass
        finally:
            path.unlink(missing_ok=True)
