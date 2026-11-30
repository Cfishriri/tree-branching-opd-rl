"""Read only the declared completed run; download compressed artifacts with hashes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.gpu_monitor import Server

FILES = ['labels/status.json', 'labels/manifest.json', 'labels/questions.jsonl', 'labels/nodes.jsonl',
         'scorer_batched/status.json', 'scorer_batched/manifest.json', 'scorer_batched/epochs.jsonl',
         'scorer_batched/initial_validation.json', 'scorer_batched/preflight.json', 'scorer_batched/best/scorer.json',
         'phase2_batch_handoff/status.json']


def fetch(output):
    output.mkdir(parents=True, exist_ok=False)
    config = next(c for c in json.loads(Path('monitor/servers.json').read_text(encoding='utf-8')) if c['port'] == 34591)
    server = Server(config)
    server.connect()
    script = '''import hashlib,io,json,sys,tarfile,socket
from pathlib import Path
assert socket.gethostname() == 'cs-c58a3-afbe0-server'
root=Path('/root/data2/w2s_mvp/runs/teachability_20261125')
assert json.loads((root/'labels/status.json').read_text())['status']=='completed'
assert json.loads((root/'scorer_batched/status.json').read_text())['status']=='completed'
files=FILES
manifest={}
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w:gz') as archive:
    for name in files:
        path=(root/name).resolve()
        assert path.is_relative_to(root)
        data=path.read_bytes()
        manifest[name]=dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        info=tarfile.TarInfo(name);info.size=len(data);archive.addfile(info,io.BytesIO(data))
    data=json.dumps(manifest,indent=2).encode()
    info=tarfile.TarInfo('download_manifest.json');info.size=len(data);archive.addfile(info,io.BytesIO(data))
sys.stdout.buffer.write(buffer.getvalue())
'''.replace('files=FILES', 'files=' + repr(FILES))
    stdin, stdout, stderr = server.client.exec_command('PYTHONDONTWRITEBYTECODE=1 python3 -', timeout=60)
    stdin.write(script)
    stdin.flush()
    stdin.channel.shutdown_write()
    payload, errors = stdout.read(), stderr.read()
    code = stdout.channel.recv_exit_status()
    server.close()
    if code:
        raise RuntimeError(errors.decode('utf-8'))
    (output / 'download.tar.gz').write_bytes(payload)
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
        expected = json.load(archive.extractfile('download_manifest.json'))
        for name, info in expected.items():
            data = archive.extractfile(name).read()
            if hashlib.sha256(data).hexdigest() != info['sha256'] or len(data) != info['bytes']:
                raise ValueError('Downloaded artifact hash mismatch')
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    (output / 'download_manifest.json').write_text(json.dumps(expected, indent=2), encoding='utf-8')
    print(json.dumps(dict(files=len(expected), compressed_bytes=len(payload), output=str(output))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    fetch(parser.parse_args().output)
