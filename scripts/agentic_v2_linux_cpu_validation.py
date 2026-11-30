"""Release acceptance only: smoke tasks, no models, no sealed game content."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from w2s.agentic.data_manifest import digest
from w2s.agentic.env_adapter import AlfworldAdapter, SealedEvaluator
from w2s.agentic.v2_runner import verify_frozen_success_probe

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe',type=Path,required=True)
    parser.add_argument('--source-manifest',type=Path,required=True)
    args=parser.parse_args(argv)
    assert os.name=='posix' and os.environ['CUDA_VISIBLE_DEVICES']==''
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',cuda_visible_devices='',partition_accessed=['train_smoke'],
        native_samples=[],attempts=1,started_at=time.time())
    receipt=args.output/'linux_cpu_validation.json'
    def save():receipt.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    save()
    try:
        result['runtime_source_sha_verified']=verify_frozen_success_probe(args.probe)
        tests=sorted(str(p) for p in Path('tests').glob('test_agentic*.py'))
        tests+=['tests/test_gpu_queue.py','tests/test_gate_queue.py','tests/test_gpu_admission.py']
        command=[sys.executable,'-m','pytest',*tests,'-q','-p','no:cacheprovider',
            '--basetemp',str(args.output/'pytest_tmp'),'--junitxml='+str(args.output/'pytest.xml')]
        with (args.output/'pytest.log').open('x',encoding='utf-8') as stream:
            code=subprocess.call(command,stdout=stream,stderr=subprocess.STDOUT)
        suites=ET.parse(args.output/'pytest.xml').getroot().findall('testsuite')
        result['pytest']=dict(exit_code=code,tests=sum(int(s.attrib['tests']) for s in suites),
            failures=sum(int(s.attrib['failures']) for s in suites),errors=sum(int(s.attrib['errors']) for s in suites),
            skipped=sum(int(s.attrib['skipped']) for s in suites),command=command)
        save();assert code==0 and result['pytest']['skipped']==0,result['pytest']
        print('LINUX_PYTEST_PASSED '+json.dumps(result['pytest']),flush=True)
        manifest=json.loads(args.source_manifest.read_text())
        entry=manifest['partitions']['train_smoke'];path=args.source_manifest.parent/entry['file']
        assert digest(path)==entry['sha256']
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows=[next(row for row in rows if row['task_type']==kind) for kind in sorted({r['task_type'] for r in rows})]
        assert len(rows)==6
        vault=SealedEvaluator();branches=[];handles=[];metrics=[]
        @dataclass
        class Branch:
            branch_id:str
            actions:list
        # Policy is requested only in this CPU acceptance harness, once per smoke reset.
        # Production Actor/Controller imports never request this hidden planning capability.
        for index,row in enumerate(rows):
            adapter=AlfworldAdapter(row['game_file'],row['seed'],protocol='v2',max_active_envs=1)
            adapter._load();handles.append(id(adapter._env))
            assert not adapter._env.request_infos.policy_commands
            adapter._env.request_infos.policy_commands=True
            state=adapter._env.reset();plan=list(state.get('policy_commands') or [])
            adapter._env.request_infos.policy_commands=False
            root=adapter._record(state,False)
            assert 0<len(plan)<=50
            for action in ['look']*(50-len(plan))+plan:record=adapter.step(action)
            assert record.raw_env_done and record.local_step_limit_reached
            branch=Branch('success_'+str(index),list(adapter.actions));branches.append((branch,1))
            vault.capture(adapter.seal(branch.branch_id))
            metrics.append(adapter.pool_metrics());adapter.close()
            # Reload a different game into the same interpreter and seal its unsolved root.
            other=rows[(index+1)%len(rows)]
            fresh=AlfworldAdapter(other['game_file'],other['seed'],protocol='v2',max_active_envs=1)
            fresh.reset();handles.append(id(fresh._env))
            branch=Branch('unsolved_'+str(index),[]);branches.append((branch,0))
            vault.capture(fresh.seal(branch.branch_id))
            metrics.append(fresh.pool_metrics());fresh.close()
            result['native_samples'].append(dict(task_type=row['task_type'],success_at_L50=True,
                success_actions=len(plan),reload_to=other['task_type'],pool_metrics=metrics[-2:]))
            save();print('NATIVE_SMOKE_PASSED '+row['task_type'],flush=True)
        vault.mark_committed(branches[0][0])
        outcomes=[vault.evaluate_explored(branch) for branch,expected in branches]
        assert outcomes==[expected for branch,expected in branches]
        assert len(set(handles))==1 and all(m['active_pddl_envs']==1 for m in metrics)
        mappings=[m['pddl_library_mappings'] for m in metrics]
        assert mappings[0]>0 and len(set(mappings))==1,mappings
        result.update(sealed_outcomes_survive_reuse=True,sealed_outcomes=outcomes,
            interpreter_count=len(set(handles)),library_mappings=mappings)
        # Real inherited flock descriptors remain exclusive after parent closes its copies.
        import fcntl
        lock_paths=[args.output/'gpu_cpu_test.lock',args.output/'queue_cpu_test.lock']
        owners=[p.open('a+') for p in lock_paths]
        for owner in owners:fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        program='''import fcntl,json,os,sys
fds=[int(x) for x in sys.argv[1:3]];paths=sys.argv[3:]
assert all(os.fstat(fd).st_ino==os.stat(p).st_ino for fd,p in zip(fds,paths))
print('READY',flush=True);sys.stdin.readline()
assert all(os.fstat(fd).st_ino==os.stat(p).st_ino for fd,p in zip(fds,paths))
print(json.dumps(dict(inherited_fd_inode_match=True,cuda=os.environ['CUDA_VISIBLE_DEVICES'])),flush=True)
'''
        child=subprocess.Popen([sys.executable,'-c',program,*[str(h.fileno()) for h in owners],*map(str,lock_paths)],
            pass_fds=tuple(h.fileno() for h in owners),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        assert child.stdout.readline().strip()=='READY'
        for owner in owners:owner.close()
        for path in lock_paths:
            with path.open('a+') as competitor:
                try:fcntl.flock(competitor,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:raise AssertionError('Child lost inherited exclusivity')
        output,errors=child.communicate('finish\n',timeout=30)
        assert child.returncode==0,errors
        result['inherited_fd']=json.loads(output)
        for path in lock_paths:
            with path.open('a+') as competitor:fcntl.flock(competitor,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result.update(status='passed',ended_at=time.time(),queue_smoke_passed=True)
    except Exception as error:
        result.update(status='failed',error=type(error).__name__+': '+str(error),ended_at=time.time())
        save();raise
    save();print('CPU_ACCEPTANCE_PASSED '+str(receipt),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
