"""Standalone symbolic worker, deliberately imports no torch or model code."""
import ctypes
import errno
import json
import os
from pathlib import Path
import sys
import socket

RAW_IO = None

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sympy as sp
from w2s.sympy_verifier import compare_trees


def restrict_worker(memory_mib):
    # Resolve imports and representative lazy CAS paths before revoking I/O.
    sp.simplify(sp.sqrt(8) - 2 * sp.sqrt(2))
    sp.simplify(sp.sqrt(2) - sp.sqrt(3))
    sp.cancel((sp.pi + 1) / 2 - sp.pi)
    sp.real_root(-8, 3)
    capability = dict(memory_limit_mib=memory_mib, network_files='python_audit_policy', os_io_isolation=False)
    if sys.platform == 'linux':
        global RAW_IO
        libc = ctypes.CDLL(None)
        raw_open, raw_socket = libc.open, libc.socket
        raw_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        raw_socket.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        RAW_IO = (raw_open, raw_socket)
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (memory_mib * 2**20, memory_mib * 2**20))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        sec = ctypes.CDLL('libseccomp.so.2', use_errno=True)
        sec.seccomp_init.argtypes = [ctypes.c_uint32]
        sec.seccomp_init.restype = ctypes.c_void_p
        sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
        sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
        sec.seccomp_load.argtypes = [ctypes.c_void_p]
        sec.seccomp_release.argtypes = [ctypes.c_void_p]
        ctx = sec.seccomp_init(0x00050000 | errno.EPERM)
        if not ctx:
            raise RuntimeError('seccomp init failed')
        allowed = ('read', 'write', 'close', 'brk', 'mmap', 'mprotect', 'munmap', 'mremap', 'madvise',
                   'futex', 'clock_gettime', 'clock_nanosleep', 'nanosleep', 'getrandom', 'getpid', 'gettid',
                   'rt_sigaction', 'rt_sigprocmask', 'rt_sigreturn', 'sigaltstack', 'sched_yield',
                   'exit', 'exit_group', 'restart_syscall', 'getrusage')
        for name in allowed:
            number = sec.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, number, 0):
                raise RuntimeError('seccomp rule failed')
        if sec.seccomp_load(ctx):
            raise RuntimeError('seccomp load failed')
        sec.seccomp_release(ctx)
        capability.update(network_files='linux_seccomp_default_deny', os_io_isolation=True)
    elif os.name == 'nt':
        # Kernel-enforced memory and process-count limits. Python I/O is additionally
        # revoked below; it is not advertised as an AppContainer security boundary.
        from ctypes import wintypes
        class Basic(ctypes.Structure):
            _fields_ = [('PerProcessUserTimeLimit', ctypes.c_longlong), ('PerJobUserTimeLimit', ctypes.c_longlong),
                        ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                        ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                        ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ('ReadOperationCount', 'WriteOperationCount',
                        'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
        class Extended(ctypes.Structure):
            _fields_ = [('BasicLimitInformation', Basic), ('IoInfo', IO), ('ProcessMemoryLimit', ctypes.c_size_t),
                        ('JobMemoryLimit', ctypes.c_size_t), ('PeakProcessMemoryUsed', ctypes.c_size_t),
                        ('PeakJobMemoryUsed', ctypes.c_size_t)]
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        job = kernel.CreateJobObjectW(None, None)
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x100 | 0x8 | 0x2000
        limits.BasicLimitInformation.ActiveProcessLimit = 1
        limits.ProcessMemoryLimit = memory_mib * 2**20
        if not job or not kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise RuntimeError('Windows Job memory limit setup failed')
        if not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
            raise RuntimeError('Windows Job assignment failed')
        capability['windows_job'] = True
    else:
        raise RuntimeError('Unsupported worker platform')
    def deny_io(event, args):
        if event == 'open' or event.startswith(('socket.', 'subprocess.', 'os.', 'ctypes.')):
            raise PermissionError('Symbolic worker I/O denied')
    sys.addaudithook(deny_io)
    return capability


def self_tests():
    results = {}
    for name, action in [('file_read', lambda: open(__file__, 'rb')),
                         ('file_write', lambda: open(__file__ + '.forbidden', 'wb')),
                         ('network', lambda: socket.socket())]:
        try:
            resource = action()
            resource.close()
            results[name] = 'unexpectedly_allowed'
        except PermissionError:
            results[name] = 'denied'
    if RAW_IO:
        raw_open, raw_socket = RAW_IO
        results['os_file_read'] = 'denied' if raw_open(__file__.encode(), 0, 0) == -1 else 'unexpectedly_allowed'
        results['os_network'] = 'denied' if raw_socket(socket.AF_INET, socket.SOCK_STREAM, 0) == -1 else 'unexpectedly_allowed'
    try:
        # Exceeds the kernel limit, not merely a parser limit.
        allocation = bytearray(600 * 2**20)
        results['memory'] = 'unexpectedly_allowed'
        del allocation
    except MemoryError:
        results['memory'] = 'denied'
    return results


def main():
    try:
        sandbox = restrict_worker(int(sys.argv[1]))
        print(json.dumps(dict(ready=True, sandbox=sandbox)), flush=True)
    except Exception as error:
        print(json.dumps(dict(ready=False, error=str(error))), flush=True)
        return 1
    if '--self-test' in sys.argv:
        print(json.dumps(self_tests()), flush=True)
        return 0
    for line in sys.stdin:
        try:
            data = json.loads(line)
            # JSON arrays are converted only into our own fixed AST tuples.
            def tuples(value):
                return tuple(tuples(x) for x in value) if isinstance(value, list) else value
            prediction, gold = tuples(data['prediction']), tuples(data['gold'])
            try:
                # Validate gold separately so a bad gold cannot become a wrong answer.
                compare_trees(gold, gold, sp)
            except ValueError as error:
                result = dict(status='verifier_error', reason='invalid_gold:' + str(error))
            else:
                state, actual, expected = compare_trees(prediction, gold, sp)
                result = dict(status=state, prediction=actual, gold=expected)
        except ValueError as error:
            result = dict(status='format_invalid', reason=str(error))
        except Exception as error:
            result = dict(status='verifier_error', reason=type(error).__name__ + ':' + str(error))
        print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
