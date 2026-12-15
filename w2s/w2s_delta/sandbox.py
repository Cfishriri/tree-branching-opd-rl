"""Isolated Linux child for one standard HumanEval test. Never run submissions in the worker."""
import ctypes as ct
import os
import resource
import sys


def isolate():
    import importlib
    for module in ('math', 'itertools', 'functools', 'typing', 'collections.abc', 'operator',
                   're', 'string', 'statistics', 'random', 'fractions', 'decimal', 'bisect',
                   'heapq', 'hashlib', 'cmath', 'datetime', 'copy', 'enum', 'array'):
        importlib.import_module(module)
    sec = ct.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype = ct.c_void_p
    ctx = ct.c_void_p(sec.seccomp_init(0x00050001))  # EPERM unless allowed
    if not ctx:
        raise OSError('No seccomp context')
    for name in (b'read', b'write', b'close', b'brk', b'mmap', b'mremap', b'munmap',
                 b'madvise', b'futex', b'clock_gettime', b'getrandom', b'getpid', b'gettid',
                 b'rt_sigaction', b'rt_sigprocmask', b'rt_sigreturn', b'exit', b'exit_group'):
        num = sec.seccomp_syscall_resolve_name(name)
        if num < 0 or sec.seccomp_rule_add(ctx, 0x7fff0000, num, 0):
            raise OSError('Cannot set syscall policy')
    for kind, limit in ((resource.RLIMIT_AS, 512 << 20), (resource.RLIMIT_CPU, 3),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_CORE, 0),
                        (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_NOFILE, 3)):
        resource.setrlimit(kind, (limit, limit))
    os.chroot('.')
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if os.geteuid() != 65534 or sec.seccomp_load(ctx):
        raise OSError('Isolation failed')


if __name__ == '__main__':
    source = sys.stdin.buffer.read().decode('utf-8')
    isolate()
    try:
        exec(compile(source, '<submission>', 'exec'), {'__name__': '__submission__'})
    except BaseException:
        os._exit(10)
    os._exit(20)
