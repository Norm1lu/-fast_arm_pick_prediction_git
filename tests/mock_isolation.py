#!/usr/bin/env python3
"""Run a mock ROS harness in fresh network, IPC, mount and shared-memory namespaces.

Usage: python3 tests/mock_isolation.py -- python3 tests/dual_gate_mock_integration.py
Failure to create or verify every boundary aborts before launching the harness.
"""
import os
from pathlib import Path
import socket
import subprocess
import sys

MARKER = 'FAST_ARM_MOCK_PRIVATE_NAMESPACE'


def namespace_ids():
    return {name: str(os.stat('/proc/self/ns/' + name).st_ino) for name in ('net', 'ipc', 'mnt')}


def shm_mount_is_tmpfs():
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, sep, after = line.partition(' - ')
        if sep and before.split()[4] == '/dev/shm' and after.split()[0] == 'tmpfs':
            return True
    return False


def verify_new_namespaces():
    current = namespace_ids()
    for name, actual in current.items():
        parent = os.environ.get('FAST_ARM_PARENT_NS_' + name.upper())
        if not parent or not parent.isdigit() or actual == parent:
            raise RuntimeError('Missing or non-isolated ' + name + ' namespace')


def verify_private_environment():
    """Verify fresh namespaces and local-only interfaces; raise on any doubt."""
    if sys.platform != 'linux' or os.environ.get(MARKER) != '1':
        raise RuntimeError('Mock ROS tests require the private-namespace launcher')
    verify_new_namespaces()
    previous = os.environ.get('FAST_ARM_PARENT_SHM_DEVICE')
    if (not previous or not previous.isdigit() or str(os.stat('/dev/shm').st_dev) == previous
            or not shm_mount_is_tmpfs()):
        raise RuntimeError('/dev/shm is not a fresh private tmpfs mount')
    if {name for _index, name in socket.if_nameindex()} != {'lo'}:
        raise RuntimeError('Private network has an unexpected interface')
    loopback = subprocess.check_output(['ip', '-o', 'link', 'show', 'dev', 'lo'], text=True)
    flags = loopback.partition('<')[2].partition('>')[0].split(',')
    if 'UP' not in flags:
        raise RuntimeError('Private loopback is not up')
    if os.environ.get('RMW_IMPLEMENTATION') != 'rmw_fastrtps_cpp':
        raise RuntimeError('Unverified ROS middleware')


def main():
    args = sys.argv[1:]
    if args and args[0] == '--inside':
        if len(args) < 3 or args[1] != '--':
            raise SystemExit('missing mock harness command')
        # Do not change mounts unless unshare has already created all three
        # namespaces. This protects against accidental direct --inside calls.
        verify_new_namespaces()
        subprocess.run(['mount', '--make-rprivate', '/'], check=True)
        subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=128m', 'tmpfs', '/dev/shm'], check=True)
        subprocess.run(['ip', 'link', 'set', 'lo', 'up'], check=True)
        os.environ[MARKER] = '1'
        verify_private_environment()
        os.execvpe(args[2], args[2:], os.environ)
    if not args or args[0] != '--' or len(args) < 2:
        raise SystemExit(__doc__)
    if sys.platform != 'linux':
        raise SystemExit('Linux namespaces are required for isolated mock tests')
    env = os.environ.copy()
    env.pop(MARKER, None)
    for name, value in namespace_ids().items():
        env['FAST_ARM_PARENT_NS_' + name.upper()] = value
    env['FAST_ARM_PARENT_SHM_DEVICE'] = str(os.stat('/dev/shm').st_dev)
    # Ignore inherited transport/discovery customizations; the network and
    # shared-memory boundaries remain mandatory even with this restriction.
    for key in ('FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE',
                'FASTDDS_BUILTIN_TRANSPORTS', 'CYCLONEDDS_URI'):
        env.pop(key, None)
    env['RMW_IMPLEMENTATION'] = 'rmw_fastrtps_cpp'
    env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.execvpe('unshare', ['unshare', '-Urnmi', sys.executable, __file__, '--inside', *args], env)


if __name__ == '__main__':
    main()
