#!/usr/bin/env python3
"""Check out the exact upstream in a new work tree, then install the source overlay."""
import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / 'overlay/mlc-qwen4-exp'
UPSTREAM = 'https://github.com/alansrobotlab2/mlc-llm.git'
MLC = '1e76221ceab3271d029c352d478d16e69db9b079'
TVM = 'c8e7cf5a74a0b7877378f7461e2930b659bb349c'


def git(folder, *args):
    subprocess.run(['git', '-C', str(folder), *args], check=True)


def check_revision(folder, revision):
    head = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
    if head != revision:
        raise RuntimeError(f'Expected {revision}, found {head} in {folder}')


def install(dest):
    for source in sorted(OVERLAY.rglob('*')):
        rel = source.relative_to(OVERLAY)
        if source.is_symlink() or '.git' in rel.parts or '3rdparty' in rel.parts:
            raise ValueError(f'Unexpected overlay path: {rel}')
        if source.is_dir():
            continue
        target = dest / rel
        if target.resolve() != target or not source.is_file():
            raise ValueError(f'Not a regular destination: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest', type=Path, default=ROOT / 'work/mlc-llm')
    args = p.parse_args()
    dest = args.dest.absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve() != dest:
        p.error('Use a new directory without symlinks. Existing work is never overwritten.')
    if not (OVERLAY / 'CMakeLists.txt').is_file():
        p.error('Incomplete source overlay')
    dest.mkdir(parents=True)
    git(dest, 'init', '-q')
    git(dest, 'remote', 'add', 'origin', UPSTREAM)
    git(dest, 'fetch', '--depth=1', 'origin', MLC)
    git(dest, 'checkout', '--detach', 'FETCH_HEAD')
    check_revision(dest, MLC)
    git(dest, 'submodule', 'update', '--init', '--recursive', '--jobs', '4')
    check_revision(dest / '3rdparty/tvm', TVM)
    install(dest)
    print(f'Prepared {dest} (MLC {MLC}, TVM {TVM})')


if __name__ == '__main__':
    main()
