#!/usr/bin/env python3
"""Offline release lint for this curated source tree, not a general secret scanner."""
import ast
import hashlib
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT / 'overlay/mlc-qwen4-exp'
TOP = {'.gitignore', '.gitattributes', 'README.md', 'LICENSE', 'NOTICE', 'CONTRIBUTING.md', 'SECURITY.md'}
# The CUDA includes are compiled inside the two Seal4 translation units.
# Only the two reviewed model manifests are allowed under build/weights.
SEAL_INCLUDES = {
    'overlay/mlc-qwen4-exp/cpp/sealkv/' + name
    for name in ('bounded_attention.inc', 'bounded_stage.inc', 'pair51.inc',
                 'push_attention.inc', 'push_stage.inc')
}
MANIFESTS = {
    'build/weights/atomic-v6.json': 'aeaf83aedeb739f21cf7b2c4fef8eba53f524ba65608674bbc8e980d8b4bf9e5',
    'build/weights/unsloth.json': 'd455df80818b527f851f161742fa3ee3220bbb87ff2b814f261ab812bb968f82',
}
ALLOWED = {
    'build': {'.sh', '.py', '.txt', '.sha256'}, 'deploy': {'.sh', '.py', '.service'},
    'docs': {'.md'}, 'tools': {'.py'}, 'benchmarks': {'.py', '.json', '.cpp'},
    'overlay': {'.cc', '.cu', '.cuh', '.h', '.py', '.txt', '.md'},
}
SENSITIVE = re.compile(
    r'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_)[\w-]{20,}'
    r'|AKIA[A-Z0-9]{16}|sk-[a-zA-Z0-9_-]{30,}|https?://[^/\s]+:[^/\s]+@'
    r'|(?:/root/|/home/|/srv/|/Users/|\b[A-Za-z]:[\\/])|\b(?:10|192\.168)\.\d+\.\d+\.\d+\b'
    r'|(?i:(?:api[_-]?key|password|access_token|secret_key)\s*[:=]\s*[\x22\x27][^\x22\x27]{6,})')


def check():
    errors = []
    count = 0
    logo = ROOT / 'assets/mnemevolta.svg'
    if not logo.is_file():
        errors.append('missing project logo')
    for path in ROOT.rglob('*'):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {'.git', 'work', '.venv'} or '__pycache__' in rel.parts:
            continue
        if path.is_symlink():
            errors.append(f'{rel}: symbolic link')
            continue
        if path.is_dir():
            continue
        count += 1
        if path == logo:
            if path.stat().st_size > 8192:
                errors.append('unexpected logo size')
                continue
            svg = ElementTree.parse(path).getroot()
            ns = '{http://www.w3.org/2000/svg}'
            if (svg.tag != ns + 'svg' or any(node.tag not in {ns + 'svg', ns + 'title', ns + 'path'}
                                             for node in svg.iter()) or any(
                    key not in {'viewBox', 'width', 'height', 'role', 'aria-labelledby', 'id', 'fill', 'transform', 'd'}
                    or 'url(' in value.lower() for node in svg.iter() for key, value in node.attrib.items())):
                errors.append('expected a self-contained, path-only logo')
            continue
        approved = rel.as_posix() in MANIFESTS
        if (rel.as_posix() not in TOP and rel.as_posix() not in SEAL_INCLUDES and not approved
                and path.suffix not in ALLOWED.get(rel.parts[0], set())):
            errors.append(f'{rel}: unreviewed path or type')
        if path.suffix == '.cpp' and rel.as_posix() != 'benchmarks/llama_dual.cpp':
            errors.append(f'{rel}: unreviewed C++ driver')
        if path.suffix == '.json' and rel.as_posix() != 'benchmarks/results.json' and not approved:
            errors.append(f'{rel}: unreviewed data file')
        if path.stat().st_size > 800_000:
            errors.append(f'{rel}: unexpected size')
            continue
        text = path.read_text(encoding='utf-8')
        if approved and hashlib.sha256(text.encode()).hexdigest() != MANIFESTS[rel.as_posix()]:
            errors.append(f'{rel}: changed weight manifest requires review')
        if '\x00' in text:
            errors.append(f'{rel}: binary')
        if path.suffix == '.py':
            ast.parse(text, filename=str(rel))
        for n, line in enumerate(text.splitlines(), 1):
            if path != Path(__file__).resolve() and SENSITIVE.search(line):
                errors.append(f'{rel}:{n}: review potential credential or host path')
        if path.suffix == '.md':
            links = re.findall(r'\]\(([^)]+)\)', text)
            links += re.findall(r'<(?:a|img)\b[^>]*?\b(?:href|src)="([^"]+)"', text)
            for link in links:
                if '://' not in link and not (path.parent / link.split('#')[0]).exists():
                    errors.append(f'{rel}: missing link {link}')
    for name in TOP | SEAL_INCLUDES | set(MANIFESTS):
        if not (ROOT / name).is_file():
            errors.append(f'missing {name}')
    for name in re.findall(r'cpp/(?:gguf_native|sealkv)/[\w.]+\.cu\b',
                           (OVERLAY / 'CMakeLists.txt').read_text(encoding='utf-8')):
        if not (OVERLAY / name).is_file():
            errors.append(f'missing CUDA source: {name}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'PASS: {count} files checked for type, size, UTF-8, Python syntax, links and common secret patterns')
    return 0


if __name__ == '__main__':
    raise SystemExit(check())
