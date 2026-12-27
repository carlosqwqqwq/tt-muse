#!/usr/bin/env python3
"""Check the emitted tt-bare programs against the launch mailbox.

Compile the release library with TT_BARE_EMIT_DIR pointing at an empty
directory. Pass that directory to this script. A cached cargo invocation
which skipped all procedural macros must not be accepted as a check.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def image_metrics(text, blob):
    layout = re.search(r'^rv64=false base=(0x[0-9a-f]+) functions=\d+ image_bytes=(\d+)$',
                       text, re.M)
    if not layout or int(layout[1],16) or int(layout[2]) != len(blob) or not blob:
        raise ValueError('image length or origin')
    if 'launch+reserved 0xb000..0x10000' not in text or len(blob) > 0xb000:
        raise ValueError('mailbox boundary')
    cores = re.findall(r'^core=(\w+) analysis=(\w+) .*?stack_bytes=(\d+) stack_budget=(\d+)',
                       text,re.M)
    if sorted(c[0] for c in cores) != ['BRISC','NCRISC','TRISC0','TRISC1','TRISC2']:
        raise ValueError('expected five worker harts')
    if any(int(c[2])>int(c[3]) for c in cores):
        raise ValueError('reported stack above budget')
    return dict(bytes=len(blob),spare=0xb000-len(blob),
                max_reported_stack=max(int(c[2]) for c in cores),
                unverified=[name for name,status,*_ in cores if status=='unverified'],
                sha256=hashlib.sha256(blob).hexdigest())


def audit(root, require=()):
    if list(root.rglob('*.rejected.s')):
        raise ValueError('rejected images in report directory')
    reports = {}
    for path in sorted(root.glob('*.report')):
        if not path.read_text().startswith("target=riscv32"):
            continue
        try:
            reports[path.stem] = image_metrics(path.read_text(), path.with_suffix('.bin').read_bytes())
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from e
    missing = set(require) - reports.keys()
    if not reports or missing:
        raise ValueError(f'empty report directory or missing programs {sorted(missing)}')
    return reports


def embedded(root, require, binary):
    """Check the linked programs, independently of compiler cache paths."""
    host = binary.read_bytes()
    offsets = {}
    for name in require:
        image = (root / (name + '.bin')).read_bytes()
        offset = host.find(image)
        if not image or offset < 0:
            raise ValueError(f'{name} does not match the bytes in {binary}')
        offsets[name] = offset
    return offsets


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--require", nargs="+", default=['resident_wide','prefill_long_layer'])
    p.add_argument("--in-binary", type=Path, action="append", default=[],
                   help="require the full bytes of each requested program in this executable")
    args = p.parse_args()
    reports = audit(args.root,args.require)
    for binary in args.in_binary:
        embedded(args.root,args.require,binary)
    print(json.dumps(reports,indent=2))
