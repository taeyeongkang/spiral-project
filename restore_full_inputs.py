"""Restore hash-verified private fixtures locally, never upload restored files."""
import argparse, hashlib, json, zipfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(); p.add_argument('archive',type=Path); p.add_argument('destination',type=Path); a=p.parse_args()
manifest=json.loads((BASE/'frozen_input_manifest.json').read_text(encoding='utf-8'))
with zipfile.ZipFile(a.archive) as z:
    files={n for n in z.namelist() if not n.endswith('/')}
    prefixes=[x[:-len(next(iter(manifest)))] for x in files if x.endswith(next(iter(manifest)))]
    prefix=next((x for x in prefixes if all(x+n in files for n in manifest)),None)
    if prefix is None: raise SystemExit('Archive does not contain the frozen input set')
    if a.destination.exists(): raise SystemExit('Choose a new, non-repository destination')
    for name,h in manifest.items():
        b=z.read(prefix+name)
        if hashlib.sha256(b).hexdigest()!=h: raise SystemExit('Hash mismatch: '+name)
    for name,h in manifest.items():
        path=a.destination/name; path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(prefix+name))
print('Restored',len(manifest),'frozen input files. Run test_all.py in the new local folder only.')
