"""The chip's identity: one sha256 over every file that determines its behaviour (chip/**.py and .json, the registry, the
decode tables, the measured law table, the PWP server). Computed once per process at import, i.e. over what this process
loaded; every result record carries it and a report over records with mixed hashes is refused (2zw-FAM review)."""
import hashlib, os
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DATA = ['REGISTRY.md', 'tests/decode_table.json', 'tests/observed_sets.json', 'arch/OPCODES.md', 'arch/FORMS.md',
        'arch/FORMS_ROWS.md', 'cells/timing/measure.json', 'tests/diff/pwp/bin/pwp_server', 'tests/diff/pwp/pwp_server.cpp']


def files():
    out = []
    for dp, dn, fn in os.walk(os.path.join(ROOT, 'chip')):
        dn[:] = [d for d in dn if d != '__pycache__' and not d.startswith('numba_cache')]
        out += [os.path.relpath(os.path.join(dp, f), ROOT) for f in fn if f.endswith(('.py', '.json'))]
    return sorted(set(r.replace(os.sep, '/') for r in out + DATA))


def manifest():
    return {rel: hashlib.sha256(open(os.path.join(ROOT, rel), 'rb').read()).hexdigest() for rel in files()
            if os.path.exists(os.path.join(ROOT, rel))}


def digest(man):
    return hashlib.sha256(''.join(f'{k} {v}\n' for k, v in sorted(man.items())).encode()).hexdigest()


MANIFEST = manifest()
CHIP_HASH = digest(MANIFEST)

if __name__ == '__main__':
    print(CHIP_HASH)
