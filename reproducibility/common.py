"""Portable, read-only source access and explicit output helpers."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import pickle
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'Paper A/Draft/Draft_by_Edina'
SCRATCH = ROOT / 'shared_and_support/scratch'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4194304), b''): h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f: json.dump(clean(value), f, indent=2, allow_nan=False)

def write_csv(path, records):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not records: raise ValueError('Empty table: ' + str(path))
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader()
        w.writerows([{k: json.dumps(clean(v)) if isinstance(v, (dict, list, tuple)) else clean(v)
                      for k, v in row.items()} for row in records])

class NumericUnpickler(pickle.Unpickler):
    """Only permit NumPy array reconstruction, not arbitrary archived globals."""
    def find_class(self, module, name):
        if module == 'numpy' and name in ('ndarray', 'dtype'): return getattr(np, name)
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name in ('_reconstruct', 'scalar'):
            return getattr(np._core.multiarray, name)
        raise pickle.UnpicklingError(f'Unsupported serialized global {module}.{name}')

def load_npz(path):
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith('.npy'): continue
            with archive.open(member) as f:
                version = np.lib.format.read_magic(f)
                if version == (1, 0): shape, order, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2, 0): shape, order, dtype = np.lib.format.read_array_header_2_0(f)
                else: raise ValueError(f'Unsupported NPY version {version}')
                arrays[member[:-4]] = NumericUnpickler(f).load() if dtype.hasobject else np.frombuffer(
                    f.read(), dtype=dtype).copy().reshape(shape, order='F' if order else 'C')
    return arrays

def functions_from_source(path, names):
    """Extract pure numerical functions without running module top-level code."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    if {x.name for x in nodes} != set(names): raise ValueError('Function extraction mismatch')
    namespace = {'np': np, 'NG': 25}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace

def first_event(values, threshold, direction=1, persistence=1):
    """Discrete first crossing, distinguishing pre-existing membership and censoring.

    Persistence is in saved observations, not physical time. NaNs never establish events.
    No interpolation across observations. A terminal single observation is not persistence.
    """
    x = np.asarray(values, float)
    if not len(x) or not np.isfinite(x[0]): return {'status': 'initial_missing', 'index': None}
    condition = x >= threshold if direction == 1 else x <= threshold
    condition &= np.isfinite(x)
    if condition[0]: return {'status': 'already_satisfied_at_start', 'index': 0}
    for i in range(1, len(x) - persistence + 1):
        if condition[i:i+persistence].all(): return {'status': 'observed', 'index': i}
    return {'status': 'not_observed_before_end', 'index': None}

def minimum_image(delta, box):
    """Orthorhombic minimum-image displacement; triclinic inputs rejected by parser."""
    return delta - box * np.rint(delta / box)
