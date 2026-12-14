"""The resample leaf stays bit-exact when the compiler runtime is excluded."""
import io
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_BLOCK_COMPILER = textwrap.dedent('''
    import sys

    class _CompilerBlocker:
        """Refuse the optional compiler runtime, as frozen builds exclude it."""

        @staticmethod
        def _blocked(name):
            return name.split('.', 1)[0] in ('numba', 'llvmlite')

        def find_spec(self, name, path=None, target=None):
            if self._blocked(name):
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, _CompilerBlocker())
''')

_CHILD_PARITY = '''
import importlib.util
import io
import os
import sys

import numpy as np

spec = importlib.util.spec_from_file_location('parity_child', os.environ['OF_PARITY_CHILD'])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
data = np.load(io.BytesIO(sys.stdin.buffer.read()))
results = module._compute_results(data)
leaked = [name for name in sys.modules if name.split('.', 1)[0] in ('numba', 'llvmlite')]
assert not leaked, leaked
output = io.BytesIO()
np.savez(output, **results)
sys.stdout.buffer.write(output.getvalue())
'''

_CHILD_FMA = '''
import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location('fma_child', os.environ['OF_PARITY_CHILD'])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from fusion_methods._openfocus_resample import _fma_f32

for row in module._FMA_EDGE_CASES:
    left, right, addend = (np.uint32(bits).view(np.float32) for bits in row[:3])
    got = np.float32(_fma_f32(left, right, addend)).view(np.uint32)
    assert got == row[3], [hex(int(value)) for value in row]
print('edges')
'''

# Bit patterns of float32 fused product-sums at the rounding edges: ties to even,
# the subnormal grid, signed-zero underflow, overflow, and exact cancellation
# residue. The expected column is the llvm.fma result the kernels produce.
_FMA_EDGE_CASES = np.array([
    [0x3f800000, 0x3f800000, 0x3f800000, 0x40000000],
    [0x3f800000, 0xbf800000, 0x3f800000, 0x00000000],
    [0x3f800000, 0x3f800000, 0xbf800000, 0x00000000],
    [0x40400000, 0x40a00000, 0xc1700000, 0x00000000],
    [0x3dcccccd, 0x3e4ccccd, 0xbca3d70a, 0x308f5c29],
    [0x39800000, 0x39800000, 0x3f800000, 0x3f800000],
    [0xb9800000, 0x39800000, 0x3f800000, 0x3f7fffff],
    [0x39800000, 0x39800000, 0xbf800000, 0xbf7fffff],
    [0x39000000, 0x3a000000, 0x3f800000, 0x3f800000],
    [0x3f800001, 0x3f800000, 0xbf800000, 0x34000000],
    [0x3f800000, 0x3f800001, 0x00000000, 0x3f800001],
    [0x00000001, 0x3f000000, 0x00000000, 0x00000000],
    [0x80000001, 0x3f000000, 0x00000000, 0x80000000],
    [0x00000001, 0x3f000000, 0x00000001, 0x00000002],
    [0x00080000, 0x35800000, 0x00000000, 0x00000000],
    [0x80080000, 0x35800000, 0x00000001, 0x00000000],
    [0x80000000, 0x80000000, 0x80000000, 0x00000000],
    [0x80000000, 0x3f800000, 0x00000000, 0x00000000],
    [0x00000000, 0xc0a00000, 0x00000000, 0x00000000],
    [0x80000000, 0x80000000, 0x40a00000, 0x40a00000],
    [0x00000000, 0x00000000, 0x80000000, 0x00000000],
    [0x3f800000, 0x00000000, 0x80000000, 0x00000000],
    [0x7f7fffff, 0x3f800000, 0x00000000, 0x7f7fffff],
    [0xff7fffff, 0x3f800000, 0x00000000, 0xff7fffff],
    [0x71800000, 0x71800000, 0x00000000, 0x7f800000],
    [0xff000000, 0x40000000, 0x00000000, 0xff800000],
    [0x73800000, 0x73800000, 0x00000000, 0x7f800000],
    [0x73800000, 0x4b7fffff, 0x00000000, 0x7f7fffff],
    [0x73800000, 0x4b7fffff, 0xf3800000, 0x7f7ffffe],
    [0x71800001, 0x3f800000, 0xf1800000, 0x66000000],
    [0x7e800000, 0x40800000, 0x00000000, 0x7f800000],
], dtype=np.uint32)


def _run_blocked(code, payload=None, extra_env=None, timeout=600):
    """Run ``code`` in a subprocess where numba and llvmlite cannot be imported."""
    environment = dict(os.environ)
    environment.update(extra_env or {})
    completed = subprocess.run(
        [sys.executable, '-c', _BLOCK_COMPILER + code], cwd=str(_REPO),
        input=payload, capture_output=True, env=environment, timeout=timeout)
    if completed.returncode != 0:
        raise AssertionError(
            f'blocked child failed ({completed.returncode}):\\n'
            + completed.stderr.decode(errors='replace'))
    return completed


def _compute_results(data):
    """Run the public resample API over payload arrays; shared by parent and blocked child."""
    from fusion_methods import _openfocus_resample as resample
    from fusion_methods._openfocus_axes import _axis_plan, half_gray_axes

    results = {}
    for name in map(str, data['half_names']):
        results['half_' + name] = resample.half_gray(data['src_' + name])
    vertical, horizontal = half_gray_axes(*data['src_noise'].shape)
    results['half_noise_explicit_axes'] = resample.half_gray(data['src_noise'], axes=(vertical, horizontal))
    for position in range(len(data['expand_targets'])):
        source = data['src_' + str(data['expand_sources'][position])]
        target = tuple(int(value) for value in data['expand_targets'][position])
        results[f'expand_{position}'] = resample.expand_depth(source, target)
    for position in range(len(data['plan_kinds'])):
        first, second = int(data['plan_a'][position]), int(data['plan_b'][position])
        plans = (half_gray_axes(first, second) if data['plan_kinds'][position] == 0
                 else (_axis_plan(first, second, linear=True),))
        for position_in_plan, plan in enumerate(plans):
            results[f'plan_{position}_{position_in_plan}_indices'] = plan.indices
            results[f'plan_{position}_{position_in_plan}_weights'] = plan.weights.view(np.uint32)
            results[f'plan_{position}_{position_in_plan}_counts'] = plan.counts
    return results


def _payload():
    """Deterministic sources, targets, and plans for both worlds."""
    rng = np.random.default_rng(65535)
    noise = rng.integers(0, 65536, (66, 34), dtype=np.uint16)
    noise.flat[::5] = 65535
    noise.flat[1::7] = 0
    wide = rng.integers(0, 65536, (132, 102), dtype=np.uint16)
    small = rng.integers(0, 65536, (9, 13), dtype=np.uint16)
    small[0, 0], small[-1, -1] = 65535, 0
    sources = {
        'noise': noise,
        'zeros': np.zeros((66, 34), dtype=np.uint16),
        'maximum': np.full((66, 34), 65535, dtype=np.uint16),
        'transposed': np.asfortranarray(noise),
        'strided': wide[::2, 1::3],
        'eight_bit': rng.integers(0, 256, (17, 19), dtype=np.uint8),
        'banded': rng.integers(0, 65536, (260, 33), dtype=np.uint16),
        'single': np.array([[42765]], dtype=np.uint16),
        'row': np.array([[65535, 0, 32768, 1, 2, 65534]], dtype=np.uint16),
        'column': np.array([[7], [65535], [0], [3], [4], [65534]], dtype=np.uint16),
        'small': small,
        'tall': rng.integers(0, 65536, (17, 5), dtype=np.uint16),
    }
    arrays = {'src_' + name: source for name, source in sources.items()}
    arrays.update({
        'half_names': np.array(list(sources)),
        'expand_sources': np.array(['small', 'small', 'small', 'small', 'tall', 'tall']),
        'expand_targets': np.array([(18, 26), (19, 27), (9, 13), (5, 7), (34, 11), (17, 5)], dtype=np.int64),
        'plan_kinds': np.array([0, 0, 1, 1, 0], dtype=np.int64),
        'plan_a': np.array([66, 16, 66, 130, 9], dtype=np.int64),
        'plan_b': np.array([34, 32, 130, 65, 19], dtype=np.int64),
    })
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def test_blocker_refuses_the_optional_runtime():
    completed = _run_blocked(textwrap.dedent('''
        for name in ('numba', 'llvmlite'):
            try:
                __import__(name)
            except ModuleNotFoundError:
                continue
            raise SystemExit(name + ' was importable despite the blocker')
        print('blocked')
    '''))
    assert b'blocked' in completed.stdout


def test_resample_leaf_imports_and_stays_plain_without_numba():
    completed = _run_blocked(textwrap.dedent('''
        import sys
        from fusion_methods import _openfocus_resample as resample

        leaked = [name for name in sys.modules if name.split('.', 1)[0] in ('numba', 'llvmlite')]
        assert not leaked, leaked
        assert resample._resample_rows is resample._DEFAULT_RESAMPLE_ROWS
        assert not resample._resample_rows.signatures
        assert resample._fma_f32(1.0, 1.0, 1.0) == 2.0
        print('plain')
    '''))
    assert b'plain' in completed.stdout


def test_pure_fma_matches_the_ieee_edge_table_without_numba():
    completed = _run_blocked(_CHILD_FMA, extra_env={'OF_PARITY_CHILD': str(Path(__file__).resolve())})
    assert b'edges' in completed.stdout


def test_resample_matches_the_normal_path_without_numba():
    payload = _payload()
    completed = _run_blocked(_CHILD_PARITY, payload=payload,
                             extra_env={'OF_PARITY_CHILD': str(Path(__file__).resolve())})
    assert completed.stdout.startswith(b'PK'), completed.stdout[:64]
    blocked = np.load(io.BytesIO(completed.stdout))
    normal = _compute_results(np.load(io.BytesIO(payload)))
    assert sorted(blocked.files) == sorted(normal)
    for key in blocked.files:
        np.testing.assert_array_equal(blocked[key], normal[key], err_msg=key)


def test_openfocus_b_path_stays_bit_exact_without_numba():
    completed = _run_blocked('''
import io
import sys

import numpy as np

from fusion_methods._openfocus_resample import expand_depth, half_gray

gray = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.uint16)
assert half_gray(gray).shape == (1, 2)
assert expand_depth(np.array([[1, 2]], dtype=np.uint16), (4, 4)).shape == (4, 4)

try:
    from fusion_methods.openfocus_bc import openfocus_b_impl
    rng = np.random.default_rng(4242)
    frames = [rng.integers(0, 256, (32, 40, 3), dtype=np.uint8) for _ in range(3)]
    fused = openfocus_b_impl(frames, thread_count=1, use_gpu=False)
except ModuleNotFoundError as exc:
    root = (exc.name or '').split('.', 1)[0]
    assert root in ('numba', 'llvmlite'), f'the B path failed for a non-optional reason: {exc}'
    sys.stdout.buffer.write(b'compiler-required')
else:
    stream = io.BytesIO()
    np.savez(stream, result=fused)
    sys.stdout.buffer.write(stream.getvalue())
''')
    if not completed.stdout.startswith(b'PK'):
        assert completed.stdout == b'compiler-required', completed.stdout
        return
    blocked = np.load(io.BytesIO(completed.stdout))
    rng = np.random.default_rng(4242)
    frames = [rng.integers(0, 256, (32, 40, 3), dtype=np.uint8) for _ in range(3)]
    from fusion_methods.openfocus_bc import openfocus_b_impl
    expected = openfocus_b_impl(frames, thread_count=1, use_gpu=False)
    np.testing.assert_array_equal(blocked['result'], expected)