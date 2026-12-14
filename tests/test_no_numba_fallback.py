"""Frozen builds may exclude the optional numba/llvmlite compiler runtime."""
import subprocess
import sys
import textwrap
from pathlib import Path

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


def _run_blocked(code, timeout=300):
    """Run ``code`` in a subprocess where numba and llvmlite cannot be imported."""
    return subprocess.run(
        [sys.executable, '-c', _BLOCK_COMPILER + code], cwd=str(_REPO),
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout)


def test_blocker_hides_the_optional_compiler_runtime():
    result = _run_blocked(textwrap.dedent('''
        for name in ('numba', 'llvmlite'):
            try:
                __import__(name)
            except ModuleNotFoundError:
                continue
            raise SystemExit(name + ' was importable despite the blocker')
        print('blocked')
    '''))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'blocked' in result.stdout


def test_depth_preview_and_kernel_modules_import_without_numba():
    result = _run_blocked(textwrap.dedent('''
        import sys
        for name in ('fusion_methods._depth_kernel', 'fusion_methods._depth_warmup',
                     'core.live_preview', 'core._alignment_kernels', 'core._ecc_native',
                     'fusion_methods._openfocus_kernels'):
            __import__(name)
        from fusion_methods import _depth_kernel
        assert _depth_kernel.NUMBA_AVAILABLE is False
        assert _depth_kernel.njit(lambda value: value)(3) == 3
        assert _depth_kernel.njit(nogil=True)(lambda value: value)(4) == 4
        leaked = [name for name in sys.modules if name.split('.', 1)[0] in ('numba', 'llvmlite')]
        assert not leaked, leaked
        print('clean')
    '''))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'clean' in result.stdout


def test_openfocus_resample_leaf_depends_only_on_the_optional_runtime():
    """The resampling leaf must never fail for a reason other than the missing runtime."""
    result = _run_blocked(textwrap.dedent('''
        try:
            import fusion_methods._openfocus_resample
        except ModuleNotFoundError as exc:
            root = (exc.name or '').split('.', 1)[0]
            assert root in ('numba', 'llvmlite'), f'unexpected missing dependency: {exc}'
        print('leaf')
    '''))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'leaf' in result.stdout


def test_warm_depth_cache_is_a_clean_noop_without_numba():
    result = _run_blocked(textwrap.dedent('''
        from fusion_methods._depth_warmup import warm_depth_cache
        assert warm_depth_cache() is True
        print('warmed')
    '''))
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'warmed' in result.stdout


def test_openfocus_a_alignment_and_bc_run_without_numba():
    result = _run_blocked(textwrap.dedent('''
        import numpy as np
        from fusion_methods.openfocus_a import openfocus_a_impl
        rng = np.random.default_rng(11)
        frames = [rng.integers(0, 256, (32, 40, 3), dtype=np.uint8) for _ in range(3)]
        output = openfocus_a_impl(frames, thread_count=1, use_gpu=False)
        assert output.ndim == 3 and output.shape[:2] == (32, 40)

        from core import openfocus_alignment as alignment
        moved = np.roll(frames[0], 2, axis=0)
        plan = alignment.estimate_translation_plan([frames[0], moved], max_shift_ratio=0.25)
        assert len(plan.transforms) == 2
        assert alignment.apply_translation(moved, plan.transforms[1]).shape == moved.shape

        from core._native import native_available
        from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
        for name, runner in (('openfocus_b', openfocus_b_impl), ('openfocus_c', openfocus_c_impl)):
            try:
                fused = runner(frames, thread_count=1, use_gpu=False)
            except ModuleNotFoundError as exc:
                root = (exc.name or '').split('.', 1)[0]
                assert root in ('numba', 'llvmlite'), f'{name} failed for a non-optional reason: {exc}'
                assert not native_available(), f'{name} must complete with native acceleration'
            else:
                assert fused.ndim == 3 and fused.shape[:2] == (32, 40)
        print('ran')
    '''), timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'ran' in result.stdout