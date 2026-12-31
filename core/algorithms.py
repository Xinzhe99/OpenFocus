"""Explicit, dependency-free algorithm metadata and parameter validation."""
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
import math
from numbers import Real
from typing import cast


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    label_key: str
    default: object
    minimum: object = None
    maximum: object = None
    step: object = 1
    decimals: int = 0
    choices: tuple = ()
    odd: bool = False
    hint_key: str | None = None
    choice_labels: tuple = ()
    whole_level_editor: bool = False


@dataclass(frozen=True)
class DepthSpec:
    runner: str
    parameters: tuple = ()
    render_attached: bool = False
    streaming_sources: bool = False


@dataclass(frozen=True)
class FusionAlgorithm:
    id: str
    label_key: str
    display_name: str
    file_tag: str
    runner: str
    parameters: tuple = ()
    depth: DepthSpec | None = None
    hint_key: str | None = None
    environment: str | None = None
    resource_estimator: str | None = None
    parallel_frames: bool = False
    ordered_plan: bool = False
    neural: bool = False
    sort_frames: bool = False
    roi: str | None = None
    promotes_color: bool = False
    tile_decider: str | None = None
    default_exposure_match: bool = True
    default_base_correct: bool = False
    tile_runner: str | None = None
    depth_planner: str | None = None
    weights: str | None = None
    order_sensitive: bool = False
    category: str = 'spatial'
    resize_interpolation: str = 'linear'
    external_tiling_default: bool = True
    external_tiling_supported: bool = True
    streaming_sources: bool = False
    experimental: bool = True
    legacy: bool = False
    family: str = 'other'
    opencl: bool = False
    device_epilogue: bool = False
    native_u16: bool = False
    tile_on_memory_pressure: bool = False
    base_frame_side: str = 'last'
    supports_live_preview: bool = False
    manual_tiling_supported: bool = True
    tile_threshold_configurable: bool = True
    supports_resize: bool = True
    retains_native_preparation: bool = False
    linear_neural: bool = False
    optional_packages: tuple[str, ...] = ()
    unavailable_key: str = ''
    depth_ready_label_key: str = 'depth_rendered_ready'


@dataclass(frozen=True)
class RegistrationAlgorithm:
    id: str
    label_key: str
    file_tag: str
    runner: str | None = None
    parameters: tuple = ()
    steps: tuple = ()
    hint_key: str | None = None
    experimental: bool = True
    legacy: bool = False


FUSION_FAMILY_ORDER = ('openfocus', 'stackmff', 'other')
_FUSION: dict[str, FusionAlgorithm] = {}
_REGISTRATION: dict[str, RegistrationAlgorithm] = {}

_FUSION_RESERVED = frozenset((
    'self', 'fusion', 'images', 'input_source', 'img_resize', 'parameters', 'thread_count',
    'model_path', 'execution_plan', 'block_size', 'algorithm', 'overlap', 'should_cancel',
    'progress_callback', 'exposure_gains', 'deferred_exposure', 'source_all_uint8',
    'depth_override', 'tile_size', 'tile_overlap', 'focus_callback', 'algorithm_block_size',
    '_depth_override_is_codes'))
_TILE_RESERVED = frozenset(('imgs', 'img_dir', 'tile_coords', 'h', 'w', 'height', 'width', 'channels', 'out_dtype'))
_NEURAL_TILE_RESERVED = frozenset(('prepare', 'label', 'default_weights', 'mode_normalizer'))
_NEURAL_TILE_RUNNERS = frozenset((
    'core.multi_focus_fusion:MultiFocusFusion._fuse_tiled_ai_batched',
    'core.multi_focus_fusion:MultiFocusFusion._fuse_tiled_stackmffv4',
    'core.multi_focus_fusion:MultiFocusFusion._fuse_tiled_stackmff'))
_DEPTH_RESERVED = frozenset((
    'images', 'model_path', 'use_gpu', 'progress_callback', 'should_cancel',
    'thread_count', 'resource_preference', 'execution_plan', 'block_size'))
_REGISTRATION_RESERVED = frozenset((
    'self', 'registration', 'images', 'input_source', 'thread_count', 'should_cancel', 'output_path'))
_FUSION_BOOL_FIELDS = (
    'parallel_frames', 'ordered_plan', 'neural', 'sort_frames', 'promotes_color',
    'default_exposure_match', 'default_base_correct', 'order_sensitive',
    'external_tiling_default', 'external_tiling_supported', 'streaming_sources',
    'experimental', 'legacy', 'opencl', 'device_epilogue', 'native_u16', 'tile_on_memory_pressure',
    'supports_live_preview', 'manual_tiling_supported', 'tile_threshold_configurable',
    'supports_resize', 'retains_native_preparation', 'linear_neural')


def _validate_namespace(id: str, role: str, parameters: tuple[ParameterSpec, ...], reserved: frozenset[str]) -> None:
    for parameter in parameters:
        if parameter.key in reserved:
            raise ValueError(f'{role} algorithm {id!r} parameter {parameter.key!r} is reserved')


def _path(path: object) -> None:
    if not isinstance(path, str) or path.count(':') != 1:
        raise ValueError(f'Invalid lazy callable path: {path!r}')
    module, attrs = path.split(':')
    if not module or not attrs or any(not part.isidentifier() for part in f'{module}.{attrs}'.split('.')):
        raise ValueError(f'Invalid lazy callable path: {path!r}')


def resolve_runner(path: str):
    """Resolve ``module:Class.nested_callable`` without eager backend imports."""
    _path(path)
    module, attrs = path.split(':')
    result: object = import_module(module)
    for attr in attrs.split('.'):
        result = getattr(result, attr)
    if not callable(result):
        raise ValueError(f'Algorithm entry point is not callable: {path}')
    return result


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_parameter(spec: ParameterSpec, value: object):
    if spec.choices:
        if not any(type(value) is type(choice) and value == choice for choice in spec.choices):
            raise ValueError(f'Invalid choice for {spec.key}: {value!r}')
        return value
    if not _finite_number(value):
        raise ValueError(f'{spec.key} must be a finite number')
    num = cast(float, value)
    if spec.decimals == 0:
        if int(num) != num:
            raise ValueError(f'{spec.key} must be an integer')
        resolved: int | float = int(num)
    else:
        resolved = float(num)
    if spec.minimum is not None and resolved < cast(float, spec.minimum):
        raise ValueError(f'{spec.key} must be at least {spec.minimum}')
    if spec.maximum is not None and resolved > cast(float, spec.maximum):
        raise ValueError(f'{spec.key} must be at most {spec.maximum}')
    if spec.odd and resolved % 2 != 1:
        raise ValueError(f'{spec.key} must be odd')
    return resolved


def _parameters(specs: object) -> None:
    if not isinstance(specs, tuple):
        raise ValueError('Parameter descriptors must be a tuple')
    keys: set[str] = set()
    for spec in specs:
        if (not isinstance(spec, ParameterSpec) or not isinstance(spec.key, str)
                or not spec.key.isidentifier() or not isinstance(spec.label_key, str) or not spec.label_key):
            raise ValueError('Invalid parameter descriptor')
        if spec.key in keys:
            raise ValueError(f'Duplicate parameter: {spec.key}')
        keys.add(spec.key)
        if (not isinstance(spec.choices, tuple) or not isinstance(spec.decimals, int)
                or isinstance(spec.decimals, bool) or spec.decimals < 0):
            raise ValueError(f'Invalid parameter schema: {spec.key}')
        if not isinstance(spec.choice_labels, tuple) or (
                spec.choice_labels and len(spec.choice_labels) != len(spec.choices)):
            raise ValueError(f'Choice labels must match choices: {spec.key}')
        if any(not isinstance(label, str) or not label for label in spec.choice_labels):
            raise ValueError(f'Invalid choice label: {spec.key}')
        if not isinstance(spec.odd, bool) or (spec.hint_key is not None and not isinstance(spec.hint_key, str)):
            raise ValueError(f'Invalid parameter metadata: {spec.key}')
        if not isinstance(spec.whole_level_editor, bool) or (
                spec.whole_level_editor and (spec.choices or spec.step != 1)):
            raise ValueError(f'Invalid whole-level editor: {spec.key}')
        if spec.choices:
            if any(not isinstance(v, (str, int, float, bool))
                   or (isinstance(v, float) and not math.isfinite(v)) for v in spec.choices):
                raise ValueError(f'Invalid choices: {spec.key}')
            if len({(type(v), v) for v in spec.choices}) != len(spec.choices):
                raise ValueError(f'Duplicate choices: {spec.key}')
        else:
            for bound in (spec.minimum, spec.maximum, spec.step):
                if bound is not None and not _finite_number(bound):
                    raise ValueError(f'Invalid numeric schema: {spec.key}')
            if spec.step is None or cast(float, spec.step) <= 0 or (
                    spec.minimum is not None and spec.maximum is not None
                    and cast(float, spec.minimum) > cast(float, spec.maximum)):
                raise ValueError(f'Invalid numeric bounds: {spec.key}')
            if spec.odd and spec.decimals:
                raise ValueError(f'Odd parameters must be integers: {spec.key}')
        validate_parameter(spec, spec.default)


def _identity(spec: FusionAlgorithm | RegistrationAlgorithm) -> None:
    if (not isinstance(spec.id, str) or not spec.id.isidentifier()
            or not isinstance(spec.label_key, str) or not spec.label_key or not isinstance(spec.file_tag, str)
            or (spec.hint_key is not None and not isinstance(spec.hint_key, str))):
        raise ValueError('Invalid algorithm identity')
    _parameters(spec.parameters)


def register_fusion(spec: FusionAlgorithm) -> None:
    if not isinstance(spec, FusionAlgorithm):
        raise ValueError('Expected FusionAlgorithm')
    _identity(spec)
    if spec.id == 'none':
        raise ValueError("Fusion algorithm id 'none' is reserved for alignment-only output")
    if spec.id in _FUSION:
        raise ValueError(f'Duplicate fusion algorithm: {spec.id}')
    reserved = _FUSION_RESERVED
    if spec.tile_runner is not None:
        reserved = reserved | _TILE_RESERVED
    if spec.tile_runner in _NEURAL_TILE_RUNNERS:
        reserved = reserved | _NEURAL_TILE_RESERVED
    _validate_namespace(spec.id, 'fusion', spec.parameters, reserved)
    if not isinstance(spec.display_name, str) or not spec.display_name or not spec.file_tag:
        raise ValueError('Fusion display name and file tag are required')
    for field in _FUSION_BOOL_FIELDS:
        if not isinstance(getattr(spec, field), bool):
            raise ValueError(f'{field} must be boolean')
    if type(spec.base_frame_side) is not str or spec.base_frame_side not in ('first', 'last'):
        raise ValueError(f'Invalid base_frame_side: {spec.base_frame_side!r}')
    if not isinstance(spec.optional_packages, tuple) or any(
            not isinstance(pkg, str) or not pkg for pkg in spec.optional_packages):
        raise ValueError('optional_packages must be a tuple of non-empty strings')
    if not isinstance(spec.unavailable_key, str):
        raise ValueError('unavailable_key must be a string')
    if not isinstance(spec.depth_ready_label_key, str) or not spec.depth_ready_label_key:
        raise ValueError('depth_ready_label_key must be a non-empty string')
    if spec.sort_frames and spec.order_sensitive:
        raise ValueError('A sortable method cannot also require the input order')
    if spec.tile_on_memory_pressure and (not spec.tile_decider or not spec.resource_estimator):
        raise ValueError('Memory-driven tiling needs a tile decider and resource estimator')
    if spec.category not in ('ai', 'spatial', 'transform'):
        raise ValueError(f'Invalid fusion category: {spec.category!r}')
    if spec.family not in FUSION_FAMILY_ORDER:
        raise ValueError(f'Invalid fusion family: {spec.family!r}')
    if spec.resize_interpolation not in ('linear', 'area'):
        raise ValueError(f'Invalid source resize interpolation: {spec.resize_interpolation!r}')
    if spec.weights is not None and (
            not isinstance(spec.weights, str) or not spec.weights.startswith('weights/')
            or spec.weights.count('/') != 1 or not spec.weights.split('/', 1)[1].endswith('.onnx')):
        raise ValueError('weights must be weights/<file>.onnx')
    _path(spec.runner)
    for hook in (spec.environment, spec.resource_estimator, spec.roi,
                 spec.tile_decider, spec.tile_runner, spec.depth_planner):
        if hook is not None:
            _path(hook)
    if spec.depth is not None:
        if not isinstance(spec.depth, DepthSpec):
            raise ValueError('Invalid depth descriptor')
        for field in ('render_attached', 'streaming_sources'):
            if not isinstance(getattr(spec.depth, field), bool):
                raise ValueError(f'Depth {field} must be boolean')
        _path(spec.depth.runner)
        _parameters(spec.depth.parameters)
        _validate_namespace(spec.id, 'depth', spec.depth.parameters, _DEPTH_RESERVED)
    _FUSION[spec.id] = spec


def register_registration(spec: RegistrationAlgorithm) -> None:
    if not isinstance(spec, RegistrationAlgorithm):
        raise ValueError('Expected RegistrationAlgorithm')
    _identity(spec)
    if spec.id in _REGISTRATION:
        raise ValueError(f'Duplicate registration algorithm: {spec.id}')
    _validate_namespace(spec.id, 'registration', spec.parameters, _REGISTRATION_RESERVED)
    if not isinstance(spec.experimental, bool):
        raise ValueError('Registration experimental must be boolean')
    if not isinstance(spec.legacy, bool):
        raise ValueError('Registration legacy must be boolean')
    if not isinstance(spec.steps, tuple):
        raise ValueError('Registration steps must be a tuple')
    if spec.runner is not None:
        _path(spec.runner)
        if spec.steps:
            raise ValueError('Atomic registration cannot declare composite steps')
    elif spec.id != 'none' and not spec.steps:
        raise ValueError('Registration requires a runner or steps')
    if spec.id == 'none' and (spec.runner is not None or spec.steps or spec.parameters):
        raise ValueError('none must be an empty alignment')
    for step in spec.steps:
        get_registration(step)
    inherited = {p.key: p for p in registration_parameter_specs(spec.steps)}
    for parameter in spec.parameters:
        if parameter.key in inherited and inherited[parameter.key] != parameter:
            raise ValueError(f'Conflicting composite registration parameter: {parameter.key}')
    _REGISTRATION[spec.id] = spec


def fusion_algorithms() -> tuple[FusionAlgorithm, ...]:
    return tuple(_FUSION.values())


def default_base_frame(method: str, enabled: bool) -> str:
    """Return 'none' when disabled, otherwise the registered base-frame end ('first' or 'last')."""
    if not enabled:
        return 'none'
    spec = _FUSION.get(method)
    return spec.base_frame_side if spec is not None else 'last'


def live_preview_fusion_ids() -> tuple[str, ...]:
    """Return ordered fusion algorithm IDs that support live parameter preview."""
    return tuple(spec.id for spec in _FUSION.values() if spec.supports_live_preview)


def classical_opencl_fusion_ids() -> tuple[str, ...]:
    """Return ordered non-neural fusion algorithm IDs with OpenCL execution support."""
    return tuple(spec.id for spec in _FUSION.values() if not spec.neural and spec.opencl)


def device_epilogue_fusion_ids() -> tuple[str, ...]:
    """Return ordered fusion algorithm IDs supporting the device epilogue chain."""
    return tuple(spec.id for spec in _FUSION.values() if spec.device_epilogue)


def fusion_family_ids(family: str) -> frozenset[str]:
    """Return fusion algorithm IDs belonging to ``family``."""
    return frozenset(spec.id for spec in _FUSION.values() if spec.family == family)


def native_u16_fusion_ids() -> frozenset[str]:
    """Return fusion algorithm IDs supporting native uint16 input without pre-normalization."""
    return frozenset(spec.id for spec in _FUSION.values() if spec.native_u16)


def registration_algorithms() -> tuple[RegistrationAlgorithm, ...]:
    return tuple(_REGISTRATION.values())


def depth_algorithms() -> tuple[FusionAlgorithm, ...]:
    return tuple(spec for spec in _FUSION.values() if spec.depth is not None)


def get_fusion(id: str) -> FusionAlgorithm:
    try:
        return _FUSION[id]
    except (KeyError, TypeError):
        raise ValueError(f'Unknown fusion algorithm: {id!r}') from None


def get_fusion_or_none(id: object) -> FusionAlgorithm | None:
    return _FUSION.get(id) if isinstance(id, str) else None


def get_registration(id: str) -> RegistrationAlgorithm:
    try:
        return _REGISTRATION[id]
    except (KeyError, TypeError):
        raise ValueError(f'Unknown registration algorithm: {id!r}') from None


def _resolve(specs: tuple[ParameterSpec, ...], values: Mapping[str, object] | None) -> dict[str, object]:
    if values is not None and not isinstance(values, Mapping):
        raise ValueError('Algorithm parameters must be a mapping')
    values = {} if values is None else values
    unknown = set(values) - {spec.key for spec in specs}
    if unknown:
        raise ValueError(f'Unknown algorithm parameters: {", ".join(sorted(map(str, unknown)))}')
    return {spec.key: validate_parameter(spec, values.get(spec.key, spec.default)) for spec in specs}


def resolve_fusion_parameters(id: str, values: Mapping[str, object] | None = None, depth: bool = False) -> dict[str, object]:
    spec = get_fusion(id)
    if depth:
        if spec.depth is None:
            raise ValueError(f'Fusion algorithm has no depth measure: {id}')
        return _resolve(spec.depth.parameters, values)
    return _resolve(spec.parameters, values)


def depth_parameters(id: str, values: Mapping[str, object]) -> dict[str, object]:
    """The part of a method's fusion parameters that also decides its depth."""
    depth = get_fusion(id).depth
    keys = {spec.key for spec in depth.parameters} if depth is not None else set(values)
    return {key: value for key, value in values.items() if key in keys}


def stored_fusion_parameters(id: str, values: Mapping[str, object]) -> dict[str, object]:
    """Stored parameters, with settings that did not exist yet when they were stored turned off."""
    return {**_LATER_SETTINGS.get(id, {}), **values}


def migrate_openfocus_parameters(method: str, values: Mapping[str, object]) -> dict[str, object]:
    """Translate earlier parameter units at versioned persistence boundaries."""
    migrated: dict[str, object] = dict(values)
    if method not in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
        return migrated
    if 'kernel_size' in migrated:
        kernel = migrated.pop('kernel_size')
        if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 1 or kernel % 2 != 1:
            raise ValueError('invalid stored OpenFocus kernel_size')
        if method == 'openfocus_c':
            raise ValueError('kernel_size was not an OpenFocus C parameter')
        migrated.setdefault('radius', max(1, kernel // 2))
    old_key = 'depth_smoothing' if method == 'openfocus_b' else 'blend_smoothing'
    if old_key in migrated:
        value = migrated.pop(old_key)
        if not _finite_number(value) or not 0 <= cast(float, value) <= 8:
            raise ValueError('invalid stored OpenFocus smoothing')
        scale = .24 if method == 'openfocus_b' else .6 if method == 'openfocus_c' else 1.
        migrated.setdefault('smoothing', max(1., cast(float, value) / scale))
    if method == 'openfocus_b':
        migrated.setdefault('feather', 0)
    return migrated


def fusion_defaults(id: str, depth: bool = False) -> dict[str, object]:
    return resolve_fusion_parameters(id, depth=depth)


def alignment_steps(id_or_steps: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(id_or_steps, str):
        spec = get_registration(id_or_steps)
        if spec.runner is not None:
            return (spec.id,)
        return tuple(atom for step in spec.steps for atom in alignment_steps(step))
    if not isinstance(id_or_steps, (tuple, list)):
        raise ValueError('Alignment must be an algorithm id or ordered steps')
    return tuple(atom for step in id_or_steps for atom in alignment_steps(step))


def registration_parameter_specs(id: str | tuple[str, ...] | list[str]) -> tuple[ParameterSpec, ...]:
    specs: list[ParameterSpec] = []
    if isinstance(id, str):
        specs.extend(get_registration(id).parameters)
    for step in alignment_steps(id):
        for parameter in get_registration(step).parameters:
            existing = next((item for item in specs if item.key == parameter.key), None)
            if existing is not None and existing != parameter:
                raise ValueError(f'Conflicting composite registration parameter: {parameter.key}')
            if existing is None:
                specs.append(parameter)
    return tuple(specs)


def _normalize_registration_values(
    specs: tuple[ParameterSpec, ...],
    values: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    if values is None or not isinstance(values, Mapping):
        return values
    known = {spec.key for spec in specs}
    if ('max_shift_ratio' in values and 'max_shift_ratio' not in known
            and 'max_shift_x_ratio' in known and 'max_shift_y_ratio' in known):
        updated = dict(values)
        legacy = updated.pop('max_shift_ratio')
        updated.setdefault('max_shift_x_ratio', legacy)
        updated.setdefault('max_shift_y_ratio', legacy)
        return updated
    return values


def resolve_registration_parameters(
    id: str | tuple[str, ...] | list[str],
    values: Mapping[str, object] | None = None,
) -> dict[str, object]:
    specs = registration_parameter_specs(id)
    return _resolve(specs, _normalize_registration_values(specs, values))


def desktop_registration_parameters(
    method: str | tuple[str, ...] | list[str],
    values: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Resolve desktop job and cache parameters, including older saved settings."""
    specs = registration_parameter_specs(method)
    parameters = _resolve(specs, _normalize_registration_values(specs, values))
    if _ALIGN_FAILURE in specs and (values is None or 'failure_policy' not in values):
        parameters['failure_policy'] = 'fail'
    return parameters


def registration_defaults(id: str | tuple[str, ...] | list[str]) -> dict[str, object]:
    return resolve_registration_parameters(id)


_K_GUIDED = ParameterSpec('kernel_size', 'label_kernel_guided', 31, 1, 51, 2, odd=True)
_K_DCT = ParameterSpec('kernel_size', 'label_kernel_dct', 7, 1, 51, 2, odd=True)
_K_GFG = ParameterSpec('kernel_size', 'label_kernel_gfg', 7, 1, 51, 2, odd=True)
_R_OF = ParameterSpec('radius', 'label_of_radius', 8, 1, 50)
_S_A = ParameterSpec('smoothing', 'label_of_smoothing', 4., 1, 10, decimals=6, whole_level_editor=True, hint_key='label_of_smoothing_a_hint')
_S_B = ParameterSpec('smoothing', 'label_of_smoothing', 4., 1, 34, decimals=6, whole_level_editor=True)
_S_C = ParameterSpec('smoothing', 'label_of_smoothing', 4., 1, 14, decimals=6, whole_level_editor=True)
_FEATHER_B = ParameterSpec('feather', 'label_of_feather', 3, 0, 10)
_LATER_SETTINGS: dict[str, dict[str, object]] = {'openfocus_b': {'edge_detail': False}}
_EDGES_B = ParameterSpec('edge_detail', 'label_of_edge_detail', True, choices=(True, False), hint_key='of_edge_detail_hint')
_LEVELS = ParameterSpec('N', 'compare_levels', 4, 1, 6)
_MODE = ParameterSpec('mode', 'label_ai_mode', 'soft', choices=('soft', 'hard'), choice_labels=('radio_ai_soft', 'radio_ai_hard'))
_V3_SCALE = ParameterSpec('inference_scale', 'label_ai_inference_scale', 'single', choices=('single', 'dual'), hint_key='label_ai_inference_scale_hint', choice_labels=('ai_inference_scale_single', 'ai_inference_scale_dual'))
_SMOOTHING_AI = ParameterSpec('smoothing', 'label_ai_smoothing', 0.0, 0.0, 50.0, 0.5, 1, hint_key='label_ai_smoothing_hint')
_ADAPTER = 'core.algorithm_adapters:'
_ALIGN_FAILURE = ParameterSpec('failure_policy', 'label_align_failure_policy', 'continue', choices=('continue', 'fail'), choice_labels=('align_failure_continue', 'align_failure_fail'))
_ALIGN_SHIFT_X = ParameterSpec('max_shift_x_ratio', 'label_align_max_shift_x', 0.25, 0.0, 1.0, 0.01, 2, hint_key='align_max_shift_x_hint')
_ALIGN_SHIFT_Y = ParameterSpec('max_shift_y_ratio', 'label_align_max_shift_y', 0.25, 0.0, 1.0, 0.01, 2, hint_key='align_max_shift_y_hint')
_OPENFOCUS_SHIFT_X = ParameterSpec('max_shift_x_ratio', 'label_align_max_shift_x', 0.03, 0.0, 1.0, 0.01, 2, hint_key='align_max_shift_x_hint')
_OPENFOCUS_SHIFT_Y = ParameterSpec('max_shift_y_ratio', 'label_align_max_shift_y', 0.03, 0.0, 1.0, 0.01, 2, hint_key='align_max_shift_y_hint')
_ALIGN_MAX_ROT = ParameterSpec('max_rotation_deg', 'label_align_max_rotation', 15.0, 0.0, 180.0, 0.5, 1, hint_key='align_max_rotation_hint')
_ALIGN_MAX_SCALE = ParameterSpec('max_scale_change', 'label_align_max_scale_change', 0.15, 0.0, 1.0, 0.01, 2, hint_key='align_max_scale_change_hint')
_ALIGN_AUTO_CROP = ParameterSpec('auto_crop', 'label_align_auto_crop', True, choices=(True, False), hint_key='align_auto_crop_hint')
_ALIGN_INTERP = ParameterSpec('interpolation', 'label_align_interpolation', 'lanczos', choices=('lanczos', 'cubic', 'linear'), choice_labels=('align_interp_lanczos', 'align_interp_cubic', 'align_interp_linear'), hint_key='align_interp_hint')
_PERSPECTIVE_ALIGN_PARAMS = (_ALIGN_SHIFT_X, _ALIGN_SHIFT_Y, _ALIGN_MAX_ROT, _ALIGN_MAX_SCALE, _ALIGN_AUTO_CROP, _ALIGN_INTERP, _ALIGN_FAILURE)
_ECC_CONVERGENCE_PARAMS = (ParameterSpec('iterations', 'label_ecc_iterations', 50, 1, 1000), ParameterSpec('epsilon', 'label_ecc_epsilon', 1e-4, 1e-8, 1e-2, 1e-5, 8))
_FUSION_CLASS = 'core.multi_focus_fusion:MultiFocusFusion.'

FUSION_DEFAULT = 'openfocus_b'
CROP_ONLY_ALIGNMENT = 'center_crop'
ALIGN_CROP_ALIGNMENT = 'align_crop'
STACK_CROP_ALIGNMENTS = (CROP_ONLY_ALIGNMENT, ALIGN_CROP_ALIGNMENT)

register_fusion(FusionAlgorithm('stackmffv4', 'radio_stackmff_v4', 'StackMFF V4', 'StackMFFV4', _FUSION_CLASS + '_fuse_stackmffv4', (_MODE, _SMOOTHING_AI), DepthSpec(_ADAPTER + 'depth_stackmffv4', (_MODE, _SMOOTHING_AI), render_attached=True), hint_key='radio_stackmff_v4_hint', environment=_FUSION_CLASS + '_validate_ai_environment', neural=True, roi=_ADAPTER + 'roi_neural', promotes_color=True, tile_decider=_ADAPTER + 'stackmffv4_needs_tiles', tile_runner=_FUSION_CLASS + '_fuse_tiled_stackmffv4', depth_planner='core.depth_map:_plan_stackmffv4_depth', weights='weights/stackmff_v4_flash.onnx', category='ai', family='stackmff', streaming_sources=True, experimental=True, legacy=False, linear_neural=True))
register_fusion(FusionAlgorithm('stackmffv3', 'radio_stackmff', 'StackMFF V3', 'StackMFFV3', _FUSION_CLASS + '_fuse_stackmffv3', (_MODE, _V3_SCALE, _SMOOTHING_AI), DepthSpec(_ADAPTER + 'depth_neural', (_MODE, _V3_SCALE, _SMOOTHING_AI), render_attached=True), hint_key='radio_stackmff_hint', environment=_FUSION_CLASS + '_validate_ai_environment', neural=True, roi=_ADAPTER + 'roi_neural', promotes_color=True, tile_decider=_ADAPTER + 'attention_needs_tiles', tile_runner=_FUSION_CLASS + '_fuse_tiled_ai_batched', depth_planner='core.depth_map:_plan_neural_depth', weights='weights/stackmff_v3_final.onnx', category='ai', family='stackmff', streaming_sources=True, experimental=False, legacy=True))
register_fusion(FusionAlgorithm('stackmffv2', 'radio_stackmff_v2', 'StackMFF V2', 'StackMFFV2', _FUSION_CLASS + '_fuse_stackmffv2', (_SMOOTHING_AI,), DepthSpec(_ADAPTER + 'depth_stackmffv2', (_SMOOTHING_AI,), render_attached=True), hint_key='radio_stackmff_v2_hint', environment=_FUSION_CLASS + '_validate_ai_environment', neural=True, order_sensitive=True, promotes_color=True, tile_decider=_ADAPTER + 'stackmffv2_needs_tiles', depth_planner='core.depth_map:_plan_stackmffv2_depth', weights='weights/stackmff_v2_final.onnx', category='ai', family='stackmff', streaming_sources=True, experimental=False, legacy=True))
register_fusion(FusionAlgorithm('stackmff', 'radio_stackmff_v1', 'StackMFF', 'StackMFF', _FUSION_CLASS + '_fuse_stackmff', (), hint_key='radio_stackmff_v1_hint', environment=_FUSION_CLASS + '_validate_ai_environment', neural=True, promotes_color=True, tile_decider=_ADAPTER + 'attention_needs_tiles', tile_runner=_FUSION_CLASS + '_fuse_tiled_stackmff', weights='weights/stackmff_final.onnx', category='ai', family='stackmff', streaming_sources=True, experimental=False, legacy=True))
register_fusion(FusionAlgorithm('openfocus_a', 'radio_openfocus_a', 'OpenFocus A', 'OpenFocusA', _FUSION_CLASS + '_fuse_openfocus_a', (_R_OF, _S_A), hint_key='radio_openfocus_a_hint', sort_frames=True, environment=_FUSION_CLASS + '_validate_spatial_environment', resource_estimator=_ADAPTER + 'openfocus_a_resources', tile_decider=_ADAPTER + 'openfocus_a_needs_tiles', roi=_ADAPTER + 'roi_openfocus_a', category='spatial', family='openfocus', resize_interpolation='area', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, device_epilogue=True, base_frame_side='first', supports_live_preview=True, manual_tiling_supported=False))
register_fusion(FusionAlgorithm('openfocus_b', 'radio_openfocus_b', 'OpenFocus B', 'OpenFocusB', _FUSION_CLASS + '_fuse_openfocus_b', (_R_OF, _S_B, _FEATHER_B, _EDGES_B), DepthSpec(_ADAPTER + 'depth_openfocus_b', (_R_OF, _S_B, _FEATHER_B), render_attached=True, streaming_sources=True), hint_key='radio_openfocus_b_hint', sort_frames=True, environment=_FUSION_CLASS + '_validate_spatial_environment', resource_estimator=_ADAPTER + 'openfocus_b_resources', tile_decider=_ADAPTER + 'openfocus_b_needs_tiles', roi=_ADAPTER + 'roi_openfocus_b', category='spatial', family='openfocus', resize_interpolation='area', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, device_epilogue=True, base_frame_side='first', supports_live_preview=True, manual_tiling_supported=False, retains_native_preparation=True))
register_fusion(FusionAlgorithm('guided_filter', 'radio_guided_filter', 'Guided Filter', 'GuidedFilter', _FUSION_CLASS + '_fuse_guided_filter', (_K_GUIDED,), hint_key='radio_guided_filter_hint', environment=_FUSION_CLASS + '_validate_spatial_environment', resource_estimator=_ADAPTER + 'guided_resources', parallel_frames=True, roi=_ADAPTER + 'roi_guided', promotes_color=True, tile_decider=_ADAPTER + 'guided_needs_tiles', category='spatial', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, native_u16=True, tile_on_memory_pressure=True, supports_live_preview=True))
register_fusion(FusionAlgorithm('gfgfgf', 'radio_gfg', 'GFG-FGF', 'GFGFGF', _FUSION_CLASS + '_fuse_gfgfgf', (_K_GFG,), DepthSpec(_ADAPTER + 'depth_gfg', (_K_GFG,), streaming_sources=True), hint_key='radio_gfg_hint', environment=_FUSION_CLASS + '_validate_spatial_environment', resource_estimator=_ADAPTER + 'gfg_resources', parallel_frames=True, roi=_ADAPTER + 'roi_gfg', promotes_color=True, tile_decider=_ADAPTER + 'gfg_needs_tiles', category='spatial', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, native_u16=True, tile_on_memory_pressure=True, supports_live_preview=True))
register_fusion(FusionAlgorithm('openfocus_c', 'radio_openfocus_c', 'OpenFocus C', 'OpenFocusC', _FUSION_CLASS + '_fuse_openfocus_c', (_S_C,), DepthSpec(_ADAPTER + 'depth_openfocus_c', (_S_C,), render_attached=True, streaming_sources=True), hint_key='radio_openfocus_c_hint', sort_frames=True, environment=_FUSION_CLASS + '_validate_spatial_environment', resource_estimator=_ADAPTER + 'openfocus_c_resources', roi=_ADAPTER + 'roi_openfocus_c', category='transform', family='openfocus', resize_interpolation='area', external_tiling_default=False, external_tiling_supported=False, streaming_sources=True, experimental=False, opencl=True, device_epilogue=True, base_frame_side='first', supports_live_preview=True, manual_tiling_supported=False, depth_ready_label_key='depth_rendered_c_ready'))
register_fusion(FusionAlgorithm('dct', 'radio_dct', 'DCT', 'DCT', _FUSION_CLASS + '_fuse_dct', (_K_DCT,), DepthSpec(_ADAPTER + 'depth_dct', (_K_DCT,), streaming_sources=True), environment=_FUSION_CLASS + '_validate_dct_environment', resource_estimator=_ADAPTER + 'dct_resources', parallel_frames=True, hint_key='radio_dct_hint', roi=_ADAPTER + 'roi_dct', promotes_color=True, tile_decider=_ADAPTER + 'dct_needs_tiles', category='transform', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, native_u16=True, tile_on_memory_pressure=True, supports_live_preview=True, supports_resize=False))
register_fusion(FusionAlgorithm('dtcwt', 'radio_dtcwt', 'DTCWT', 'DTCWT', _FUSION_CLASS + '_fuse_dtcwt', (_LEVELS,), DepthSpec(_ADAPTER + 'depth_dtcwt', (_LEVELS,), streaming_sources=True), environment=_FUSION_CLASS + '_validate_transform_environment', hint_key='radio_dtcwt_hint', resource_estimator=_ADAPTER + 'dtcwt_resources', parallel_frames=True, ordered_plan=True, roi=_ADAPTER + 'roi_dtcwt', promotes_color=True, tile_decider=_ADAPTER + 'dtcwt_needs_tiles', category='transform', external_tiling_default=False, streaming_sources=True, experimental=False, opencl=True, native_u16=True, tile_on_memory_pressure=True, tile_threshold_configurable=False, supports_live_preview=True, optional_packages=(), unavailable_key='env_dtcwt_unavailable'))
register_registration(RegistrationAlgorithm('none', 'check_align_none', '', hint_key='check_align_none_hint', experimental=False))
register_registration(RegistrationAlgorithm('homography', 'check_align_homography', 'Homography', _ADAPTER + 'registration_homography', _PERSPECTIVE_ALIGN_PARAMS, hint_key='check_align_homography_hint', experimental=False, legacy=True))
register_registration(RegistrationAlgorithm('ecc', 'check_align_ecc', 'ECC', _ADAPTER + 'registration_ecc', _PERSPECTIVE_ALIGN_PARAMS + _ECC_CONVERGENCE_PARAMS, hint_key='check_align_ecc_hint', experimental=False))
register_registration(RegistrationAlgorithm('openfocus', 'check_align_of', 'OpenFocusAlign', _ADAPTER + 'registration_openfocus', (_OPENFOCUS_SHIFT_X, _OPENFOCUS_SHIFT_Y, ParameterSpec('rotation', 'label_align_rotation', 0., 0, 180, .1, 2, hint_key='align_rotation_hint'), ParameterSpec('magnification', 'label_align_magnification', 5., 0, 99, .1, 2, hint_key='align_magnification_hint'), _ALIGN_AUTO_CROP, _ALIGN_INTERP, _ALIGN_FAILURE, ParameterSpec('reference_frame', 'label_align_reference_frame', 1, 1, 1000000, hint_key='align_reference_frame_hint')), hint_key='check_align_of_hint', experimental=False))
register_registration(RegistrationAlgorithm('both', 'check_align_both', 'Homography_ECC', steps=('homography', 'ecc'), hint_key='check_align_both_hint', experimental=False, legacy=True))
