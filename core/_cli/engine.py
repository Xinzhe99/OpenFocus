"""Process driver: logging scope, cancellation and the performance-profile wrapper."""
import sys
import time
from typing import List

from core.cli_i18n import selected_language
from core._cli.common import EXIT_ERROR, EXIT_OK, EXIT_USAGE, _machine_event, facade
from core._cli.parser import build_parser
from core._cli.runner import _cli_performance_report, _run_cli_parsed
from utils import performance_profile
from utils.logging_setup import get_logger, log_operation

_log = get_logger(__name__)


def _run_with_logging(argv: List[str]) -> int:
    with log_operation("cli", args=argv) as operation:
        state = None
        result = EXIT_ERROR
        try:
            args = build_parser(selected_language(argv)).parse_args(argv)
            state = args._machine_state = {
                'start_emitted': False, 'terminal_emitted': False, 'broken': False,
                'mode': 'batch' if args.output_dir is not None else 'single',
                'started_at': time.time(), 'total': 0, 'succeeded': 0,
                'failed': [], 'skipped_existing': [], 'cancelled': False,
            }
            directory = None
            if args.temp_dir is not None:
                from core.frame_storage import validate_storage_directory
                try:
                    directory = validate_storage_directory(args.temp_dir)
                except OSError as exc:
                    facade().print_error(args, f"--temp-dir is not a writable directory: {exc}")
                    return EXIT_USAGE
            try:
                from core import scratch_registry
                scratch_registry.sweep_in_background([directory] if directory else [])
            except Exception as exc:
                _log.warning('could not start scratch sweep: %s', exc)
            from core import frame_storage, resource_policy
            from core.precision import precision_environment, precision_mode
            with precision_environment(getattr(args, 'precision', None) or precision_mode()), resource_policy.heavy_job(), frame_storage.scratch_directory(separate=True, explicit_directory=directory):
                result = facade()._run_cli_admitted(args)
            if result == EXIT_ERROR:
                operation.fail()
            facade().log_action("cli.exit", exit_code=result)
            return result
        except KeyboardInterrupt:
            if state is not None:
                state['cancelled'] = True
            operation.cancel()
            facade()._say("interrupted", file=sys.stderr)
            return EXIT_ERROR
        finally:
            if state is not None and state['start_emitted']:
                done = {'event': 'done', 'ok': result == EXIT_OK and not state['cancelled'],
                        'mode': state['mode'], 'exit_code': result,
                        'duration_s': round(time.time() - state['started_at'], 1)}
                if state['mode'] == 'batch':
                    done.update({key: state[key] for key in
                                 ('total', 'succeeded', 'failed', 'skipped_existing')})
                elif 'outputs' in state:
                    done['outputs'] = state['outputs']
                if state['cancelled']:
                    done.update(cancelled=True, code='cancelled', exit_code=EXIT_ERROR)
                elif result == EXIT_USAGE:
                    done['code'] = 'usage_error'
                elif result == EXIT_ERROR:
                    done['code'] = 'processing_error'
                _machine_event(state, **done)


def _run_cli_admitted(args) -> int:
    if args.log_level is not None:
        from utils.logging_setup import session_log_path, set_log_level
        set_log_level(args.log_level)
        facade()._say(f"Log file: {session_log_path()}", file=sys.stderr)
    if args.profile_performance is None:
        return _run_cli_parsed(args)
    return _run_cli_profiled(args)


def _run_cli_profiled(args) -> int:
    """Run with an active profile; a profiling failure never changes the exit code."""
    profile = performance_profile.PerformanceProfile()
    args._performance_profile = profile
    profile.unmeasured('source decoding runs lazily inside registration/fusion for streaming '
                       'methods; see concurrent.source_decode (summed across threads)')
    profile.unmeasured('peak live scratch bytes')
    outcome = 'failed'
    try:
        with performance_profile.active(profile):
            result = _run_cli_parsed(args)
        outcome = 'completed' if result == EXIT_OK else 'failed'
    except KeyboardInterrupt:
        outcome = 'cancelled'
        raise
    finally:
        if getattr(args, '_performance_started', False):
            try:
                report = _cli_performance_report(args, profile, outcome)
                if outcome == 'cancelled':
                    report['outcome'] = outcome
                facade().log_action('render.performance', **performance_profile.compact(report))
                facade()._say(performance_profile.summary(report), file=sys.stderr)
                if isinstance(args.profile_performance, str):
                    facade()._replace_text_file(args.profile_performance,
                                       performance_profile.dumps(report) + '\n', ".openfocus_profile_")
            except Exception as exc:
                facade()._say(f"warning: --profile-performance: {exc}", file=sys.stderr)
    return result
