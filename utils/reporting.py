"""Prepare and deliver consented, sanitized diagnostic reports."""
import sys

from constants import app_display_version


def build_channel():
    return "release" if getattr(sys, "frozen", False) else "development"


def __getattr__(name):
    if name == "ReportClient":
        from utils.report_client import ReportClient
        return ReportClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _report_client(location):
    factory = globals().get("ReportClient")
    if factory is None:
        from utils.report_client import ReportClient as factory
    return factory(location)


def report_metadata(bundle, *, source, locale, severity='error'):
    return {
        'fingerprint': bundle.fingerprint,
        'app_version': getattr(bundle, 'app_version', None) or app_display_version(),
        'platform': bundle.platform, 'severity': severity, 'source': source,
        'build_channel': getattr(bundle, 'build_channel', None) or build_channel(),
        'locale': 'zh' if locale == 'zh' else 'en', 'subject': bundle.subject,
        'summary': bundle.summary, 'log_excerpt': bundle.log_excerpt, 'occurred_at': bundle.occurred_at,
    }


def _account_owner(account):
    from utils.account_client import AccountClient
    client = account if account is not None else AccountClient()
    user = client.current_user()
    return client, (user.get('id') if isinstance(user, dict) else None)


def send_bundle(bundle, *, source, locale, account=None, severity='error', require_account=False,
                permission=None, cancel=None, deadline=None):
    """Send from a background worker, retaining account scope if offline."""
    from utils.app_paths import user_data_dir
    from utils.report_client import ReportError
    reports = _report_client(user_data_dir() / 'reports')
    client, owner_id = _account_owner(account)
    if (require_account and (not client.is_signed_in() or not owner_id)) or (
            client.is_signed_in() and (not isinstance(owner_id, str) or not owner_id)):
        raise ReportError('Account identity unavailable')
    if source == 'auto' and build_channel() == 'development':
        return None
    metadata = report_metadata(bundle, source=source, locale=locale, severity=severity)
    kwargs = dict(permission=permission, cancel=cancel, deadline=deadline)
    if owner_id:
        kwargs.update(owner_id=owner_id, token_resolver=lambda: client.token(expected_owner=owner_id))
    return reports.enqueue_and_submit(metadata, bundle.data, **kwargs)


def retry_reports(account=None, *, include_auto=False, account_only_auto=False,
                  permission=None, cancel=None, deadline=None):
    """Retry queued reports only under their original account or anonymously."""
    from utils.account_client import AccountError
    from utils.app_paths import user_data_dir
    reports = _report_client(user_data_dir() / 'reports')
    client, owner_id = _account_owner(account)
    token = None
    if owner_id:
        try:
            token = client.token(expected_owner=owner_id)
        except AccountError:
            pass
    return reports.retry_pending(
        token, owner_id=owner_id if token else None, include_auto=include_auto,
        include_anonymous_auto=not account_only_auto,
        include_sign_in=include_auto and (not account_only_auto or bool(token)),
        permission=permission, cancel=cancel, deadline=deadline)
