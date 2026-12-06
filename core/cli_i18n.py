"""Translate human-facing stack CLI output without the desktop locale manager."""

import argparse
import re
import sys

from constants import LANGUAGE_PACK_ORDER

LANGUAGE_OPTION = "--language"


def text(key, language, /, **fields):
    from core._cli_messages import MESSAGES

    messages = MESSAGES[key]
    template = messages.get(language, messages["en"])
    return template.format(**fields) if fields else template


class Message:
    """Keep the English diagnostic on exceptions, logs and machine streams."""

    def __init__(self, key, /, **fields):
        self.key = key
        self.fields = fields

    def render(self, language):
        return text(self.key, language, **{
            key: value.render(language) if isinstance(value, Message) else value
            for key, value in self.fields.items()
        })

    def __str__(self):
        return self.render("en")


def print_error(args, error, *, source=None):
    language = getattr(args, "language", "en")
    detail = error.args[0] if isinstance(error, Exception) and len(error.args) == 1 else error
    if isinstance(detail, Message):
        detail = detail.render(language)
    elif (language != "en" and isinstance(error, FileNotFoundError)
          and error.filename in args.input):
        # The summary safety check stats inputs before normal stack resolution.
        # Keep the OS error available to the log, summary and progress stream.
        detail = text("missing_input", language, path=error.filename)
    else:
        detail = str(error)
    prefix = text("error", language)
    if source is not None:
        detail = f"{source}: {detail}"
    print(f"{prefix} {detail}", file=sys.stderr)


def selected_language(argv):
    """Select a catalog before argparse can print help or errors.

    Leave malformed selectors to the full parser. Its existing unique-prefix
    rule also accepts --la through --languag (--l is ambiguous).
    """
    language = "en"
    for index, token in enumerate(argv):
        if token == "--":
            break
        if not token.startswith("--la"):
            continue
        option, separator, value = token.partition("=")
        if not LANGUAGE_OPTION.startswith(option):
            continue
        if not separator:
            value = argv[index + 1] if index + 1 < len(argv) else ""
        if value not in LANGUAGE_PACK_ORDER:
            return "en"
        language = value
    return language


# argparse formats these diagnostics before calling error(). Translate the
# surrounding text and keep the displayed flag names and values as supplied.
_ARGUMENT_ERRORS = (
    (r"the following arguments are required: (?P<flags>.+)", "required"),
    (r"unrecognized arguments: (?P<flags>.+)", "unknown"),
    (r"ambiguous option: (?P<flag>.+?) could match (?P<choices>.+)", "ambiguous"),
    (r"invalid choice: (?P<value>.+) \(choose from (?P<choices>.+)\)", "invalid_choice"),
    (r"invalid (?P<kind>int|float) value: (?P<value>.+)", "invalid_type"),
    (r"expected one argument", "expected_one"),
    (r"expected at least one argument", "expected_one_plus"),
    (r"ignored explicit argument (?P<value>.+)", "ignored_value"),
)


def _argument_error(message, language):
    if message.startswith("argument "):
        flag, separator, detail = message[len("argument "):].partition(": ")
        if separator:
            return text("argument", language, flag=flag, detail=_argument_error(detail, language))
    for pattern, key in _ARGUMENT_ERRORS:
        match = re.fullmatch(pattern, message, flags=re.DOTALL)
        if match:
            return text(key, language, **match.groupdict())
    return message


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog, language):
        super().__init__(prog)
        self.language = language

    def add_usage(self, usage, actions, groups, prefix=None):
        if self.language != "en" and prefix is None:
            prefix = text("usage", self.language) + " "
        super().add_usage(usage, actions, groups, prefix)


class CliArgumentParser(argparse.ArgumentParser):
    def __init__(self, language, **kwargs):
        self.language = language
        super().__init__(add_help=False, formatter_class=self._formatter, **kwargs)
        if language != "en":
            self._optionals.title = text("options", language)
        self.add_argument("-h", "--help", action="help", help=text("help", language))

    def _formatter(self, prog):
        return _HelpFormatter(prog, self.language)

    def error(self, message):
        if self.language == "en":
            super().error(message)
        self.print_usage(sys.stderr)
        prefix = text("error", self.language)
        detail = _argument_error(message, self.language)
        self.exit(2, f"{self.prog}: {prefix} {detail}\n")
