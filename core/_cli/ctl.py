"""`openfocus ctl`: command-line client for the GUI control channel."""
import json
import sys
from typing import List

from core._cli.common import EXIT_ERROR, EXIT_OK, EXIT_USAGE, facade


_CTL_BOOL = {"append", "linear_raw", "preview", "include", "cancel", "submit", "async", "force", "confirm"}


_CTL_INT = {"index", "depth", "steps", "x", "y", "to_x", "to_y", "delta", "roi_base_index"}


_CTL_FLOAT = {"scale"}


_CTL_JSON = {"value"}


_CTL_ARRAY = {"indices", "folders", "files", "modifiers"}


def _coerce_json(raw: str):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _extract_ctl_flags(argv: List[str]):
    flags = {"pretty": False, "launch": False, "wait": False, "timeout": 60.0}
    tokens = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("--pretty", "--launch", "--wait"):
            flags[token[2:]] = True
        elif token == "--json":
            pass
        elif token == "--timeout":
            if index + 1 >= len(argv):
                raise ValueError("--timeout requires seconds")
            flags["timeout"] = float(argv[index + 1])
            index += 1
        else:
            tokens.append(token)
        index += 1
    return flags, tokens


def _parse_json_array(raw: str, token: str):
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{token} requires a JSON array") from exc
    if not isinstance(value, list):
        raise ValueError(f"{token} requires a JSON array")
    return value


def _parse_ctl_args(tokens: List[str]) -> dict:
    args, files, parameters = {}, [], {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--args-json":
            if index + 1 >= len(tokens):
                raise ValueError("--args-json requires a JSON object")
            payload = json.loads(tokens[index + 1])
            if not isinstance(payload, dict):
                raise ValueError("--args-json must be a JSON object")
            args.update(payload)
        elif token == "--param":
            if index + 1 >= len(tokens) or "=" not in tokens[index + 1]:
                raise ValueError("--param expects KEY=VALUE")
            key, _, raw = tokens[index + 1].partition("=")
            parameters[key] = _coerce_json(raw)
        elif not token.startswith("--"):
            raise ValueError(f"Unexpected argument: {token}")
        else:
            name = token[2:].replace("-", "_")
            if name in _CTL_BOOL:
                args[name] = True
                index += 1
                continue
            if index + 1 >= len(tokens):
                raise ValueError(f"{token} requires a value")
            raw = tokens[index + 1]
            if name in _CTL_INT:
                args[name] = int(raw)
            elif name in _CTL_FLOAT:
                args[name] = float(raw)
            elif name in _CTL_JSON:
                args[name] = _coerce_json(raw)
            elif name in _CTL_ARRAY:
                args[name] = _parse_json_array(raw, token)
            elif name == "file":
                files.append(raw)
            else:
                args[name] = raw
        index += 2
    if files:
        args["files"] = files
    if parameters:
        args["parameters"] = parameters
    return args


def _wait_ctl_completion(command: str, response: dict, timeout: float) -> dict:
    from core.control.client import wait_for
    from core.control.protocol import ControlError

    result = response.get("result") or {}
    if command == "render.start":
        render_id = result.get("render_id")
        if not result.get("started") or render_id is None:
            raise ControlError("internal", "Render did not start with a render_id")

        def finished(value):
            if value.get("render_id") != render_id:
                return True
            return not value.get("busy") and value.get("state") in ("done", "error", "cancelled", "discarded", "idle")

        state = wait_for("render.state", finished, timeout=timeout)
        superseded = state.get("render_id") != render_id
        ok = not superseded and state.get("state") == "done"
        err_msg = ("Render was superseded by a newer render" if superseded
                   else state.get("error") or "The render did not finish (cancelled?)")
        payload_result = state
    elif command in ("stack.load", "project.open"):
        load_id = result.get("load_id")
        if load_id is None:
            raise ControlError("internal", "Load did not return a load_id")

        def loaded(value):
            load = value.get("load") or {}
            return load.get("id") == load_id and bool(load.get("finished"))

        frames = wait_for("stack.frames", loaded, timeout=timeout)
        error = (frames.get("load") or {}).get("error")
        ok = error is None and frames.get("count", 0) > 0
        err_msg = error or "The stack did not load"
        payload_result = frames
    else:
        return response
    reply = {"id": response.get("id", "0"), "ok": ok, "result": payload_result,
             "elapsed_ms": response.get("elapsed_ms", 0)}
    if not ok:
        reply["error"] = {"code": "internal", "message": err_msg}
    return reply


def _run_ctl(argv: List[str]) -> int:
    """Send one command to the running GUI and print its JSON response."""
    from core.control.client import launch_gui, request
    from core.control.protocol import ControlError, error_response

    try:
        flags, tokens = _extract_ctl_flags(argv)
    except (TypeError, ValueError) as exc:
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not tokens:
        facade()._say("usage: openfocus ctl <command> [--key value ...] [--args-json OBJECT] "
              "[--pretty] [--launch] [--wait] [--timeout N]", file=sys.stderr)
        return EXIT_USAGE
    command, rest = tokens[0], tokens[1:]
    try:
        if command == "raw":
            if len(rest) != 1:
                raise ValueError("raw expects one JSON request")
            payload = json.loads(rest[0])
            if not isinstance(payload, dict) or not isinstance(payload.get("cmd"), str):
                raise ValueError("raw JSON needs a cmd string")
            command, args = payload["cmd"], payload.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("raw args must be an object")
        else:
            args = _parse_ctl_args(rest)
    except (TypeError, ValueError) as exc:
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    def send():
        return request(command, args, timeout=flags["timeout"])

    try:
        response = send()
    except ControlError as error:
        if flags["launch"] and error.code == "not_running":
            try:
                launch_gui(timeout=45)
                response = send()
            except ControlError as launch_error:
                response = error_response("0", launch_error)
        else:
            response = error_response("0", error)
    if flags["wait"] and response.get("ok"):
        try:
            response = _wait_ctl_completion(command, response, flags["timeout"])
        except ControlError as error:
            response = error_response("0", error)
    facade()._say(json.dumps(response, ensure_ascii=False, indent=2 if flags["pretty"] else None))
    return EXIT_OK if response.get("ok") else EXIT_ERROR
