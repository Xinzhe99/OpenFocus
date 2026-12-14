"""Internal implementation modules of the headless command-line interface.

``core/cli.py`` is the public facade: it owns the console helpers, the machine
stream and every re-exported symbol. The modules here implement the parser,
argument validation, input resolution, loading, fusion, output planning and the
run driver. Internal callers resolve shared symbols through
``core._cli.common.facade`` so an override applied to ``core.cli`` -- by a
caller, a test or a monkeypatch -- reaches every module.
"""
