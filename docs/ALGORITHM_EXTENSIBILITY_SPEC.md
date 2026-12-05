# Algorithm Extensibility

OpenFocus registers all fusion and registration algorithms via explicit, stdlib-only metadata descriptors (`FusionAlgorithm`, `RegistrationAlgorithm`, `ParameterSpec`, `DepthSpec`) in [`core/algorithms.py`](../core/algorithms.py) using lazy `module:callable` entrypoints.

For contributor instructions covering descriptor registration, numerical/streaming contracts, 12-language localization (`OF-I18N-001`), entrypoint validation (`OF-ALGO-001`), packaging hooks, and testing, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).
