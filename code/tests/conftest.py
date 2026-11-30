"""Test configuration: load the TensorFlow-backed modules before any test module is collected.

``tost_from_paired_folds`` replaces ``code.models`` with a TensorFlow-free stub
when it is imported. Modules that import names from ``code.models`` after that
point would get the stub, so the order in which pytest collects the test files
would decide whether they import. Importing them here, first, makes the order
irrelevant. Without TensorFlow the import fails and the tests that need these
modules fail at collection, as they would anyway.
"""
try:
    import code.models  # noqa: F401
    import code.leakage_arms  # noqa: F401
    import code.run_main_experiment  # noqa: F401
    import code.run_diagnostics  # noqa: F401
except ImportError:
    pass
