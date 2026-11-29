"""Shared pytest configuration for the synthetic (D19) test suite.

Hypothesis keeps no example database, so a test run writes nothing inside
the repository (CI checks `git status --porcelain` afterwards).
"""

from hypothesis import HealthCheck, settings

settings.register_profile(
    "bowelnca",
    database=None,
    deadline=None,
    derandomize=True,
    max_examples=40,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("bowelnca")
