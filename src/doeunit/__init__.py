"""Unit tests for experimental designs, before the experiment starts."""

from .checks import (
    assert_connected,
    assert_detects,
    assert_error_df,
    assert_estimable,
    assert_full_rank,
    assert_not_aliased,
    assert_variances_estimable,
    assert_vif_below,
)
from .design import Design, DesignError, read_table
from .quantities import (
    Precision,
    alias_matrix,
    detectable,
    inflation,
    is_estimable,
    null_space,
    power,
    rank,
    relations,
)
from .spec import load, main, run

__all__ = [
    "Design",
    "DesignError",
    "Precision",
    "alias_matrix",
    "assert_connected",
    "assert_detects",
    "assert_error_df",
    "assert_estimable",
    "assert_full_rank",
    "assert_not_aliased",
    "assert_variances_estimable",
    "assert_vif_below",
    "detectable",
    "inflation",
    "is_estimable",
    "load",
    "main",
    "null_space",
    "power",
    "rank",
    "read_table",
    "relations",
    "run",
]
__version__ = "0.1.0"
