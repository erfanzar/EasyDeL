#!/usr/bin/env python3
"""Benchmark moe_row_gather_sum_packed across all available implementations."""

import os
import sys

sys.path.append(os.path.dirname(__file__))
from _op_benchmark_registry import run_benchmark

if __name__ == "__main__":
    raise SystemExit(run_benchmark("moe_row_gather_sum_packed"))
