# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Regenerate the mtp_592 shared SwiGLU activation coefficients."""

import math
import struct
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import linprog


def _interpolate(function: Callable[[float], float], left: float, width: float, count: int) -> list[float]:
    """Return monomial coefficients for interpolation at Chebyshev roots."""
    nodes = [left + width * (1 + math.cos(math.pi * (i + 0.5) / count)) / 2 for i in range(count)]
    result = [0.0] * count
    for i, x in enumerate(nodes):
        basis = [function(x)]
        for j, y in enumerate(nodes):
            if i == j:
                continue
            terms = [0.0] * (len(basis) + 1)
            for k, value in enumerate(basis):
                terms[k] -= value * y / (x - y)
                terms[k + 1] += value / (x - y)
            basis = terms
        result = [a + b for a, b in zip(result, basis)]
    return result


def _float_literal(x: float) -> str:
    rounded = struct.unpack("f", struct.pack("f", x))[0]
    literal = format(rounded, ".9g")
    if "." not in literal and "e" not in literal:
        literal += ".0"
    return literal + "f"


def _table(name: str, rows: list[list[float]], slope: int) -> str:
    # active.nram expects all slopes followed by all intercepts.
    data = [row[k] for k in (slope, slope - 1) for row in rows]
    lines = [", ".join(map(_float_literal, data[i : i + 4])) for i in range(0, 128, 4)]
    initializer = ",\n    ".join(lines)
    return f"__nram__ float {name}[128] = {{\n    {initializer}}};\n"


def _silu_tables() -> tuple[list[list[float]], list[list[float]]]:
    """Fit SiLU as (a*x+b)*x*x + (c*x+d) on the two hardware grids.

    Adjacent quarter-unit bins share a half-unit affine term. The outer
    quarter-grid bins saturate, leaving just the linear term in the tails.
    Weight the fit for scale accuracy above |SiLU|=0.2. Below it the INT8
    code permits a larger absolute error. The device refines small rows.
    The offline generator uses SciPy's HiGHS linear-program solver.
    """
    high = np.zeros((64, 2))
    low = np.zeros((64, 2))
    low[-1, 0] = 1.0
    for coarse in range(1, 63):
        left = (coarse - 32) * 0.5
        x = np.linspace(left, left + 0.5, 2049, endpoint=False)
        offset = x - left
        fine_index = np.clip(np.floor(x * 4) + 32, 0, 63).astype(int)
        target = x / (1.0 + np.exp(-x))
        bins = [i for i in np.unique(fine_index) if 0 < i < 63]
        columns = [offset, np.ones_like(x)]
        for i in bins:
            square = (fine_index == i) * x * x
            columns.extend([offset * square, square])
        basis = np.array(columns).T
        weights = 1.0 / np.where(np.abs(target) >= 0.2, np.abs(target) + 0.04, 150.0)
        norm = np.maximum(np.abs(basis).max(axis=0), 1e-14)
        a = basis / norm * weights[:, None]
        b = target * weights
        ones = np.ones(len(x))
        fit = linprog(
            [0] * len(columns) + [1],
            A_ub=np.r_[np.c_[a, -ones], np.c_[-a, -ones]],
            b_ub=np.r_[b, -b],
            bounds=[(None, None)] * (len(columns) + 1),
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        if not fit.success:
            raise ValueError(fit.message)
        coef = fit.x[:-1] / norm
        low[coarse] = coef[0], coef[1] - coef[0] * left
        for j, i in enumerate(bins):
            k = 2 + 2 * j
            high[i] = coef[k], coef[k + 1] - coef[k] * left
    # _table serializes each (intercept, slope) pair as slopes then intercepts.
    return high[:, ::-1].tolist(), low[:, ::-1].tolist()


def main() -> None:
    high, low = _silu_tables()
    log_sigmoid = [[0.0] * 2 for _ in range(64)]
    # log2(sigmoid(x)) approaches x/log(2) on the left and zero on the right.
    log_sigmoid[0][1] = 1.0 / math.log(2.0)
    for i in range(1, 63):
        log_sigmoid[i] = _interpolate(
            lambda x: -math.log1p(math.exp(-x)) / math.log(2.0),
            (i - 32) * 0.25,
            0.25,
            2,
        )
    root = Path(__file__).resolve().parent
    license_header = (root / "launcher.h").read_text().split("#pragma once")[0]
    contents = [
        license_header,
        "#pragma once\n\nnamespace {\n",
        "// Generated by generate_activation_tables.py.\n// clang-format off\n",
        _table("silu_high_coefficients", high, 1),
        _table("silu_low_coefficients", low, 1),
        _table("log_sigmoid_coefficients", log_sigmoid, 1),
        "// Grid exponent fields for quarter-unit and half-unit bins.\n",
        "__nram__ uint32_t quarter_grid[16] = {129u << 16};\n",
        "__nram__ uint32_t half_grid[16] = {130u << 16};\n",
        "// clang-format on\n}  // namespace\n",
    ]
    (root / "activation_tables.h").write_text("".join(contents))


if __name__ == "__main__":
    main()
