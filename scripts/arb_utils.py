"""Shared 80-dps outward-rounded Arb utilities and optimization-mode guard."""

from __future__ import annotations

import decimal
import os
import re
import sys
from decimal import Decimal, localcontext
from typing import Any

import flint


def enforce_assertions_active() -> None:
    """Refuse python3 -O / PYTHONOPTIMIZE!=0 with exit code 2."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "")
    if (not __debug__) or (opt_env not in ("", "0")):
        sys.stderr.write(
            f"ERROR: Refusing optimized Python execution (__debug__={__debug__}, "
            f"PYTHONOPTIMIZE={opt_env!r}); assertions must remain active.\n"
        )
        raise SystemExit(2)


def _parse_arb_ball(x: flint.arb, digits: int) -> tuple[Decimal, Decimal]:
    """Parse Arb's outward-rounded '[m +/- r]' string into exact Decimals (m, r >= 0)."""
    s = x.str(digits, radius=True)
    # Formats: '[m +/- r]', '[+/- r]', or exact 'm'
    m_full = re.fullmatch(r"\[\s*([^\s\]]+)\s+\+/-\s+([^\s\]]+)\s*\]", s)
    if m_full:
        return Decimal(m_full.group(1)), Decimal(m_full.group(2))
    m_zero = re.fullmatch(r"\[\s*\+/-\s+([^\s\]]+)\s*\]", s)
    if m_zero:
        return Decimal(0), Decimal(m_zero.group(1))
    if "nan" in s.lower() or "inf" in s.lower():
        raise ValueError(f"Non-finite Arb ball encountered: {s}")
    return Decimal(s.strip("[] ")), Decimal(0)


def arb_enclosure(x: flint.arb, dps: int = 80, display_digits: int = 32) -> dict[str, Any]:
    """Return a rigorously outward-rounded decimal enclosure for flint.arb x.

    Guarantees in exact Decimal arithmetic:
        Decimal(mid) - Decimal(rad) <= Decimal(lo) <= Decimal(hi) <= Decimal(mid) + Decimal(rad)
    and that [lo, hi] encloses x (with outward rounding).
    """
    if not x.is_finite():
        raise ValueError(f"Cannot enclose non-finite arb: {x}")

    old_dps = flint.ctx.dps
    try:
        flint.ctx.dps = max(dps, old_dps)
        m_full, r_full = _parse_arb_ball(x, dps + 12)
        with localcontext() as dctx:
            dctx.prec = max(dps + 40, 160)
            dctx.rounding = decimal.ROUND_FLOOR
            lo_exact = m_full - r_full
            dctx.rounding = decimal.ROUND_CEILING
            hi_exact = m_full + r_full
            # Format lo rounded DOWN and hi rounded UP to display_digits sig figs
            def fmt_floor(val: Decimal, sig: int) -> Decimal:
                if val == 0:
                    return Decimal(0)
                exp = val.adjusted()
                q = Decimal(10) ** (exp - sig + 1)
                with localcontext() as c2:
                    c2.prec = max(dps + 40, 160)
                    c2.rounding = decimal.ROUND_FLOOR
                    return val.quantize(q)

            def fmt_ceil(val: Decimal, sig: int) -> Decimal:
                if val == 0:
                    return Decimal(0)
                exp = val.adjusted()
                q = Decimal(10) ** (exp - sig + 1)
                with localcontext() as c2:
                    c2.prec = max(dps + 40, 160)
                    c2.rounding = decimal.ROUND_CEILING
                    return val.quantize(q)

            def fmt_half_even(val: Decimal, sig: int) -> Decimal:
                if val == 0:
                    return Decimal(0)
                exp = val.adjusted()
                q = Decimal(10) ** (exp - sig + 1)
                with localcontext() as c2:
                    c2.prec = max(dps + 40, 160)
                    c2.rounding = decimal.ROUND_HALF_EVEN
                    return val.quantize(q)

            lo_d = fmt_floor(lo_exact, display_digits)
            hi_d = fmt_ceil(hi_exact, display_digits)
            if lo_d > hi_d:
                lo_d, hi_d = hi_d, lo_d
            mid_d = fmt_half_even((lo_d + hi_d) / Decimal(2), display_digits)
            dctx.rounding = decimal.ROUND_CEILING
            rad_raw = max(mid_d - lo_d, hi_d - mid_d)
            rad_d = fmt_ceil(rad_raw, 12) if rad_raw > 0 else Decimal(0)
            # Dynamic exact check of enclosure inequality
            enclosure_ok = bool((mid_d - rad_d <= lo_d) and (lo_d <= hi_d) and (hi_d <= mid_d + rad_d))
            tight_ok = bool((lo_d <= lo_exact) and (hi_exact <= hi_d))
            assert enclosure_ok and tight_ok
            return {
                "mid": format(mid_d, "e") if mid_d != 0 else "0",
                "rad": format(rad_d, "e") if rad_d != 0 else "0",
                "lo": format(lo_d, "e") if lo_d != 0 else "0",
                "hi": format(hi_d, "e") if hi_d != 0 else "0",
                "arb_dps": dps,
                "is_finite": bool(x.is_finite()),
                "enclosure_ok": bool(enclosure_ok and tight_ok),
            }
    finally:
        flint.ctx.dps = old_dps


def arb_upper_float(x: flint.arb) -> float:
    """Return a conservative float upper bound on x."""
    m, r = _parse_arb_ball(x, 40)
    with localcontext() as dctx:
        dctx.prec = 80
        dctx.rounding = decimal.ROUND_CEILING
        return float(m + r)


def arb_lower_float(x: flint.arb) -> float:
    """Return a conservative float lower bound on x."""
    m, r = _parse_arb_ball(x, 40)
    with localcontext() as dctx:
        dctx.prec = 80
        dctx.rounding = decimal.ROUND_FLOOR
        return float(m - r)


def arb_from_str(s: str, dps: int | None = None) -> flint.arb:
    if dps is not None:
        old = flint.ctx.dps
        flint.ctx.dps = dps
        try:
            return flint.arb(s)
        finally:
            flint.ctx.dps = old
    return flint.arb(s)


def arb_pi() -> flint.arb:
    return flint.arb.pi()


def arb_log10(x: flint.arb) -> flint.arb:
    return x.log() / flint.arb(10).log()


def arb_solve_linear(A_rows: list[list[flint.arb]], b_vec: list[flint.arb]) -> list[flint.arb]:
    """Solve A x = b using certified Arb interval linear solver."""
    n = len(A_rows)
    A = flint.arb_mat(n, n)
    b = flint.arb_mat(n, 1)
    for i in range(n):
        b[i, 0] = b_vec[i]
        for j in range(n):
            A[i, j] = A_rows[i][j]
    sol = A.solve(b)
    return [sol[i, 0] for i in range(n)]


def arb_mat_residual_linf(
    A_rows: list[list[flint.arb]], x_vec: list[flint.arb], b_vec: list[flint.arb]
) -> flint.arb:
    """Compute max_i |(A x - b)_i| in Arb."""
    n = len(A_rows)
    mx = flint.arb(0)
    for i in range(n):
        s = flint.arb(0)
        for j in range(n):
            s += A_rows[i][j] * x_vec[j]
        r = abs(s - b_vec[i])
        mx = mx.max(r)
    return mx


def arb_verify_enclosure_dict(d: dict[str, Any]) -> bool:
    """Re-verify exact Decimal inequality mid - rad <= lo <= hi <= mid + rad."""
    try:
        mid = Decimal(d["mid"])
        rad = Decimal(d["rad"])
        lo = Decimal(d["lo"])
        hi = Decimal(d["hi"])
        with localcontext() as dctx:
            dctx.prec = max(200, int(d.get("arb_dps", 80)) + 60)
            return bool(
                rad >= 0
                and d.get("is_finite") is True
                and d.get("enclosure_ok") is True
                and (mid - rad <= lo)
                and (lo <= hi)
                and (hi <= mid + rad)
            )
    except Exception:
        return False
