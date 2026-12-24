"""Normalised Gaussian basis functions in QVF real solid harmonic order."""

from collections import defaultdict
from functools import lru_cache
from math import factorial, pi, prod, sqrt


def primitive_norm(ell, exponent):
    return (2 * exponent / pi) ** 0.75 * sqrt((4 * exponent) ** ell / prod(range(1, 2 * ell, 2)))


def angular_terms(shell):
    return polynomials(int(shell.l), bool(shell.pure))


@lru_cache(maxsize=32)
def polynomials(ell, pure=True):
    """Use the associated Legendre recurrence without the Condon-Shortley phase."""
    if not pure:
        return tuple(
            ((1.0, i, j, ell - i - j),) for i in range(ell, -1, -1) for j in range(ell - i, -1, -1)
        )
    result = {}
    sector = {(0, 0, 0): 1 + 0j}
    for m in range(ell + 1):
        if m:
            # Multiply by (2m-1)(x+iy).
            following = defaultdict(complex)
            for (i, j, k), a in sector.items():
                following[i + 1, j, k] += (2 * m - 1) * a
                following[i, j + 1, k] += (2 * m - 1) * 1j * a
            sector = following
        previous, current = {}, sector
        for degree in range(m + 1, ell + 1):
            following = defaultdict(complex)
            for (i, j, k), a in current.items():
                following[i, j, k + 1] += (2 * degree - 1) * a / (degree - m)
            for (i, j, k), a in previous.items():
                for index in [(i + 2, j, k), (i, j + 2, k), (i, j, k + 2)]:
                    following[index] -= (degree + m - 1) * a / (degree - m)
            previous, current = current, following
        scale = sqrt((2 if m else 1) * factorial(ell - m) / factorial(ell + m))
        result[m] = tuple((a.real * scale, *idx) for idx, a in current.items() if a.real)
        if m:
            result[-m] = tuple((a.imag * scale, *idx) for idx, a in current.items() if a.imag)
    return tuple(result[m] for m in range(-ell, ell + 1))
