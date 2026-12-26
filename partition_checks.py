"""Exact tests of the finite sums in the proof for moving shifts.

The two expectations are determined in two ways. On diagrams we use
hook lengths and contents. In the group algebra we use cycle counts
and convolution, retaining all fixed points. No numerical packages.
"""
from fractions import Fraction as F
from itertools import permutations
from math import factorial, prod


def diagrams(n, top=None):
    if n == 0:
        yield ()
    else:
        for i in range(1, min(n, top or n)+1):
            for tail in diagrams(n-i, i):
                yield (i,) + tail


def evaluate(rows, z):
    c = []
    value = F(1)
    for i, size in enumerate(rows):
        for j in range(size):
            c.append(j-i)
            hook = size-j+sum(k > j for k in rows[i+1:])
            value *= (z+j-i)/hook
    return value, c


def cycles(perm):
    seen = set()
    k = 0
    for i in range(len(perm)):
        if i not in seen:
            k += 1
            while i not in seen:
                seen.add(i)
                i = perm[i]
    return k


def check(n, z):
    norm = prod(z*z+i for i in range(n))
    mass = first = second = F(0)
    for rows in diagrams(n):
        value, content = evaluate(rows, z)
        prob = value**2 * factorial(n)/norm
        mass += prob
        if n:
            first += prob*sum(content)/n**2
            second += prob*sum(i*i for i in content)/n**3
    assert mass == 1
    if n < 2:
        assert first == second == 0
        return

    def convolution(q):
        # q-cycle with n-q fixed points, where q is 2 or 3.
        result = F(0)
        for t in permutations(range(n)):
            # Compose pi^{-1} with t and use invariance under inversion.
            u = tuple((i-1) % q if i < q else i for i in t)
            result += z**(cycles(t)+cycles(u))
        return result/norm

    pairs = n*(n-1)//2
    triples = n*(n-1)*(n-2)//3
    assert first == pairs * convolution(2)/n**2
    # Sum_i J_i^2 consists of identity terms and all 3-cycles.
    assert second == (pairs + triples*(convolution(3) if n >= 3 else 0))/n**3


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active")
    for x in (F(-1, 7), F(-4, 5), F(3, 5)):
        for level in range(8):
            check(level, x)
    print("Partition sums: normalization and two content moments passed at 24 levels/parameters.")

