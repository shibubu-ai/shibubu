import math


def wilson(k, n, z=1.96):
    """95% Wilson 区間 (%)。n=0 は ("", "")。"""
    if not n:
        return ("", "")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * max(0, c - h), 1), round(100 * min(1, c + h), 1))
