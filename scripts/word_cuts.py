"""Word breaks for a line that fit both the gaps and the words' expected widths.

The default in segment.py / segment_align.py takes the n-1 widest gaps as word spaces. In a pied
setting (Van Dijck Robyn Curcyf: roman sorts mixed into italic, wide gaps inside words, specks
before a line) a gap inside a word can be wider than a real space, and every later word then
takes its neighbour's label. With --width_cuts (config "width_cuts": true) the breaks are chosen
by dynamic programming: each word's span should match its expected width (from its letters,
scaled to the line), and wide gaps are rewarded as breaks.
"""
import numpy as np

# rough advance of a letter in x-heights, for words with no templates (round 0)
NARROW = set("iljtfſr.,;:'!|-")
WIDE = set("mwMWæœÆŒ")


def letter_w(ch, T=None, hmed=1.0):
    if T is not None and ch in T:
        return T[ch]["inkw"] / hmed
    if ch.startswith("LIG:"):
        return 0.85 * sum(letter_w(c, T, hmed) for c in ch[4:])
    if len(ch) > 1:            # a ligature sort: its letters side by side, overlapping a little
        return 0.85 * sum(letter_w(c, T, hmed) for c in ch)
    if ch in NARROW:
        return 0.35
    if ch in WIDE:
        return 1.05
    return 0.85 if ch.isupper() else 0.6


def word_w(names, T=None, hmed=1.0):
    return sum(letter_w(n, T, hmed) for n in names) + 0.08 * (len(names) - 1)


def cut(groups, exp, hmed, beta=4.0):
    """groups: [(x0, x1)] left to right; exp: expected width per word (any unit).
    Returns sorted gap indices k (break between groups k and k+1), len(exp)-1 of them."""
    n, m = len(groups), len(exp)
    if m <= 1 or n <= m:
        gaps = [groups[k + 1][0] - groups[k][1] for k in range(n - 1)]
        return sorted(sorted(range(len(gaps)), key=lambda k: -gaps[k])[:max(0, m - 1)])
    x0 = np.array([g[0] for g in groups], float); x1 = np.array([g[1] for g in groups], float)
    gap = np.r_[x0[1:] - x1[:-1], 0.0]
    sp = float(np.median(sorted(gap[:-1])[-(m - 1):]))          # a typical word space
    s = max(1e-6, (x1[-1] - x0[0] - (m - 1) * sp)) / sum(exp)   # expected width -> px
    INF = 1e18
    f = np.full((m, n), INF); back = np.zeros((m, n), int)
    def wcost(k, i, j):          # word k spans groups i..j
        e = s * exp[k]; tol = 0.2 * e + 0.4 * hmed
        return ((x1[j] - x0[i]) - e) ** 2 / tol ** 2
    for j in range(n - m + 1):
        f[0, j] = wcost(0, 0, j)
    for k in range(1, m):
        for j in range(k, n - (m - 1 - k)):
            best, bi = INF, -1
            for i in range(k - 1, j):            # previous word ends at group i
                if f[k - 1, i] >= INF:
                    continue
                c = f[k - 1, i] - beta * min(gap[i] / hmed, 1.5) + wcost(k, i + 1, j)
                if c < best:
                    best, bi = c, i
            f[k, j], back[k, j] = best, bi
    cuts, j = [], n - 1
    for k in range(m - 1, 0, -1):
        i = back[k, j]; cuts.append(i); j = i
    return sorted(cuts)
