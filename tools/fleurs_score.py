"""Explicit normalization for the bilingual diagnostic subset."""
import unicodedata


def units(s, lang):
    s = unicodedata.normalize("NFKC", s).casefold()
    return list(filter(str.isalnum, s)) if lang == "zh" else "".join(
        ch if ch.isalnum() or ch.isspace() else "" for ch in s).split()


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
        prev = row
    return prev[-1]
