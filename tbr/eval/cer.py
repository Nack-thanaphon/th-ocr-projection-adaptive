"""Character error rate with NFC normalisation."""
import unicodedata


def normalize(s: str) -> str:
    """NFC + drop all whitespace (Thai has no word spaces; Tesseract inserts some)."""
    return "".join(unicodedata.normalize("NFC", s).split())


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str, ref: str) -> float:
    h, r = normalize(hyp), normalize(ref)
    return levenshtein(h, r) / max(1, len(r))


def wer(hyp: str, ref: str) -> float:
    """Word error rate using whitespace-delimited tokens."""
    h = unicodedata.normalize("NFC", hyp).split()
    r = unicodedata.normalize("NFC", ref).split()
    return levenshtein(h, r) / max(1, len(r))
