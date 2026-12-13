# Optional hot path. Compile without -mavx / /arch:AVX.
# The Intel Celeron N4020 has SSE4.2 and does not have AVX.

def normalize_space(object text):
    """Collapse whitespace and drop NUL bytes. Case is preserved."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    cdef list kept = []
    cdef int started = 0
    cdef int gap = 0
    cdef str ch
    for ch in text:
        if ch == "\x00" or ch.isspace():
            if started:
                gap = 1
            continue
        if gap:
            kept.append(" ")
            gap = 0
        kept.append(ch)
        started = 1
    return "".join(kept)


def clean_text(object text):
    return normalize_space(text).lower()


cdef int _ascii_alnum(str ch):
    return (ch >= "0" and ch <= "9") or (ch >= "a" and ch <= "z")


cdef int _ascii_alpha(str ch):
    return ch >= "a" and ch <= "z"


def tokenize(object text):
    """Match the pure-Python token pattern on cleaned text."""
    cdef str cleaned = clean_text(text)
    cdef list tokens = []
    cdef list buf = []
    cdef int i = 0
    cdef int n = len(cleaned)
    cdef str ch
    while i < n:
        ch = cleaned[i]
        if _ascii_alnum(ch):
            buf.append(ch)
            i += 1
            continue
        if ch == "'" and buf and i + 1 < n and _ascii_alpha(cleaned[i + 1]):
            buf.append("'")
            i += 1
            while i < n and _ascii_alpha(cleaned[i]):
                buf.append(cleaned[i])
                i += 1
            tokens.append("".join(buf))
            buf = []
            continue
        if buf:
            tokens.append("".join(buf))
            buf = []
        i += 1
    if buf:
        tokens.append("".join(buf))
    return tokens


def cosine(object left, object right):
    cdef int n = len(left)
    cdef int m = len(right)
    if n != m:
        raise ValueError(f"length mismatch: {n} and {m}")
    cdef double dot = 0.0
    cdef double left_norm = 0.0
    cdef double right_norm = 0.0
    cdef double x
    cdef double y
    cdef int i
    for i in range(n):
        x = float(left[i])
        y = float(right[i])
        dot += x * y
        left_norm += x * x
        right_norm += y * y
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / ((left_norm * right_norm) ** 0.5)


def bm25_term(double tf, double idf, double doc_len, double avg_len, double k1, double b):
    """One BM25 term. Same formula as the pure-Python fallback."""
    cdef double average = avg_len if avg_len > 0.0 else 1.0
    cdef double denom = tf + k1 * (1.0 - b + b * doc_len / average)
    if denom == 0.0:
        return 0.0
    return idf * (tf * (k1 + 1.0)) / denom
