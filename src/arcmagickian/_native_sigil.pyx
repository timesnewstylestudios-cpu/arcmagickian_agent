# Optional Sigil hot path. Compile without -mavx / /arch:AVX.
# The Intel Celeron N4020 has SSE4.2 and does not have AVX.

def unify_keys(object pattern, object value):
    """Unify flattened Sigil keys. Returns a dict of bindings or None."""
    if not isinstance(pattern, list) or not isinstance(value, list):
        raise TypeError("pattern and value must be lists")
    bindings = {}
    if not _match(pattern, 0, len(pattern), value, 0, len(value), bindings):
        return None
    return bindings


cdef int _match(list pattern, int pi, int pend, list value, int vi, int vend, dict bindings):
    cdef str token
    cdef str name
    cdef str bound
    cdef str previous
    cdef int width
    cdef int p_width
    cdef int v_width
    while pi < pend and vi < vend:
        token = pattern[pi]
        if token.startswith("v:"):
            name = token[2:]
            width = _width(value, vi, vend)
            if width <= 0:
                return 0
            bound = "\x1f".join(value[vi:vi + width])
            previous = bindings.get(name)
            if previous is not None and previous != bound:
                return 0
            bindings[name] = bound
            pi += 1
            vi += width
            continue
        if token == "(":
            if value[vi] != "(":
                return 0
            p_width = _width(pattern, pi, pend)
            v_width = _width(value, vi, vend)
            if p_width <= 0 or v_width <= 0:
                return 0
            if not _match(pattern, pi + 1, pi + p_width - 1, value, vi + 1, vi + v_width - 1, bindings):
                return 0
            pi += p_width
            vi += v_width
            continue
        if token != value[vi]:
            return 0
        pi += 1
        vi += 1
    return 1 if pi == pend and vi == vend else 0


cdef int _width(list keys, int index, int end):
    cdef int depth
    cdef int cursor
    cdef str token
    if index >= end:
        return 0
    token = keys[index]
    if token != "(":
        return 1
    depth = 0
    cursor = index
    while cursor < end:
        token = keys[cursor]
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                return cursor - index + 1
        cursor += 1
    return 0
