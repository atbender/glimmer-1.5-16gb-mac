def merge_ranges(ranges):
    """Combine overlapping or touching half-open intervals.

    Input is a list of integer tuples (start, end), including negative values.
    Return a new sorted list of disjoint tuples. Input order is arbitrary.
    Drop empty intervals. Raise ValueError if start exceeds end.
    Do not modify the input.
    """
    validated = []
    for a, b in ranges:
        if a > b:
            raise ValueError("start exceeds end")
        if a == b:
            continue
        validated.append((a, b))
    validated.sort()
    out = []
    for a, b in validated:
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out
