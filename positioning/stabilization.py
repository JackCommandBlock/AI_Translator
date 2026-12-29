from statistics import median


def _groups(ids, value, tolerance):
    """Limit total spread so a chain of small shifts cannot merge distant rows."""
    group = []
    for i in sorted(ids, key=value):
        if group and value(i) - value(group[0]) > tolerance:
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def rows(boxes, centers, x_tolerance, y_tolerance):
    """Share an anchor outside all source boxes, separately above and below."""
    stable = {i: {} for i in boxes}
    for edge in (1, 3):
        outer = min if edge == 1 else max
        for row in _groups(boxes, lambda i: boxes[i][edge], y_tolerance):
            for ids in _groups(row, centers.get, x_tolerance):
                x = median(centers[i] for i in ids)
                y = outer(boxes[i][edge] for i in ids)
                for i in ids:
                    stable[i][edge] = (x, y)
    return stable
