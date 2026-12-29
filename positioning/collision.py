def concurrent(a, b):
    return a.start_ms < b.end_ms and b.start_ms < a.end_ms


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def inside(box, w, h):
    return 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
