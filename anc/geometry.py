def overlap(d, r, iou):
    x, y, u, v = d
    a, b, c, e = r
    inter = max(0, min(u, c) - max(x, a)) * max(0, min(v, e) - max(y, b))
    area = (u - x) * (v - y)
    denom = area + (c - a) * (e - b) - inter if iou else area
    return inter / denom if denom > 0 else 0


def can_reach_half(d, r):
    # Align centers to maximize intersection under translation alone.
    w, h = d[2] - d[0], d[3] - d[1]
    a, b = r[2] - r[0], r[3] - r[1]
    inter = min(w, a) * min(h, b)
    return 3 * inter >= w * h + a * b
