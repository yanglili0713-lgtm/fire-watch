from collections import Counter
import math


def clean(text):
    boxes, changes, classes = [], Counter(), set()
    for line in text.splitlines():
        if not line.strip():
            continue
        category, *coords = line.split()
        x, y, w, h = map(float, coords)
        if category not in ("0", "1") or not all(map(math.isfinite, (x,y,w,h))) or min(w,h) < 0:
            raise ValueError("invalid label")
        classes.add(int(category))
        if min(w,h) == 0:
            changes["zero_area"] += 1
            continue
        left, top, right, bottom = x-w/2, y-h/2, x+w/2, y+h/2
        if min(left, top) < 0 or max(right, bottom) > 1:
            changes["clipped"] += 1
            l, t, r, b = max(left,0), max(top,0), min(right,1), min(bottom,1)
            if r <= l or b <= t:
                raise ValueError("box outside image")
            x, y, w, h = (l+r)/2, (t+b)/2, r-l, b-t
        box = [int(category), x, y, w, h]
        if box in boxes:
            changes["duplicate_box"] += 1
        else:
            boxes.append(box)
    if classes != {b[0] for b in boxes}:
        raise ValueError("lost class")
    return boxes, changes
