"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and classifies its underlying trend, estimating the
start of any lasting or temporary change.

Labels:
  sustained_rise   baseline keeps rising through the end
  step_stable      baseline moves to a persistent higher plateau
  spike_recovery   a genuine multi-reading elevation that recovers
  no_change        baseline essentially unchanged
  insufficient_data  too few active readings, too short a span, or a
                   clear departure only at the very end with too little
                   tail to confirm it

Method, in brief: inactive (floor) readings are separated from active ones
by the largest ratio gap in the sorted amplitudes, guarded by temporal
structure; isolated inactive readings inside active runs are bridged as
glitches. A robust baseline and noise scale come from the early active
readings. A rolling-median spike scan finds transient elevations with
recovery; a cumulative-sum split finds lasting level shifts; the onset is
refined by walking back from the split to the last at-baseline reading.
Confirmed changes need enough readings on both sides of the onset.

Python 3.13, standard library only. Deterministic: no randomness, no
wall-clock or dict-order dependence.
"""

import json
import os


# --------------------------------------------------------------------------
# Robust statistics
# --------------------------------------------------------------------------

def median(xs):
    """Median of a non-empty sequence."""
    a = sorted(xs)
    n = len(a)
    mid = n // 2
    if n % 2:
        return a[mid]
    return (a[mid - 1] + a[mid]) / 2.0


def mad(xs, med):
    """Median absolute deviation from `med`; never zero."""
    return median([abs(x - med) for x in xs]) or 1e-9


def rolling_median(xs, width):
    """Centred rolling median with a window of `width` (odd)."""
    half = width // 2
    m = len(xs)
    out = []
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


# --------------------------------------------------------------------------
# Active / inactive segmentation
# --------------------------------------------------------------------------

def _guard(t, v, cand):
    """Is `cand` a plausible inactive/active split?

    The high side must have at least 5 readings and the low side at
    least 2. The split is accepted when low readings sit well below the
    high readings inside the high side's time span (a genuine inactive
    floor during active operation), or when the two sides occupy
    disjoint time ranges with a short high span or a large level gap.
    """
    n = len(t)
    hi_idx = [i for i in range(n) if v[i] > cand]
    lo_idx = [i for i in range(n) if v[i] <= cand]
    if len(hi_idx) < 5 or len(lo_idx) < 2:
        return False
    t_lo = [t[i] for i in lo_idx]
    t_hi = [t[i] for i in hi_idx]
    t_hi_lo, t_hi_hi = min(t_hi), max(t_hi)
    inside_idx = sorted(i for i in lo_idx
                        if v[i] <= cand * 0.7
                        and t_hi_lo <= t[i] <= t_hi_hi)
    best_run = run = 0
    prev = -10
    for i in inside_idx:
        run = run + 1 if i == prev + 1 else 1
        best_run = max(best_run, run)
        prev = i
    one_side = max(t_lo) < min(t_hi) or min(t_lo) > max(t_hi)
    u_span = max(t_hi) - min(t_hi) if len(t_hi) > 1 else 0.0
    med_lo = median([v[i] for i in lo_idx])
    med_hi = median([v[i] for i in hi_idx])
    # Longest run of low readings anywhere (not just inside the high
    # side's span): inactive floor readings also bookend a series,
    # sitting entirely before the first active reading and/or after
    # the last one, where the inside-span run is empty.
    run_any = run = 0
    prev = -10
    for i in lo_idx:
        run = run + 1 if i == prev + 1 else 1
        run_any = max(run_any, run)
        prev = i
    return (best_run >= 3 and med_lo < 0.35 * med_hi) or \
        (one_side and u_span < 14.0) or \
        (one_side and med_lo < 0.20 * med_hi) or \
        (run_any >= 3 and med_lo < 0.20 * med_hi)


def find_active_threshold(t, v):
    """Threshold separating inactive floor readings from active ones.

    Tries the largest ratio gap below the overall median first; if that
    fails, tries the largest gaps below the 97th percentile, requiring a
    small high side (5..14 readings) dwarfed by the low side.
    Returns None when no split is plausible (everything is active).
    """
    vs = sorted(v)
    n = len(vs)
    if n < 4:
        return None
    med_all = median(v)
    # Largest ratio gap below the median.
    best_r, best_i = 1.0, -1
    for i in range(n - 1):
        if 0 < vs[i] < med_all:
            r = vs[i + 1] / vs[i]
            if r > best_r:
                best_r, best_i = r, i
    if best_r > 1.4:
        cand = (vs[best_i] * vs[best_i + 1]) ** 0.5
        if _guard(t, v, cand):
            return cand
    # Fall back to the largest gaps below the 97th percentile.
    p97 = vs[min(n - 1, int(0.97 * n))]
    gaps = []
    for i in range(n - 1):
        if 0 < vs[i] < p97:
            gaps.append((vs[i + 1] / vs[i], i))
    gaps.sort(reverse=True)
    tried = 0
    for r, i in gaps:
        if r <= 1.4 or tried >= 40:
            break
        tried += 1
        cand = (vs[i] * vs[i + 1]) ** 0.5
        hi_idx = [j for j in range(n) if v[j] > cand]
        lo_idx = [j for j in range(n) if v[j] <= cand]
        if not (5 <= len(hi_idx) < 15 and len(lo_idx) > 3 * len(hi_idx)):
            continue
        t_lo = [t[j] for j in lo_idx]
        t_hi = [t[j] for j in hi_idx]
        t_hi_lo, t_hi_hi = min(t_hi), max(t_hi)
        inside_idx = sorted(j for j in lo_idx
                            if v[j] <= cand * 0.7
                            and t_hi_lo <= t[j] <= t_hi_hi)
        best_run = run = 0
        prev = -10
        for j in inside_idx:
            run = run + 1 if j == prev + 1 else 1
            best_run = max(best_run, run)
            prev = j
        one_side = max(t_lo) < min(t_hi) or min(t_lo) > max(t_hi)
        med_lo = median([v[j] for j in lo_idx])
        med_hi = median([v[j] for j in hi_idx])
        if (best_run >= 5 and med_lo < 0.35 * med_hi) or \
                (one_side and med_lo < 0.35 * med_hi):
            return cand
    return None


def active_indices(t, v):
    """Indices of active readings, plus the glitch-bridged count set.

    Returns (active, counted): `active` is used for all level work;
    `counted` additionally bridges isolated inactive readings that sit
    between two active readings on both sides (sensor glitches during
    active periods). Rules A/B are judged on `counted`.
    """
    n = len(t)
    thr = find_active_threshold(t, v)
    if thr is None:
        active = [True] * n
    else:
        active = [x > thr for x in v]
    counted = list(active)
    for i in range(n):
        if not active[i]:
            lo_ok = i >= 2 and active[i - 1] and active[i - 2]
            hi_ok = i + 2 < n and active[i + 1] and active[i + 2]
            if lo_ok and hi_ok:
                counted[i] = True
    return [i for i, a in enumerate(active) if a], \
        [i for i, c in enumerate(counted) if c]


# --------------------------------------------------------------------------
# Baseline and noise scale
# --------------------------------------------------------------------------

def estimate_baseline(va):
    """Robust baseline from the early active readings."""
    m = len(va)
    early_v = va[:max(3, m // 5)]
    if len(early_v) >= 8:
        # Drop the lowest quartile: floor readings and dips drag the
        # baseline down, the upper bulk is the operating level.
        early_v = sorted(early_v)[len(early_v) // 4:]
    b0 = median(early_v)
    core = [x for x in early_v if 0.85 * b0 <= x <= 1.18 * b0]
    base = median(core) if len(core) >= 3 else b0
    if base <= 0:
        base = median(va) or 1.0
    return base


def estimate_noise(s, base):
    """Robust noise scale of the smoothed series around its early level."""
    m = len(s)
    early = s[:max(3, m // 5)]
    s0 = median(early)
    score = [x for x in early if 0.85 * s0 <= x <= 1.18 * s0]
    if len(score) >= 3:
        return mad(score, median(score))
    return mad(early, s0)


# --------------------------------------------------------------------------
# Confirmation and onset refinement
# --------------------------------------------------------------------------

def confirm_status(ta, onset):
    """(pre_ok, post_ok) for a change at `onset`.

    A confirmed change needs at least 6 readings strictly before onset
    spanning >= 10 days, and at least 7 at/after onset spanning
    >= 14 days. The two sides are reported separately: a detection
    that fails only on the pre side cannot be a true change (the task
    guarantees true changes meet the pre side), so it is noise and the
    series falls through to no_change; a detection that fails only on
    the post side is a departure at the very end that cannot be
    confirmed, i.e. insufficient_data.
    """
    pre = [x for x in ta if x < onset]
    post = [x for x in ta if x >= onset]
    pre_ok = len(pre) >= 6 and len(pre) >= 2 \
        and pre[-1] - pre[0] >= 10.0
    post_ok = len(post) >= 7 and len(post) >= 2 \
        and post[-1] - post[0] >= 14.0
    return pre_ok, post_ok


def confirmed(ta, onset):
    """A change is confirmed only with enough readings on both sides."""
    pre_ok, post_ok = confirm_status(ta, onset)
    return pre_ok and post_ok


def mid_level_onset(ta, s, k, pre, post):
    """Onset of a step as the midpoint of the pre/post level transition.

    Walks back from the split to the last smoothed reading at or below
    the midpoint of the split's pre and post levels (with a short
    window check, so a single low reading does not stop the walk).
    Returns None when no such transition is found.
    """
    mid_lvl = (pre + post) / 2.0
    m = len(s)
    j = -1
    for i in range(min(k, m) - 1, -1, -1):
        if s[i] <= mid_lvl:
            w = s[max(0, i - 4):i + 1]
            if median(w) <= mid_lvl:
                j = i
                break
    if j < 0 or j + 1 >= m:
        return None
    return (ta[j] + ta[j + 1]) / 2.0


def walk_back_onset(ta, s, base, sc, k):
    """Onset by walking back from split `k` to the last at-baseline reading."""
    thr = base + max(2.5 * sc, 0.10 * base)
    m = len(s)
    j = -1
    for i in range(min(k, m) - 1, -1, -1):
        if s[i] <= thr:
            w = s[max(0, i - 2):i + 1]
            if median(w) <= thr:
                j = i
                break
    if j < 0:
        return ta[0]
    if j + 1 >= m:
        return ta[-1]
    return (ta[j] + ta[j + 1]) / 2.0


def forward_onset(ta, s, base, sc):
    """Onset by scanning forward for the first sustained crossing."""
    thr = base + max(2.5 * sc, 0.10 * base)
    m = len(s)
    for i in range(m):
        if s[i] > thr:
            nxt = s[i + 1:i + 5]
            if nxt and not all(x > thr for x in nxt):
                continue
            before = s[max(0, i - 8):i] or [base]
            after = s[i:i + 8] or [s[i]]
            before_nf = [x for x in before if x >= base * 0.5]
            before_med = median(before_nf) if before_nf else base
            if before_med < base * 0.80 or before_med > base * 1.15:
                continue
            if median(after) >= before_med * 1.12 and \
                    median(after) - before_med >= 0.10 * base:
                if i == 0:
                    return ta[0]
                return (ta[i - 1] + ta[i]) / 2.0
    return ta[-1]


def post_onset_rise_ratio(ta, s, onset):
    """End/start fitted level ratio over the post-onset window.

    >= 1.15 means the level keeps climbing after the onset
    (sustained_rise); below that it is a flat plateau (step_stable).
    """
    idx = [i for i in range(len(ta)) if ta[i] >= onset]
    if len(idx) < 8:
        return 1.0
    t0, t1 = ta[idx[0]], ta[idx[-1]]
    span = t1 - t0
    if span <= 0:
        return 1.0
    pts = [(ta[i], s[i]) for i in idx
           if t0 + 0.20 * span <= ta[i] <= t0 + 0.95 * span]
    if len(pts) < 4:
        pts = [(ta[i], s[i]) for i in idx]
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    num = sum((p[0] - mx) * (p[1] - my) for p in pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    slope = num / den if den else 0.0
    lo = my + slope * (pts[0][0] - mx)
    hi = my + slope * (pts[-1][0] - mx)
    if lo <= 0:
        return 1.0
    return hi / lo


# --------------------------------------------------------------------------
# Spike scan
# --------------------------------------------------------------------------

def find_spike(ta, va, r3, base):
    """Strongest genuine spike: multi-reading elevation that recovers.

    A spike is a run of 3-point medians above 1.22x baseline (short dips
    to 1.02x tolerated), at least 4 elevated readings spanning >= 2 days,
    peaking >= 1.30x baseline, recovering >= 50% toward baseline, with
    the pre-spike level near baseline and a prominence >= 1.30x over the
    higher of the before/after levels. Restart transients (a jump right
    after a > 5 day gap, short and narrow) are rejected.
    Returns (start_idx, end_idx, peak) or None.
    """
    m = len(va)
    thr_sp = base * 1.22
    mid_sp = base * 1.02
    spike = None
    best_pk = 0.0
    i = 0
    while i < m:
        if r3[i] > thr_sp:
            k = i
            gap = 0
            while k + 1 < m:
                if r3[k + 1] > thr_sp:
                    k += 1
                    gap = 0
                elif r3[k + 1] > mid_sp and gap < 2:
                    nxt = k + 2
                    found = False
                    while nxt <= min(k + 3, m - 1):
                        if r3[nxt] > thr_sp:
                            found = True
                            break
                        nxt += 1
                    if found:
                        k += 1
                        gap += 1
                    else:
                        break
                else:
                    break
            pklev0 = max(r3[i:k + 1])
            half_h = (base + pklev0) / 2.0
            k2 = k
            while k2 > i and r3[k2] <= half_h:
                k2 -= 1
            k = k2
            hi_n = sum(1 for x in r3[i:k + 1] if x > thr_sp)
            if hi_n >= 4 and (ta[k] - ta[i]) >= 2.0:
                after = [r3[j] for j in range(k + 1, m)
                         if ta[j] <= ta[k] + 10.0]
                if len(after) < 3:
                    after = r3[k + 1:k + 4]
                pklev = max(r3[i:k + 1])
                if len(after) >= 3:
                    endlev = median(after)
                    rec = (pklev - endlev) / (pklev - base) \
                        if pklev > base else 0.0
                else:
                    endlev = pklev
                    rec = 0.0
                gap_before = ta[i] - ta[i - 1] if i > 0 else 0.0
                transient = gap_before > 5.0 and (ta[k] - ta[i]) < 5.0 \
                    and hi_n <= 4
                before = r3[max(0, i - 5):i]
                before_med = median(before) if before else base
                prom = pklev / max(before_med, endlev) \
                    if max(before_med, endlev) > 0 else 0.0
                if pklev >= base * 1.30 and rec >= 0.5 and not transient \
                        and before_med <= base * 1.15 \
                        and base * 0.70 <= endlev <= base * 1.40 \
                        and prom >= 1.30 and pklev > best_pk:
                    best_pk = pklev
                    spike = (i, k, pklev)
            i = k + 1
        else:
            i += 1
    return spike


# --------------------------------------------------------------------------
# Lasting-change scan (cumulative-sum split)
# --------------------------------------------------------------------------

def find_change(s, sc):
    """Best single split of the smoothed series by level shift.

    Returns (k, pre_level, post_level) when the post level is >= 18%
    above the pre level with a z-score >= 4, else None.
    """
    m = len(s)
    ps = [0.0]
    for x in s:
        ps.append(ps[-1] + x)
    best_k, best_z = -1, 0.0
    for k in range(6, m - 6):
        n1, n2 = k, m - k
        m1 = ps[k] / n1
        m2 = (ps[m] - ps[k]) / n2
        d = m2 - m1
        if d <= 0:
            continue
        z = d * (n1 * n2 / m) ** 0.5 / max(sc, 1e-9)
        if z > best_z:
            best_z, best_k = z, k
    if best_k > 0:
        pre = median(s[:best_k])
        post = median(s[best_k:])
        rel = (post - pre) / pre if pre > 0 else 0.0
        if rel >= 0.18 and best_z >= 4.0:
            return (best_k, pre, post)
    return None


# --------------------------------------------------------------------------
# Main classifier
# --------------------------------------------------------------------------

def classify(t, v):
    """Return (label, onset_time) for one series."""
    ai, ci = active_indices(t, v)
    # Rule A: fewer than 15 active readings. Rule B: active span < 14 days.
    if len(ci) < 15:
        return "insufficient_data", None
    if t[ci[-1]] - t[ci[0]] < 14.0:
        return "insufficient_data", None

    ta = [t[i] for i in ai]
    va = [v[i] for i in ai]
    m = len(va)
    s = rolling_median(va, 9)
    base = estimate_baseline(va)
    sc = estimate_noise(s, base)

    # Rule C: a clear departure only at the very end, with 2..5 elevated
    # readings and under 7 days from the departure midpoint to the end,
    # is not confirmable.
    thr_c = base * 1.40
    j = -1
    for i in range(m):
        if va[i] <= thr_c:
            j = i
    if j >= 0 and j + 1 < m:
        tail_idx = list(range(j + 1, m))
        elev = [i for i in tail_idx if va[i] > thr_c]
        if 2 <= len(elev) <= 5 and len(tail_idx) <= 6:
            pre_c = va[max(0, j - 7):j + 1]
            if pre_c and 0.80 * base <= median(pre_c) <= 1.20 * base:
                mid = (ta[j] + ta[j + 1]) / 2.0
                if ta[-1] - mid < 7.0:
                    return "insufficient_data", None

    r3 = rolling_median(va, 3)
    spike = find_spike(ta, va, r3, base)
    if spike is not None:
        st, _en, _pk = spike
        onset = ta[0] if st == 0 else (ta[st - 1] + ta[st]) / 2.0
        pre_ok, post_ok = confirm_status(ta, onset)
        if pre_ok and post_ok:
            return "spike_recovery", round(onset, 4)
        if not pre_ok:
            # Too little pre-history to be a true change: ignore this
            # spike and let the lasting-change scan decide.
            pass
        else:
            return "insufficient_data", None

    change = find_change(s, sc)
    if change is not None:
        k, pre, post = change
        k_onset = (ta[k - 1] + ta[k]) / 2.0 if 0 < k < len(ta) else ta[-1]
        wb = walk_back_onset(ta, s, base, sc, k)
        fw = forward_onset(ta, s, base, sc)
        # Shape decides the onset estimator (measured on 320 synthetic
        # rise/step cases): a rise starts at the baseline, so its
        # onset is the first sustained crossing of the baseline
        # threshold; a step jumps between two levels, so its onset is
        # the midpoint of the pre/post level transition.
        rise_ratio = post_onset_rise_ratio(ta, s, wb)
        if rise_ratio >= 1.15:
            onset = fw if fw < ta[-1] else wb
        else:
            onset = mid_level_onset(ta, s, k, pre, post)
            if onset is None:
                onset = wb if wb < ta[-1] else fw
        if onset >= ta[-1] or onset > k_onset + 7.0:
            onset = k_onset
        pre_ok, post_ok = confirm_status(ta, onset)
        if not (pre_ok and post_ok) and confirmed(ta, k_onset):
            onset = k_onset
            pre_ok, post_ok = True, True
        if not (pre_ok and post_ok):
            if not pre_ok:
                return "no_change", None
            return "insufficient_data", None
        # The shape (and label) is judged from the walk-back onset,
        # the same reference the estimator choice above used.
        if rise_ratio >= 1.15:
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)

    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)
    for fn in sorted(os.listdir(inp)):
        if not fn.endswith(".in"):
            continue
        stem = fn[:-3]
        with open(os.path.join(inp, fn)) as f:
            d = json.load(f)
        label, onset = classify(d["timestamps"], d["values"])
        with open(os.path.join(outp, stem + ".out"), "w") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}))


if __name__ == "__main__":
    main()
