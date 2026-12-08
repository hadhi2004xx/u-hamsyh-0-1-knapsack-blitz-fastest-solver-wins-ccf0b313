import os

# Exact 0/1 knapsack solver, Python 3.13 stdlib only.
#
# Reads the batch from MAKEFUN_INPUT_DIR (default /input) / <id>.in and
# writes one optimal value per case to MAKEFUN_OUTPUT_DIR (default /output)
# / <id>.out. stdin is closed and stdout is not read by the grader.
#
# Method, chosen per case after exact pruning:
# - drop items heavier than W and zero-value items (they never help);
# - if every usable item fits, the answer is their total value;
# - per-weight cap: for each weight w keep only the floor(W/w) highest-value
#   items of that weight (a solution holds at most floor(W/w) of them, so
#   swapping in a kept one never hurts);
# - Lagrangian core reduction: sort by value density, take the Dantzig
#   fractional bound UB and a greedy lower bound LB; any item whose reduced
#   profit against the break item exceeds the gap UB-LB is fixed in or out
#   exactly (all arithmetic in integers, no floats in the decision);
# - then the cheapest exact method for the remaining core: bit-packed SWAR
#   DP over capacities, bit-packed SWAR DP over values, or Pareto
#   meet-in-the-middle for n <= 30 with both DP tables too big. A Pareto
#   frontier solver covers inputs that meet none of the four bounds.
#
# The SWAR DPs pack one lane per capacity (or value) into a single Python
# int and update all lanes with a handful of big-int ops per item, instead
# of a Python loop over every cell. Lanes carry one guard bit so a
# lane-wise max is a few big-int ops; the value DP stores remaining
# capacity per value and takes the lane-wise max the same way.


def _ones(nlanes, width):
    """Int with bit j*width set for j in 0..nlanes-1 (one bit per lane)."""
    if nlanes <= 0:
        return 0
    return ((1 << (nlanes * width)) - 1) // ((1 << width) - 1)


def _swar_weight(items, W, total_v):
    """Max value with total weight <= W. items: (w, v), 1 <= w <= W, v > 0."""
    B = total_v.bit_length()
    L = B + 1
    ones = _ones(W + 1, L)
    guard = ones << B
    mask_v = (1 << B) - 1
    dp = 0
    for w, v in items:
        # Lane j holds dp[W-j]; adding v to every lane then shifting right
        # by w lanes puts dp[c-w] + v at lane j (c = W-j), 0 where c < w.
        cand = (dp + v * ones) >> (w * L)
        # Lane-wise max of dp and cand, via the guard bit.
        d = (dp | guard) - cand
        h = guard - (d & guard)
        m = (h >> B) * mask_v
        dp = dp ^ ((dp ^ cand) & m)
    return dp & mask_v


def _swar_value(items, W, total_v):
    """Max value with total weight <= W, DP over values.
    Lane j holds (W+1-weight) for exact value total_v-j, 0 if unreachable.
    The answer is the largest value whose lane is nonzero."""
    B = (W + 1).bit_length()
    L = B + 2
    ones = _ones(total_v + 1, L)
    guard = ones << B
    spare = ones << (B + 1)
    mask_v = (1 << B) - 1
    dp = (W + 1) << (total_v * L)
    for w, v in items:
        # Shift right by v lanes: lane j gets the remaining capacity for
        # value (total_v-j)-v, 0 where that value is below v.
        shifted = dp >> (v * L)
        # Subtract w from every lane; the guard bit absorbs borrows from
        # unreachable or overweight lanes, then those lanes are zeroed.
        cand = (shifted | guard) - w * ones
        g = cand & guard
        cand = cand & ((g >> B) * mask_v)
        # Lane-wise max of dp and cand, via the spare bit.
        d = (dp | spare) - cand
        h = spare - (d & spare)
        m = (h >> (B + 1)) * ((1 << (B + 1)) - 1)
        dp = dp ^ ((dp ^ cand) & m)
    z = dp & (ones * mask_v)
    p = (z & -z).bit_length() - 1
    return total_v - (p // L)


def _mitm(items, W):
    """Pareto meet-in-the-middle for small n with huge W and values."""
    from bisect import bisect_right
    half = len(items) // 2
    sums = [(0, 0)]
    for w, v in items[:half]:
        sums += [(a + w, b + v) for a, b in sums if a + w <= W]
    sums.sort()
    fw = []
    fv = []
    best = -1
    for w, v in sums:
        if v > best:
            best = v
            fw.append(w)
            fv.append(v)
    ans = 0
    sums = [(0, 0)]
    for w, v in items[half:]:
        sums += [(a + w, b + v) for a, b in sums if a + w <= W]
    for w, v in sums:
        i = bisect_right(fw, W - w) - 1
        if i >= 0:
            t = v + fv[i]
            if t > ans:
                ans = t
    return ans


def _pareto(items, W):
    """Pareto-frontier DP. Exact for any input; used only when no DP bound
    applies, so the frontier is expected to stay small."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(a + w, b + v) for a, b in frontier if a + w <= W]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for a, b in merged:
            if b > best:
                best = b
                new.append((a, b))
        frontier = new
    return frontier[-1][1] if frontier else 0


def _core_reduce(items, W):
    """Exact Lagrangian core reduction. items: (w, v), 1 <= w <= W, v > 0,
    total weight > W. Returns (core, W2, fixed_value); an empty core means
    the answer is fixed_value outright (greedy is optimal, or every item
    was fixed). Skipped for small n, where the DP is already cheap."""
    n = len(items)
    if n < 20:
        return items, W, 0
    order = sorted(items, key=lambda p: p[1] / p[0], reverse=True)
    for i in range(n - 1):
        w0, v0 = order[i]
        w1, v1 = order[i + 1]
        if v0 * w1 < v1 * w0:
            from fractions import Fraction
            order = sorted(items, key=lambda p: Fraction(p[1], p[0]),
                           reverse=True)
            break
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i, (w, v) in enumerate(order):
        pw[i + 1] = pw[i] + w
        pv[i + 1] = pv[i] + v
    k = 0
    while k < n and pw[k + 1] <= W:
        k += 1
    if k == n:
        return [], W, pv[n]
    r = W - pw[k]
    if r == 0:
        return [], W, pv[k]
    wk, vk = order[k]
    # LB is the plain greedy value pv[k] on purpose: the fixing proof needs
    # a lower-bound witness that holds every item fixed in and none fixed
    # out, and only the plain greedy fill has that form. A stronger LB from
    # a best single item or a greedy fill-in would break batch fixing.
    # gn = (UB - LB) * wk, an integer; UB = pv[k] + r * vk / wk, so
    # gn = r * vk > 0 here (r > 0, vk > 0).
    gn = r * vk
    fixed_w = 0
    fixed_v = 0
    core = []
    for i, (w, v) in enumerate(order):
        if i < k:
            if v * wk - w * vk >= gn:
                fixed_w += w
                fixed_v += v
                continue
        elif i > k:
            if w * vk - v * wk >= gn:
                continue
        core.append((w, v))
    return core, W - fixed_w, fixed_v


def _solve_case(items, W):
    if W <= 0 or not items:
        return 0
    usable = []
    total_w = 0
    total_v = 0
    for w, v in items:
        if w <= W and v > 0:
            usable.append((w, v))
            total_w += w
            total_v += v
    if not usable:
        return 0
    if total_w <= W:
        return total_v
    if len(usable) == 1:
        return total_v
    # Exact per-weight cap prune (skipped for small n: the sort costs more
    # than the DP it would save).
    if len(usable) > 64:
        # Sort by (weight, value); within a weight group the highest values
        # are last, so keep the last floor(W/w) of each group.
        usable.sort()
        kept = []
        n = len(usable)
        i = 0
        while i < n:
            w = usable[i][0]
            cap = W // w
            j = i
            while j < n and usable[j][0] == w:
                j += 1
            kept.extend(usable[j - cap:j] if cap < j - i else usable[i:j])
            i = j
    else:
        kept = usable
    core, W2, fixed_v = _core_reduce(kept, W)
    if not core:
        return fixed_v
    # Core reduction shrinks the capacity: drop core items heavier than
    # the remaining capacity (unusable there; _swar_value also relies on
    # every item weighing at most the capacity it is solved under).
    core = [(w, v) for w, v in core if w <= W2]
    if not core:
        return fixed_v
    n = len(core)
    S = 0
    for _, v in core:
        S += v
    if n <= 30 and n * W2 > 2000000 and n * S > 2000000:
        return fixed_v + _mitm(core, W2)
    if n > 30 and n * W2 > 2000000 and n * S > 2000000:
        return fixed_v + _pareto(core, W2)
    if n * (W2 + 1) * (S.bit_length() + 1) <= n * (S + 1) * ((W2 + 1).bit_length() + 2):
        return fixed_v + _swar_weight(core, W2, S)
    return fixed_v + _swar_value(core, W2, S)


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith('.in'):
            in_name = name
            break
    if in_name is None:
        return
    with open(os.path.join(in_dir, in_name), 'rb') as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0] if nums else 0
    pos = 1
    out = []
    for _ in range(t):
        n = nums[pos]
        w = nums[pos + 1]
        pos += 2
        end = pos + 2 * n
        items = list(zip(nums[pos:end:2], nums[pos + 1:end:2]))
        pos = end
        out.append(str(_solve_case(items, w)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, in_name[:-3] + '.out'), 'w') as f:
        f.write('\n'.join(out) + '\n' if out else '')


if __name__ == '__main__':
    main()
