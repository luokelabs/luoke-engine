"""simlib.py: the copy-from-source draft simulation and the forward-time table shared by sim428.py and sim_tidy.py."""
# ms for one forward fed p positions (1 = plain step)
COST = {"M3 Ultra": {1: 10.0, 2: 11.8, 4: 16.2, 8: 26.7, 16: 43.5}, "M2 16 GB": {1: 56, 2: 64, 3: 92, 4: 121, 5: 149, 6: 275, 8: 283}}


def cost(table, p):
    ks = sorted(table)
    if p <= ks[0]:
        return table[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if p <= b:
            return table[a] + (table[b] - table[a]) * (p - a) / (b - a)
    return table[ks[-1]] * p / ks[-1]


def simulate(prompt, out, n, K, use_output, seed_start=False):
    i, forwards, fed, kept_total, offered = 0, 0, [], 0, 0
    index = {}
    def add(seq, upto, start):
        for j in range(start, upto):
            if j >= n:
                index[tuple(seq[j - n:j])] = j          # position right after the n-gram; the latest wins
    src = list(prompt)
    add(src, len(src), 0)
    done = len(src)
    while i < len(out):
        cur = src + out[:i] if use_output else src
        if use_output:
            full = src + out[:i]
            add(full, len(full), done); done = len(full)
        tail = (src + out[:i])[-n:]
        j = index.get(tuple(tail)) if len(tail) == n else None
        draft = []
        if i == 0 and seed_start:
            draft = src[:K]                               # nothing produced yet: offer the start of the source
        elif j is not None:
            base = (src + out[:i]) if use_output else src
            draft = base[j:j + K]
        a = 0
        while a < len(draft) and i + a < len(out) and draft[a] == out[i + a]:
            a += 1
        forwards += 1; fed.append(1 + len(draft)); kept_total += a; offered += len(draft)
        i += a + 1
    return forwards, fed, kept_total, offered


