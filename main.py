"""Exact solver for the 4x4 sliding 15-puzzle: fewest single-tile slides.

Method: A* search (bucket priority queue on f = g + h, and within one f
the smallest h first, i.e. deepest node first; that tie break cuts the
expansions on the public files by more than half) with an additive
pattern-database heuristic. The 15 tiles are split
into three disjoint groups of five in three different divisions; for each
group a table (built beforehand by 0-1 BFS on the abstract space where
moving a group tile costs 1 and moving any other tile costs 0, then
minimised over the blank position) gives a lower bound on the number of
moves of that group's tiles. Summing the three group bounds of a division
bounds the total moves, because every slide moves exactly one tile and is
charged to exactly one group. Each division is also read on the transposed
board (the transpose fixes the blank's home corner, so it is a symmetry of
the goal), giving six bounds; h is their maximum plus the Manhattan
distance bookkeeping described below. The tables store, per group, the
bound minus the group's Manhattan distance (the residual), indexed by the
five tile positions packed as nibbles, so a slide updates only the one
group per division that contains the moved tile. A pathmax correction
(h_child >= h_parent - 1) makes the bound consistent along a path even
though the blank-minimised tables alone are not. The search only stops
when the solved board is taken from the lowest-f bucket, so the answer is
proven optimal by the search itself: every shorter solution would have
been expanded first.
"""

import base64
import gc
import lzma
import os
import sys

# The search allocates millions of short-lived tuples and lists and
# creates no reference cycles, so the cyclic garbage collector only
# adds pauses; reference counting still frees everything.
gc.disable()

# Three divisions of the tiles into three disjoint groups of five.
BASE_PARTS = [
    [(1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)],
    [(2, 3, 4, 6, 7), (1, 5, 9, 10, 13), (8, 11, 12, 14, 15)],
    [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)],
]

# Neighbour cells of each cell (blank moves).
ADJ = []
for _c in range(16):
    _r, _col = divmod(_c, 4)
    _ns = []
    if _r > 0:
        _ns.append(_c - 4)
    if _r < 3:
        _ns.append(_c + 4)
    if _col > 0:
        _ns.append(_c - 1)
    if _col < 3:
        _ns.append(_c + 1)
    ADJ.append(tuple(_ns))

# MD[t][cell] = Manhattan distance of tile t sitting on cell.
MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _c in range(16):
        MD[_t][_c] = abs(_c // 4 - _hr) + abs(_c % 4 - _hc)

# Transposed cell index.
TCELL = [(c % 4) * 4 + c // 4 for c in range(16)]

# Flat per-move deltas, indexed by blank * 16 + tile_cell: the change in
# a tile's Manhattan distance when it slides into the blank, and the
# change in its packed position code (plain and transposed readings).
MD_DELTA = [[0] * 256 for _ in range(16)]
for _t in range(16):
    for _blank in range(16):
        for _q in range(16):
            MD_DELTA[_t][_blank * 16 + _q] = MD[_t][_blank] - MD[_t][_q]
CODE_DELTA = [0] * 256
TCODE_DELTA = [0] * 256
for _blank in range(16):
    for _q in range(16):
        CODE_DELTA[_blank * 16 + _q] = _blank - _q
        TCODE_DELTA[_blank * 16 + _q] = TCELL[_blank] - TCELL[_q]
SHIFT = [4 * _c for _c in range(16)]


def _ttile(t):
    """Tile whose home is the transpose of tile t's home."""
    r, c = divmod(t - 1, 4)
    return c * 4 + r + 1


def _load_tables():
    """Read table.txt: base64(lzma(9 residual tables of 1 MiB each))."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        raw = lzma.decompress(base64.b64decode(fh.read()))
    return [raw[i * 1048576:(i + 1) * 1048576] for i in range(9)]


TABLES = _load_tables()

# Readings: each base division, plus the same tables read on the
# transposed board. A reading is a list of (table, entries, transposed)
# where entries are the tiles whose (possibly transposed) positions form
# the table index, in table order.
READINGS = []
_table_i = 0
for _part in BASE_PARTS:
    _tables = TABLES[_table_i:_table_i + 3]
    _table_i += 3
    READINGS.append([(_tables[i], _part[i], False) for i in range(3)])
    READINGS.append([(_tables[i], tuple(_ttile(x) for x in _part[i]), True)
                     for i in range(3)])

# Flat group list: (reading_index, table, entries, transposed).
GROUPS = []
for _p, _reading in enumerate(READINGS):
    for _table, _entries, _transp in _reading:
        GROUPS.append((_p, _table, _entries, _transp))

# TILE_INFO[t]: one entry per reading, (reading, group_index, shift,
# table, transposed) for the group of that reading containing tile t.
TILE_INFO = [[] for _ in range(16)]
for _gidx, (_p, _table, _entries, _transp) in enumerate(GROUPS):
    for _i, _t in enumerate(_entries):
        TILE_INFO[_t].append((_p, _gidx, 4 * _i, _table, _transp))
TILE_INFO = [tuple(x) for x in TILE_INFO]
NREAD = len(READINGS)


def solve(board):
    """Fewest slides to solve one board (list of 16 ints, 0 = blank)."""
    pos = [0] * 16
    for cell, t in enumerate(board):
        pos[t] = cell
    manh0 = 0
    for t in range(1, 16):
        manh0 += MD[t][pos[t]]
    if manh0 == 0:
        return 0
    # comb holds the six reading residuals first, then the eighteen
    # group position codes, so a child copies one flat list.
    comb = [0] * (NREAD + len(GROUPS))
    for gidx, (p, table, entries, transp) in enumerate(GROUPS):
        code = 0
        for i, t in enumerate(entries):
            cell = TCELL[pos[t]] if transp else pos[t]
            code |= cell << (4 * i)
        comb[NREAD + gidx] = code
        comb[p] += table[code]
    state0 = 0
    for cell, t in enumerate(board):
        state0 |= t << (4 * cell)
    h0 = manh0 + max(comb[:NREAD])
    # Buckets indexed by f * W + h: lowest f first, deepest (smallest
    # h) first within one f. h stays well under W for these boards.
    width = 96
    buckets = [[] for _ in range(256 * width)]
    appends = [bucket.append for bucket in buckets]
    # Node: (state, blank, prev_blank, manh, h_pathmax, comb); the
    # bucket gives f, so g = f - h_pathmax needs no field of its own.
    appends[h0 * width + h0]((state0, pos[0], -1, manh0, h0, comb))
    best = {state0: 0}
    best_get = best.get
    cur = h0 * width + h0
    tile_info = TILE_INFO
    while cur < len(buckets):
        stack = buckets[cur]
        if not stack:
            cur += 1
            continue
        f = cur // width
        while stack:
            state, blank, prev, manh, hpm, comb = stack.pop()
            g = f - hpm
            if best_get(state, 999) < g:
                continue
            if manh == 0:
                return g
            ng = g + 1
            for q in ADJ[blank]:
                if q == prev:
                    continue
                t = (state >> SHIFT[q]) & 15
                nstate = state ^ (t << SHIFT[blank]) ^ (t << SHIFT[q])
                if best_get(nstate, 999) <= ng:
                    continue
                new_comb = list(comb)
                idx = blank * 16 + q
                d = CODE_DELTA[idx]
                td = TCODE_DELTA[idx]
                # One group per reading contains tile t; readings
                # alternate plain, transposed, plain, transposed, ...
                (p0, g0, s0, tab0, _), (p1, g1, s1, tab1, _), \
                    (p2, g2, s2, tab2, _), (p3, g3, s3, tab3, _), \
                    (p4, g4, s4, tab4, _), (p5, g5, s5, tab5, _) = \
                    tile_info[t]
                code = comb[6 + g0]
                ncode = code + (d << s0)
                new_comb[6 + g0] = ncode
                new_comb[p0] += tab0[ncode] - tab0[code]
                code = comb[6 + g1]
                ncode = code + (td << s1)
                new_comb[6 + g1] = ncode
                new_comb[p1] += tab1[ncode] - tab1[code]
                code = comb[6 + g2]
                ncode = code + (d << s2)
                new_comb[6 + g2] = ncode
                new_comb[p2] += tab2[ncode] - tab2[code]
                code = comb[6 + g3]
                ncode = code + (td << s3)
                new_comb[6 + g3] = ncode
                new_comb[p3] += tab3[ncode] - tab3[code]
                code = comb[6 + g4]
                ncode = code + (d << s4)
                new_comb[6 + g4] = ncode
                new_comb[p4] += tab4[ncode] - tab4[code]
                code = comb[6 + g5]
                ncode = code + (td << s5)
                new_comb[6 + g5] = ncode
                new_comb[p5] += tab5[ncode] - tab5[code]
                manh2 = manh + MD_DELTA[t][idx]
                h2 = manh2 + max(new_comb[0], new_comb[1], new_comb[2],
                                 new_comb[3], new_comb[4], new_comb[5])
                if h2 < hpm - 1:
                    h2 = hpm - 1
                best[nstate] = ng
                cidx = (ng + h2) * width + h2
                appends[cidx]((nstate, q, blank, manh2, h2, new_comb))
                if cidx < cur:
                    cur = cidx
    return -1  # unreachable for a solvable board


def answers_for(text):
    """Solve every board in the input text, one answer per board.

    The file holds boards back to back, four lines of four integers each,
    with no count and nothing between boards, so the integers are simply
    chunked sixteen at a time in file order.
    """
    nums = [int(x) for x in text.split()]
    out = []
    for i in range(0, len(nums) - 15, 16):
        out.append(str(solve(nums[i:i + 16])))
    return out


def main():
    """Grader contract: read the one file in /input, write /output/<id>.out.

    The answer file holds one line per board, in input order, each the
    fewest number of slides as a plain decimal integer. When /input holds
    no file (local sample check), read standard input and print instead.
    """
    names = []
    if os.path.isdir("/input"):
        names = sorted(os.listdir("/input"))
    if names:
        name = names[0]
        with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
            text = fh.read()
        result = "\n".join(answers_for(text))
        if result:
            result += "\n"
        stem = name[:-3] if name.endswith(".in") else name
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(result)
        os.chmod(out_path, 0o644)
    else:
        result = answers_for(sys.stdin.read())
        if result:
            sys.stdout.write("\n".join(result) + "\n")


if __name__ == "__main__":
    main()
