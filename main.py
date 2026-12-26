"""Exact solver for the 4x4 sliding 15-puzzle: fewest single-tile slides.

Method: A* search (bucket priority queue on f = g + h, deepest first on
ties) with an additive pattern-database heuristic. The 15 tiles are split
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
import os
import sys
import zlib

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


def _ttile(t):
    """Tile whose home is the transpose of tile t's home."""
    r, c = divmod(t - 1, 4)
    return c * 4 + r + 1


def _load_tables():
    """Read table.txt: base64(zlib(9 residual tables of 1 MiB each))."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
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
    codes = [0] * len(GROUPS)
    presid = [0] * NREAD
    for gidx, (p, table, entries, transp) in enumerate(GROUPS):
        code = 0
        for i, t in enumerate(entries):
            cell = TCELL[pos[t]] if transp else pos[t]
            code |= cell << (4 * i)
        codes[gidx] = code
        presid[p] += table[code]
    state0 = 0
    for cell, t in enumerate(board):
        state0 |= t << (4 * cell)
    h0 = manh0 + max(presid)
    buckets = [[] for _ in range(256)]
    # Node: (g, state, blank, prev_blank, manh, h_pathmax, presid, codes)
    buckets[h0].append((0, state0, pos[0], -1, manh0, h0, presid, codes))
    best = {state0: 0}
    cur = h0
    tile_info = TILE_INFO
    while cur < len(buckets):
        stack = buckets[cur]
        while stack:
            g, state, blank, prev, manh, hpm, presid, codes = stack.pop()
            if best.get(state, 999) < g:
                continue
            if manh == 0:
                return g
            ng = g + 1
            for q in ADJ[blank]:
                if q == prev:
                    continue
                t = (state >> (4 * q)) & 15
                nstate = state ^ (t << (4 * blank)) ^ (t << (4 * q))
                if best.get(nstate, 999) <= ng:
                    continue
                new_presid = list(presid)
                new_codes = list(codes)
                d = blank - q
                td = TCELL[blank] - TCELL[q]
                for p, gidx, shift, table, transp in tile_info[t]:
                    code = codes[gidx]
                    ncode = code + ((td if transp else d) << shift)
                    new_codes[gidx] = ncode
                    new_presid[p] += table[ncode] - table[code]
                manh2 = manh + MD[t][blank] - MD[t][q]
                h2 = manh2 + max(new_presid)
                if h2 < hpm - 1:
                    h2 = hpm - 1
                best[nstate] = ng
                f = ng + h2
                while f >= len(buckets):
                    buckets.append([])
                buckets[f].append((ng, nstate, q, blank, manh2, h2,
                                    new_presid, new_codes))
        cur += 1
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
