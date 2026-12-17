"""32 Road Networks: fastest Python shortest paths.

Reads the single /input/<id>.in file (T maps; each map is
'N M S', S hub indices, then M one-way roads 'u v w') and
writes /output/<id>.out with one line per map: the number of
reachable nodes and the sum of their shortest distances from
the nearest hub.

Speed choices, all standard library:
- Every integer is parsed in one pass over the raw bytes.
- Roads are stored in flat arrays sorted by start node with a
  counting sort, so Dijkstra walks contiguous slices.
- Heap entries are packed into one int (distance * 8192 +
  node; N <= 5000 < 8192), so heap comparisons are int compares
  and stale entries are skipped by one distance check.
- One multi-source Dijkstra per map settles every hub at 0.
"""

import os
from heapq import heappop, heappush

INF = 1 << 62


def solve_map(nums, pos):
    """Solve one map starting at nums[pos]; return (line, new_pos)."""
    n = nums[pos]
    m = nums[pos + 1]
    s = nums[pos + 2]
    pos += 3
    hubs = nums[pos:pos + s]
    pos += s

    # Counting sort of roads by start node into flat arrays.
    degree = [0] * n
    road_start = pos
    for i in range(road_start, road_start + 3 * m, 3):
        degree[nums[i]] += 1
    offsets = [0] * (n + 1)
    running = 0
    for node in range(n):
        offsets[node] = running
        running += degree[node]
    offsets[n] = running
    targets = [0] * m
    weights = [0] * m
    cursor = offsets[:-1]  # copy of write positions, one per node
    for i in range(road_start, road_start + 3 * m, 3):
        u = nums[i]
        slot = cursor[u]
        targets[slot] = nums[i + 1]
        weights[slot] = nums[i + 2]
        cursor[u] = slot + 1
    pos = road_start + 3 * m

    # Multi-source Dijkstra with packed heap entries.
    dist = [INF] * n
    heap = []
    for hub in hubs:
        if dist[hub] != 0:
            dist[hub] = 0
            heappush(heap, hub)  # distance 0 packed: 0 * 8192 + hub
    push = heappush
    pop = heappop
    while heap:
        packed = pop(heap)
        node = packed & 8191
        d = packed >> 13
        if d != dist[node]:
            continue  # stale entry, a shorter path already settled it
        for slot in range(offsets[node], offsets[node + 1]):
            nd = d + weights[slot]
            nxt = targets[slot]
            if nd < dist[nxt]:
                dist[nxt] = nd
                push(heap, (nd << 13) | nxt)

    # Hubs count as reachable at distance 0; INF means unreached.
    reachable = 0
    total = 0
    for d in dist:
        if d != INF:
            reachable += 1
            total += d
    return "%d %d" % (reachable, total), pos


def main():
    names = [name for name in os.listdir("/input") if name.endswith(".in")]
    names.sort()
    in_name = names[0]
    with open("/input/" + in_name, "rb") as handle:
        nums = list(map(int, handle.read().split()))
    t = nums[0]
    pos = 1
    lines = []
    for _ in range(t):
        line, pos = solve_map(nums, pos)
        lines.append(line)
    out_name = in_name[:-3] + ".out"
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + out_name, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
