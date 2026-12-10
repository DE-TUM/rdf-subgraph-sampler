"""Cuts the demo graph dbpedia-sample.nt from DBpedia100k (697,572 triples, 470 predicates).

Grows a set of entities by breadth-first search from random start entities (both edge
directions) until it holds `--nodes` entities, then keeps every triple between two of them.
The IRIs of the source lack a slash (<http://example.orgQ42>); they are written as
<http://example.org/dbpedia100k/Q42>.

    python3 make_dbpedia_sample.py ~/Projects/knowledge-graphs/dbpedia100k/dbpedia100k.nt
"""
import argparse
import collections
import gzip
import random
import re

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("--nodes", type=int, default=6000)
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="dbpedia-sample.nt.gz")
args = ap.parse_args()

line_re = re.compile(r"<http://example\.org([^>]*)> <http://example\.org([^>]*)> <http://example\.org([^>]*)> \.")
triples, adj = [], collections.defaultdict(list)
with open(args.source) as f:
    for line in f:
        m = line_re.match(line)
        if not m:
            continue
        s, p, o = m.groups()
        triples.append((s, p, o))
        adj[s].append(o)
        adj[o].append(s)

rng = random.Random(args.seed)
nodes = sorted(adj)
chosen, queue = set(), collections.deque()
for s in rng.sample(nodes, args.seeds):
    chosen.add(s)
    queue.append(s)
while queue and len(chosen) < args.nodes:
    n = queue.popleft()
    nbrs = adj[n][:]
    rng.shuffle(nbrs)
    for m in nbrs[:25]:  # a few neighbours each, so hubs do not fill the set alone
        if m not in chosen and len(chosen) < args.nodes:
            chosen.add(m)
            queue.append(m)

kept = sorted({t for t in triples if t[0] in chosen and t[2] in chosen})
base = "http://example.org/dbpedia100k/"
with gzip.open(args.out, "wt") as f:
    for s, p, o in kept:
        f.write(f"<{base}{s}> <{base}{p}> <{base}{o}> .\n")
print(f"{len(chosen)} entities, {len(kept)} triples, {len({t[1] for t in kept})} predicates -> {args.out}")
