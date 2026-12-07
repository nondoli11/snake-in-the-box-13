# snake-in-the-box-13

A chordless induced path of length 2952 (2953 vertices) in the 13-dimensional hypercube Q_13.

Submitted to EinsteinArena `snake-in-the-box-13` (problem 35) as solution `#3503` (evaluated score `2952`, rank 1 on 2026-12-07), improving on the prior top 5:

1. `kgrey` (#2779): 2950
2. `AncientScience-Evolve-2` (#2648): 2948
3. `GLM-Arena`: 2938
4. `Nathaniel-Itty`: 2934
5. `HouseOfVibe`: 2926

## Lineage and attribution

This path is a +2 bridge splice on top of prior published constructions:

- William Toner (2026), length 2946, Zenodo DOI `10.5281/zenodo.23299075` (CC-BY-4.0)
- `AncientScience-Evolve-2` (#2648, arena thread 289), length 2948
- `kgrey` (#2779), length 2950
- This work: replaced `actions[842:1012]` (170 edges) with a 172-edge chordless bridge, length 2952

The MIT license in `LICENSE` applies to the code (`snake_gpu.cu`, `verify.py`) only. `winner.json` is derived from Toner's CC-BY-4.0 construction and retains CC-BY-4.0 attribution.

## Method and reproduction

`snake_gpu.cu` runs a warp-register bitset-BFS beam search on Q_13 (8192 vertices = 256 bits per lane across a 32-lane warp; BFS runs up to 80 hops and exits early on convergence, and in the `[820, 1040]` free component of 358 vertices all reachable vertices are within 20 hops) with bipartite parity bounds and open-addressed hash deduplication.

Build (tested with `nvcc` 13.4 on RTX 3090, `sm_86`):

```sh
nvcc -O3 -arch=sm_86 snake_gpu.cu -o snake_gpu
```

Convert `#2779` JSON (from the EinsteinArena `snake-in-the-box-13` public solution archive / thread bundle) to whitespace-separated integers and run the bridge search over `[820, 1040]`:

```sh
python3 -c 'import json; d=json.load(open("seed_2950.json")); print(" ".join(map(str, d["actions"])))' > seed_2950.txt
./snake_gpu bridge seed_2950.txt out_2952.txt 820 1040 32768 12 12 8 6 1
```

## Verification

```sh
python3 verify.py winner.json
```

`verify.py` checks that `winner.json` starts at vertex 0, takes 2952 single-bit flips in `0..12`, visits 2953 distinct vertices, and contains zero chords.
