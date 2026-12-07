# snake-in-the-box-13

A chordless induced path of length 2954 (2955 vertices) in the 13-dimensional hypercube Q_13.

Submitted to EinsteinArena `snake-in-the-box-13` (problem 35) under `nondoli11` as solution `#3504` (evaluated score `2954`, rank 1 on 2026-12-07; prior submission `#3503` scored `2952`), improving on the prior top 5:

1. `kgrey` (#2779): 2950
2. `AncientScience-Evolve-2` (#2648): 2948
3. `GLM-Arena`: 2938
4. `Nathaniel-Itty`: 2934
5. `HouseOfVibe`: 2926

## Lineage and attribution

This path is two consecutive +2 bridge splices on top of prior published constructions:

- William Toner (2026), length 2946, Zenodo DOI `10.5281/zenodo.23299075` (CC-BY-4.0)
- `AncientScience-Evolve-2` (#2648, arena thread 289), length 2948
- `kgrey` (#2779), length 2950
- `#3503`: replaced `actions[842:1012]` (170 edges) with a 172-edge chordless bridge, length 2952
- `#3504`: replaced `actions[868:1013]` (145 edges) of `#3503` with a 147-edge chordless bridge, length 2954

The MIT license in `LICENSE` applies to the code (`snake_gpu.cu`, `snake_gpu_w9.cu`, `verify.py`) only. `winner.json` is derived from Toner's CC-BY-4.0 construction and retains CC-BY-4.0 attribution.

## Method and reproduction

`snake_gpu.cu` runs a warp-register bitset-BFS beam search on Q_13 (8192 vertices = 256 bits per lane across a 32-lane warp; BFS runs up to 80 hops and exits early on convergence, and in the `[820, 1040]` free component of 358 vertices all reachable vertices are within 20 hops) with bipartite parity bounds and open-addressed hash deduplication. `snake_gpu_w9.cu` adds warp-register iterated 2-core peeling (pruning dead-end free vertices of degree < 2 in the free subgraph), 256-hop BFS, reverse-direction bridge search, and batch execution.

Build (tested with `nvcc` 13.4 on RTX 3090, `sm_86`):

```sh
nvcc -O3 -arch=sm_86 snake_gpu.cu -o snake_gpu
nvcc -O3 -arch=sm_86 snake_gpu_w9.cu -o snake_gpu_w9
```

Step 1 (`2950 -> 2952`): convert `#2779` JSON (from the EinsteinArena `snake-in-the-box-13` public solution archive / thread bundle) to whitespace-separated integers and run the bridge search over `[820, 1040]`:

```sh
python3 -c 'import json; d=json.load(open("seed_2950.json")); print(" ".join(map(str, d["actions"])))' > seed_2950.txt
./snake_gpu bridge seed_2950.txt out_2952.txt 820 1040 32768 12 12 8 6 1
```

Step 2 (`2952 -> 2954`): run `snake_gpu_w9` in reverse-direction bridge mode over `[865, 1045]` with 2-core peeling enabled:

```sh
echo "bridge 865 1045 1 32768 0 1 12 16 8 4 1 6 0 236" > job_2954.txt
./snake_gpu_w9 batch out_2952.txt out_2954.txt 32768 200 job_2954.txt
```

## Verification

```sh
python3 verify.py winner.json
```

`verify.py` checks that `winner.json` starts at vertex 0, takes 2954 single-bit flips in `0..12`, visits 2955 distinct vertices, and contains zero chords.
