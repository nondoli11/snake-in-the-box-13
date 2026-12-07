#!/usr/bin/env python3
"""Independent exact pure-Python verifier for EinsteinArena snake-in-the-box-13."""
import json
import sys

DIMENSION = 13
MAX_EDGES = (1 << DIMENSION) - 1

def verify_snake(actions):
    if not isinstance(actions, list) or not (1 <= len(actions) <= MAX_EDGES):
        raise ValueError(f"Expected 1..{MAX_EDGES} actions, got {len(actions) if isinstance(actions, list) else type(actions)}")
    current = 0
    visited = {current}
    path = [current]
    for step, action in enumerate(actions):
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError(f"Non-integer action at step {step}: {action!r}")
        if not (0 <= action < DIMENSION):
            raise ValueError(f"Out-of-range action at step {step}: {action}")
        nxt = current ^ (1 << action)
        if nxt in visited:
            raise ValueError(f"Repeated vertex at step {step}: {nxt}")
        for c in range(DIMENSION):
            nb = nxt ^ (1 << c)
            if nb in visited and nb != current:
                raise ValueError(f"Chord detected at step {step}: vertex {nxt} adjacent to earlier vertex {nb}")
        visited.add(nxt)
        path.append(nxt)
        current = nxt
    # Double-check pairwise Hamming distances independently
    # For every i, all neighbors of path[i] in visited must be ONLY path[i-1] and path[i+1]
    pos = {v: i for i, v in enumerate(path)}
    for i, v in enumerate(path):
        for c in range(DIMENSION):
            nb = v ^ (1 << c)
            if nb in pos:
                j = pos[nb]
                if abs(i - j) != 1:
                    raise ValueError(f"Independent chord check failed between idx {i} and {j}")
    return len(actions)

if __name__ == "__main__":
    # Self-test on known small valid/invalid snakes
    assert verify_snake([0, 1, 2, 0]) == 4
    try:
        verify_snake([0, 1, 0]) # chord (00 -> 01 -> 11 -> 10 adjacent to 00)
        raise AssertionError("Should have rejected chord!")
    except ValueError:
        pass
    try:
        verify_snake([0, 0]) # repeat
        raise AssertionError("Should have rejected repeat!")
    except ValueError:
        pass
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            data = json.load(f)
        if isinstance(data, list):
            data = data[0]["data"]
        elif "data" in data:
            data = data["data"]
        score = verify_snake(data["actions"])
        print(f"VERIFIED EXACTLY: score = {score} edges")
    else:
        print("Self-tests PASSED")
