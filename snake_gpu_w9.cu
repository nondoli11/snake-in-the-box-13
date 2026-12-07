#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <chrono>

#define DIM 13
#define NVERT (1 << DIM) // 8192
#define NWORDS (NVERT / 64) // 128
#define HT_BITS 23
#define HT_SIZE (1 << HT_BITS)
#define HT_MASK (HT_SIZE - 1)

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

__constant__ uint64_t c_tmask[NWORDS];    // target neighbors mask for bridge mode (0 in end mode)
__constant__ uint64_t c_origmask[NWORDS]; // original segment vertices (for novelty / neutral bridges)
__constant__ uint64_t c_zseed;
__constant__ int c_target_parity;         // parity of path[pos_b] in bridge mode

__device__ __forceinline__ uint64_t zhash_blk(int v) {
    uint64_t z = ((uint64_t)(v + 1) * 0x9e3779b97f4a7c15ULL) ^ c_zseed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ uint64_t zhash_head(int v) {
    uint64_t z = ((uint64_t)(v + 16385) * 0x9e3779b97f4a7c15ULL) ^ (c_zseed * 0x517cc1b727220a95ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ bool test_bit(const uint64_t* mask, int v) {
    return (mask[v >> 6] >> (v & 63)) & 1ULL;
}

__device__ __forceinline__ uint64_t exp6(uint64_t x) {
    uint64_t r = x;
    r |= ((x & 0x5555555555555555ULL) << 1) | ((x & 0xAAAAAAAAAAAAAAAAULL) >> 1);
    r |= ((x & 0x3333333333333333ULL) << 2) | ((x & 0xCCCCCCCCCCCCCCCCULL) >> 2);
    r |= ((x & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((x & 0xF0F0F0F0F0F0F0F0ULL) >> 4);
    r |= ((x & 0x00FF00FF00FF00FFULL) << 8) | ((x & 0xFF00FF00FF00FF00ULL) >> 8);
    r |= ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x & 0xFFFF0000FFFF0000ULL) >> 16);
    r |= (x << 32) | (x >> 32);
    return r;
}

// Expand 1 hop in Q13 across 4 registers per lane (lane 0..31 -> words lane + 32*k)
__device__ __forceinline__ void expand_q13(
    uint64_t v0, uint64_t v1, uint64_t v2, uint64_t v3,
    uint64_t &n0, uint64_t &n1, uint64_t &n2, uint64_t &n3
) {
    n0 = exp6(v0) | v1 | v2;
    n1 = exp6(v1) | v0 | v3;
    n2 = exp6(v2) | v3 | v0;
    n3 = exp6(v3) | v2 | v1;
    #pragma unroll
    for (int sh = 1; sh <= 16; sh <<= 1) {
        n0 |= __shfl_xor_sync(0xffffffff, v0, sh);
        n1 |= __shfl_xor_sync(0xffffffff, v1, sh);
        n2 |= __shfl_xor_sync(0xffffffff, v2, sh);
        n3 |= __shfl_xor_sync(0xffffffff, v3, sh);
    }
}

// Compute vertices having >=1 (s1) and >=2 (s2) neighbors in C across all 13 Q13 directions
__device__ __forceinline__ void count_deg2_q13(
    uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3,
    uint64_t &s1_0, uint64_t &s1_1, uint64_t &s1_2, uint64_t &s1_3,
    uint64_t &s2_0, uint64_t &s2_1, uint64_t &s2_2, uint64_t &s2_3
) {
    // d=11 (swap 0<->1, 2<->3) and d=12 (swap 0<->2, 1<->3)
    s1_0 = c1 | c2; s2_0 = c1 & c2;
    s1_1 = c0 | c3; s2_1 = c0 & c3;
    s1_2 = c3 | c0; s2_2 = c3 & c0;
    s1_3 = c2 | c1; s2_3 = c2 & c1;

    auto acc = [&](uint64_t n0, uint64_t n1, uint64_t n2, uint64_t n3) {
        s2_0 |= (s1_0 & n0); s1_0 |= n0;
        s2_1 |= (s1_1 & n1); s1_1 |= n1;
        s2_2 |= (s1_2 & n2); s1_2 |= n2;
        s2_3 |= (s1_3 & n3); s1_3 |= n3;
    };

    acc(((c0 & 0x5555555555555555ULL) << 1) | ((c0 & 0xAAAAAAAAAAAAAAAAULL) >> 1),
        ((c1 & 0x5555555555555555ULL) << 1) | ((c1 & 0xAAAAAAAAAAAAAAAAULL) >> 1),
        ((c2 & 0x5555555555555555ULL) << 1) | ((c2 & 0xAAAAAAAAAAAAAAAAULL) >> 1),
        ((c3 & 0x5555555555555555ULL) << 1) | ((c3 & 0xAAAAAAAAAAAAAAAAULL) >> 1));
    acc(((c0 & 0x3333333333333333ULL) << 2) | ((c0 & 0xCCCCCCCCCCCCCCCCULL) >> 2),
        ((c1 & 0x3333333333333333ULL) << 2) | ((c1 & 0xCCCCCCCCCCCCCCCCULL) >> 2),
        ((c2 & 0x3333333333333333ULL) << 2) | ((c2 & 0xCCCCCCCCCCCCCCCCULL) >> 2),
        ((c3 & 0x3333333333333333ULL) << 2) | ((c3 & 0xCCCCCCCCCCCCCCCCULL) >> 2));
    acc(((c0 & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((c0 & 0xF0F0F0F0F0F0F0F0ULL) >> 4),
        ((c1 & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((c1 & 0xF0F0F0F0F0F0F0F0ULL) >> 4),
        ((c2 & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((c2 & 0xF0F0F0F0F0F0F0F0ULL) >> 4),
        ((c3 & 0x0F0F0F0F0F0F0F0FULL) << 4) | ((c3 & 0xF0F0F0F0F0F0F0F0ULL) >> 4));
    acc(((c0 & 0x00FF00FF00FF00FFULL) << 8) | ((c0 & 0xFF00FF00FF00FF00ULL) >> 8),
        ((c1 & 0x00FF00FF00FF00FFULL) << 8) | ((c1 & 0xFF00FF00FF00FF00ULL) >> 8),
        ((c2 & 0x00FF00FF00FF00FFULL) << 8) | ((c2 & 0xFF00FF00FF00FF00ULL) >> 8),
        ((c3 & 0x00FF00FF00FF00FFULL) << 8) | ((c3 & 0xFF00FF00FF00FF00ULL) >> 8));
    acc(((c0 & 0x0000FFFF0000FFFFULL) << 16) | ((c0 & 0xFFFF0000FFFF0000ULL) >> 16),
        ((c1 & 0x0000FFFF0000FFFFULL) << 16) | ((c1 & 0xFFFF0000FFFF0000ULL) >> 16),
        ((c2 & 0x0000FFFF0000FFFFULL) << 16) | ((c2 & 0xFFFF0000FFFF0000ULL) >> 16),
        ((c3 & 0x0000FFFF0000FFFFULL) << 16) | ((c3 & 0xFFFF0000FFFF0000ULL) >> 16));
    acc((c0 << 32) | (c0 >> 32),
        (c1 << 32) | (c1 >> 32),
        (c2 << 32) | (c2 >> 32),
        (c3 << 32) | (c3 >> 32));

    #pragma unroll
    for (int sh = 1; sh <= 16; sh <<= 1) {
        acc(__shfl_xor_sync(0xffffffff, c0, sh),
            __shfl_xor_sync(0xffffffff, c1, sh),
            __shfl_xor_sync(0xffffffff, c2, sh),
            __shfl_xor_sync(0xffffffff, c3, sh));
    }
}

__device__ __forceinline__ uint64_t pack_win(int val, int parent_idx, int d1, int d2) {
    return ((uint64_t)(uint16_t)val << 48)
         | ((uint64_t)(uint32_t)parent_idx << 16)
         | ((uint64_t)(d1 & 15) << 4)
         | ((uint64_t)(d2 & 15));
}

struct WinRecord {
    int found;
    int best_edges;
    int parent_idx;
    int dir1;
    int dir2;
};

static inline WinRecord unpack_win(uint64_t p) {
    WinRecord r;
    r.best_edges = (int)(p >> 48);
    r.found = (r.best_edges > 0) ? 1 : 0;
    r.parent_idx = (int)((p >> 16) & 0xffffffffULL);
    r.dir1 = (int)((p >> 4) & 15ULL);
    int d2 = (int)(p & 15ULL);
    r.dir2 = (d2 == 15) ? -1 : d2;
    return r;
}

// Stage 1a: Enumerate valid children + dedup in global hash table
__global__ void enumerate_children_kernel(
    int cur_B,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    const uint64_t* __restrict__ d_hash_cur,
    const uint16_t* __restrict__ d_div_cur,
    int bridge_mode,
    int allow_tie,
    int orig_edges,
    int step_s,
    int target_beat_edges,
    int max_cands,
    uint64_t* __restrict__ d_ht,
    int* __restrict__ d_num_cands,
    int* __restrict__ d_cand_parent,
    uint8_t* __restrict__ d_cand_dir,
    uint16_t* __restrict__ d_cand_head,
    uint8_t* __restrict__ d_cand_deg,
    uint16_t* __restrict__ d_cand_div,
    uint64_t* __restrict__ d_cand_hash,
    unsigned long long* __restrict__ d_win_packed,
    unsigned long long* __restrict__ d_tie_packed
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= cur_B) return;

    const uint64_t* blk = d_blk_cur + (size_t)s * NWORDS;
    int u = (int)d_head_cur[s];
    int pdiv = (int)d_div_cur[s];
    uint64_t base_h = d_hash_cur[s] ^ zhash_head(u);

    uint64_t add_h = 0;
    if (!test_bit(blk, u)) add_h ^= zhash_blk(u);
    #pragma unroll
    for (int d = 0; d < DIM; d++) {
        int nb = u ^ (1 << d);
        if (!test_bit(blk, nb)) add_h ^= zhash_blk(nb);
    }
    uint64_t new_blk_h = base_h ^ add_h;

    for (int d = 0; d < DIM; d++) {
        int v = u ^ (1 << d);
        if (test_bit(blk, v)) continue;
        if (bridge_mode && test_bit(c_tmask, v)) continue;

        int div_v = pdiv + (test_bit(c_origmask, v) ? 0 : 1);

        if (bridge_mode) {
            int br_edges = step_s + 3;
            bool check_strict = (br_edges > target_beat_edges);
            bool check_tie = (allow_tie && br_edges == orig_edges);
            if (check_strict || check_tie) {
                for (int c = 0; c < DIM; c++) {
                    if (c == d) continue;
                    int w = v ^ (1 << c);
                    if (test_bit(c_tmask, w) && !test_bit(blk, w)) {
                        if (check_strict) {
                            atomicMax(d_win_packed, (unsigned long long)pack_win(br_edges, s, d, c));
                        } else if (check_tie) {
                            int div_w = div_v + (test_bit(c_origmask, w) ? 0 : 1);
                            if (div_w >= 1) {
                                atomicMax(d_tie_packed, (unsigned long long)pack_win(div_w, s, d, c));
                            }
                        }
                    }
                }
            }
        }

        int deg_v = 0;
        #pragma unroll
        for (int c = 0; c < DIM; c++) {
            if (c == d) continue;
            int w = v ^ (1 << c);
            if (!test_bit(blk, w) && (!bridge_mode || !test_bit(c_tmask, w))) {
                deg_v++;
            }
        }

        if (!bridge_mode && (step_s + 1 > target_beat_edges)) {
            atomicMax(d_win_packed, (unsigned long long)pack_win(step_s + 1, s, d, 15));
        } else if (!bridge_mode && allow_tie && (step_s + 1 == orig_edges) && div_v >= 1) {
            atomicMax(d_tie_packed, (unsigned long long)pack_win(div_v, s, d, 15));
        }

        if (deg_v == 0) continue;

        uint64_t ch = new_blk_h ^ zhash_head(v);
        if (ch == 0) ch = 1;

        uint32_t slot = (uint32_t)(ch ^ (ch >> 32)) & HT_MASK;
        bool unique = false;
        for (int p = 0; p < 10; p++) {
            unsigned long long old = atomicCAS((unsigned long long*)&d_ht[(slot + p) & HT_MASK], 0ULL, (unsigned long long)ch);
            if (old == 0ULL) { unique = true; break; }
            if (old == (unsigned long long)ch) { unique = false; break; }
        }
        if (!unique) continue;

        int idx = atomicAdd(d_num_cands, 1);
        if (idx < max_cands) {
            d_cand_parent[idx] = s;
            d_cand_dir[idx] = (uint8_t)d;
            d_cand_head[idx] = (uint16_t)v;
            d_cand_deg[idx] = (uint8_t)deg_v;
            d_cand_div[idx] = (uint16_t)div_v;
            d_cand_hash[idx] = ch;
        }
    }
}

// Stage 1c: Register-only Q13 Exact Bitset BFS + Iterated 2-Core Peeling (1 warp per candidate)
__global__ void bfs_score_kernel(
    int num_cands,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    const int* __restrict__ d_cand_parent,
    const uint16_t* __restrict__ d_cand_head,
    const uint8_t* __restrict__ d_cand_deg,
    const uint16_t* __restrict__ d_cand_div,
    const uint64_t* __restrict__ d_cand_hash,
    int bridge_mode,
    int use_2core,
    int min_reach_needed,
    int w_reach,
    int w_bip,
    int w_deg,
    int w_dead,
    int w_tot,
    int w_jitter,
    int w_novel,
    int32_t* __restrict__ d_scores,
    int32_t* __restrict__ d_indices
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= num_cands) return;

    int parent = d_cand_parent[warp_id];
    int u = (int)d_head_cur[parent];
    int v = (int)d_cand_head[warp_id];
    int deg_v = (int)d_cand_deg[warp_id];
    int div_v = (int)d_cand_div[warp_id];

    const uint64_t* pblk = d_blk_cur + (size_t)parent * NWORDS;
    uint64_t b0 = pblk[lane];
    uint64_t b1 = pblk[lane + 32];
    uint64_t b2 = pblk[lane + 64];
    uint64_t b3 = pblk[lane + 96];

    auto set_in_regs = [&](int x) {
        int wi = x >> 6;
        uint64_t bit = 1ULL << (x & 63);
        if (wi == lane) b0 |= bit;
        else if (wi == lane + 32) b1 |= bit;
        else if (wi == lane + 64) b2 |= bit;
        else if (wi == lane + 96) b3 |= bit;
    };
    set_in_regs(u);
    #pragma unroll
    for (int d = 0; d < DIM; d++) {
        set_in_regs(u ^ (1 << d));
    }

    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if (bridge_mode) {
        t0 = c_tmask[lane] & ~b0;
        t1 = c_tmask[lane + 32] & ~b1;
        t2 = c_tmask[lane + 64] & ~b2;
        t3 = c_tmask[lane + 96] & ~b3;
    }

    uint64_t a0 = ~(b0 | t0);
    uint64_t a1 = ~(b1 | t1);
    uint64_t a2 = ~(b2 | t2);
    uint64_t a3 = ~(b3 | t3);

    uint64_t vbit0 = 0, vbit1 = 0, vbit2 = 0, vbit3 = 0;
    {
        int wi = v >> 6;
        uint64_t bit = 1ULL << (v & 63);
        if (wi == lane) vbit0 = bit;
        else if (wi == lane + 32) vbit1 = bit;
        else if (wi == lane + 64) vbit2 = bit;
        else if (wi == lane + 96) vbit3 = bit;
    }
    uint64_t v0 = vbit0, v1 = vbit1, v2 = vbit2, v3 = vbit3;

    // Bitset BFS in warp registers (cap 256 hops, early exit on convergence)
    for (int iter = 0; iter < 256; iter++) {
        uint64_t n0, n1, n2, n3;
        expand_q13(v0, v1, v2, v3, n0, n1, n2, n3);
        n0 = (n0 & a0) | v0;
        n1 = (n1 & a1) | v1;
        n2 = (n2 & a2) | v2;
        n3 = (n3 & a3) | v3;
        int changed = ((n0 != v0) | (n1 != v1) | (n2 != v2) | (n3 != v3));
        v0 = n0; v1 = n1; v2 = n2; v3 = n3;
        if (!__any_sync(0xffffffff, changed)) break;
    }

    int t_reach = 1;
    uint64_t prot0 = vbit0, prot1 = vbit1, prot2 = vbit2, prot3 = vbit3;
    if (bridge_mode) {
        uint64_t e0, e1, e2, e3;
        expand_q13(v0, v1, v2, v3, e0, e1, e2, e3);
        int th = __popcll(e0 & t0) + __popcll(e1 & t1) + __popcll(e2 & t2) + __popcll(e3 & t3);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) th += __shfl_down_sync(0xffffffff, th, off);
        t_reach = __shfl_sync(0xffffffff, th, 0);

        if (t_reach > 0 && use_2core) {
            uint64_t ta0, ta1, ta2, ta3;
            expand_q13(t0, t1, t2, t3, ta0, ta1, ta2, ta3);
            prot0 |= (ta0 & v0);
            prot1 |= (ta1 & v1);
            prot2 |= (ta2 & v2);
            prot3 |= (ta3 & v3);
        }
    }

    // Exact 2-core peeling (sound hard bound in bridge mode, soft dead-end detector in end mode)
    uint64_t c0 = v0, c1 = v1, c2 = v2, c3 = v3;
    int dead_cnt = 0;
    if (use_2core && (!bridge_mode || t_reach > 0)) {
        int max_peel = bridge_mode ? 8 : 2;
        for (int it = 0; it < max_peel; it++) {
            uint64_t s1_0, s1_1, s1_2, s1_3, s2_0, s2_1, s2_2, s2_3;
            count_deg2_q13(c0, c1, c2, c3, s1_0, s1_1, s1_2, s1_3, s2_0, s2_1, s2_2, s2_3);
            uint64_t nc0 = c0 & (s2_0 | prot0);
            uint64_t nc1 = c1 & (s2_1 | prot1);
            uint64_t nc2 = c2 & (s2_2 | prot2);
            uint64_t nc3 = c3 & (s2_3 | prot3);
            int chg = (nc0 != c0) | (nc1 != c1) | (nc2 != c2) | (nc3 != c3);
            c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
            if (!__any_sync(0xffffffff, chg)) break;
        }
        dead_cnt = __popcll(v0 ^ c0) + __popcll(v1 ^ c1) + __popcll(v2 ^ c2) + __popcll(v3 ^ c3);
    }

    // In bridge mode, evaluate parity on 2-core C (exact superset of every valid bridge!);
    // in end mode, evaluate hard bound on full V_bfs (since end path may terminate in a tendril!)
    uint64_t r0 = bridge_mode ? c0 : v0;
    uint64_t r1 = bridge_mode ? c1 : v1;
    uint64_t r2 = bridge_mode ? c2 : v2;
    uint64_t r3 = bridge_mode ? c3 : v3;

    const uint64_t EM = 0x9669699669969669ULL;
    uint64_t em0 = (__popc(lane) & 1) ? ~EM : EM;
    uint64_t em1 = (__popc(lane + 32) & 1) ? ~EM : EM;
    uint64_t em2 = (__popc(lane + 64) & 1) ? ~EM : EM;
    uint64_t em3 = (__popc(lane + 96) & 1) ? ~EM : EM;

    int ec = __popcll(r0 & em0) + __popcll(r1 & em1) + __popcll(r2 & em2) + __popcll(r3 & em3);
    int oc = __popcll(r0 & ~em0) + __popcll(r1 & ~em1) + __popcll(r2 & ~em2) + __popcll(r3 & ~em3);
    int tot_a = __popcll(a0) + __popcll(a1) + __popcll(a2) + __popcll(a3);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ec += __shfl_down_sync(0xffffffff, ec, off);
        oc += __shfl_down_sync(0xffffffff, oc, off);
        tot_a += __shfl_down_sync(0xffffffff, tot_a, off);
        dead_cnt += __shfl_down_sync(0xffffffff, dead_cnt, off);
    }

    if (lane == 0) {
        int reach = ec + oc;
        int pv = __popc(v) & 1;
        int same = (pv == 0) ? ec : oc;
        int opp  = (pv == 0) ? oc : ec;
        int bip;
        if (bridge_mode) {
            if (pv == c_target_parity) {
                int m = (same - 1 < opp) ? (same - 1) : opp;
                bip = (m >= 0) ? (2 * m + 1) : 0;
            } else {
                int m = (same < opp) ? same : opp;
                bip = 2 * m;
            }
        } else {
            bip = (same > opp) ? (2 * opp + 1) : (2 * same);
        }

        int32_t score;
        if (bridge_mode && (t_reach == 0 || reach < min_reach_needed || bip < min_reach_needed)) {
            score = -1000000000;
        } else if (!bridge_mode && (reach < min_reach_needed || bip < min_reach_needed)) {
            score = -1000000000;
        } else {
            uint64_t h = d_cand_hash[warp_id];
            int jit = (w_jitter > 0) ? (int)((h ^ (h >> 27)) % (uint64_t)w_jitter) : 0;
            score = reach * w_reach + bip * w_bip - deg_v * w_deg - dead_cnt * w_dead
                  + tot_a * w_tot + div_v * w_novel + jit;
            if (bridge_mode && t_reach >= 2) score += 20;
        }
        d_scores[warp_id] = score;
        d_indices[warp_id] = warp_id;
    }
}

// Stage 1d: Materialize top next_B candidates into d_blk_nxt (1 warp per state)
__global__ void materialize_kernel(
    int next_B,
    const int32_t* __restrict__ d_sel_cands,
    const int* __restrict__ d_cand_parent,
    const uint8_t* __restrict__ d_cand_dir,
    const uint16_t* __restrict__ d_cand_head,
    const uint16_t* __restrict__ d_cand_div,
    const uint64_t* __restrict__ d_cand_hash,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    uint64_t* __restrict__ d_blk_nxt,
    uint16_t* __restrict__ d_head_nxt,
    uint16_t* __restrict__ d_div_nxt,
    uint64_t* __restrict__ d_hash_nxt,
    uint32_t* __restrict__ d_hist_row
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= next_B) return;

    int cid = d_sel_cands[warp_id];
    int parent = d_cand_parent[cid];
    int dir = (int)d_cand_dir[cid];
    int u = (int)d_head_cur[parent];
    int v = (int)d_cand_head[cid];

    const uint64_t* pblk = d_blk_cur + (size_t)parent * NWORDS;
    uint64_t* nblk = d_blk_nxt + (size_t)warp_id * NWORDS;

    uint64_t b0 = pblk[lane];
    uint64_t b1 = pblk[lane + 32];
    uint64_t b2 = pblk[lane + 64];
    uint64_t b3 = pblk[lane + 96];

    auto set_in_regs = [&](int x) {
        int wi = x >> 6;
        uint64_t bit = 1ULL << (x & 63);
        if (wi == lane) b0 |= bit;
        else if (wi == lane + 32) b1 |= bit;
        else if (wi == lane + 64) b2 |= bit;
        else if (wi == lane + 96) b3 |= bit;
    };
    set_in_regs(u);
    #pragma unroll
    for (int d = 0; d < DIM; d++) {
        set_in_regs(u ^ (1 << d));
    }

    nblk[lane] = b0;
    nblk[lane + 32] = b1;
    nblk[lane + 64] = b2;
    nblk[lane + 96] = b3;

    if (lane == 0) {
        d_head_nxt[warp_id] = (uint16_t)v;
        d_div_nxt[warp_id] = d_cand_div[cid];
        d_hash_nxt[warp_id] = d_cand_hash[cid];
        d_hist_row[warp_id] = ((uint32_t)parent << 4) | (uint32_t)dir;
    }
}

static std::vector<int> load_actions(const std::string& path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    std::vector<int> acts;
    int x;
    while (f >> x) acts.push_back(x);
    return acts;
}

static void save_actions(const std::string& path, const std::vector<int>& acts) {
    std::ofstream f(path);
    for (size_t i = 0; i < acts.size(); i++) {
        if (i) f << ' ';
        f << acts[i];
    }
    f << '\n';
}

static void set_host_bit(uint64_t* mask, int v) {
    mask[v >> 6] |= (1ULL << (v & 63));
}
static bool test_host_bit(const uint64_t* mask, int v) {
    return (mask[v >> 6] >> (v & 63)) & 1ULL;
}

static bool verify_host_snake(const std::vector<int>& acts) {
    uint64_t vis[NWORDS] = {0};
    int cur = 0;
    set_host_bit(vis, 0);
    for (size_t i = 0; i < acts.size(); i++) {
        int a = acts[i];
        if (a < 0 || a >= DIM) return false;
        int nxt = cur ^ (1 << a);
        if (test_host_bit(vis, nxt)) return false;
        for (int c = 0; c < DIM; c++) {
            int nb = nxt ^ (1 << c);
            if (nb != cur && test_host_bit(vis, nb)) return false;
        }
        set_host_bit(vis, nxt);
        cur = nxt;
    }
    return true;
}

struct GpuBufs {
    int max_B;
    int max_steps;
    int max_cands;
    uint64_t *d_blk_cur, *d_blk_nxt, *d_hash_cur, *d_hash_nxt, *d_ht, *d_cand_hash;
    uint16_t *d_head_cur, *d_head_nxt, *d_cand_head;
    uint16_t *d_div_cur, *d_div_nxt, *d_cand_div;
    int *d_num_cands, *d_cand_parent;
    uint8_t *d_cand_dir, *d_cand_deg;
    int32_t *d_scores, *d_indices;
    uint32_t *d_hist;
    unsigned long long *d_win_packed, *d_tie_packed;

    void alloc(int B_, int max_steps_) {
        max_B = B_;
        max_steps = max_steps_;
        max_cands = max_B * 12;
        CUDA_CHECK(cudaMalloc(&d_blk_cur, (size_t)max_B * NWORDS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_blk_nxt, (size_t)max_B * NWORDS * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_head_cur, max_B * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_head_nxt, max_B * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_div_cur, max_B * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_div_nxt, max_B * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_hash_cur, max_B * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_hash_nxt, max_B * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_ht, HT_SIZE * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_num_cands, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cand_parent, max_cands * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_cand_dir, max_cands * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_head, max_cands * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_div, max_cands * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_deg, max_cands * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_hash, max_cands * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_scores, max_cands * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_indices, max_cands * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hist, (size_t)max_steps * max_B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_win_packed, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_tie_packed, sizeof(unsigned long long)));
    }

    void free_all() {
        CUDA_CHECK(cudaFree(d_blk_cur));
        CUDA_CHECK(cudaFree(d_blk_nxt));
        CUDA_CHECK(cudaFree(d_head_cur));
        CUDA_CHECK(cudaFree(d_head_nxt));
        CUDA_CHECK(cudaFree(d_div_cur));
        CUDA_CHECK(cudaFree(d_div_nxt));
        CUDA_CHECK(cudaFree(d_hash_cur));
        CUDA_CHECK(cudaFree(d_hash_nxt));
        CUDA_CHECK(cudaFree(d_ht));
        CUDA_CHECK(cudaFree(d_num_cands));
        CUDA_CHECK(cudaFree(d_cand_parent));
        CUDA_CHECK(cudaFree(d_cand_dir));
        CUDA_CHECK(cudaFree(d_cand_head));
        CUDA_CHECK(cudaFree(d_cand_div));
        CUDA_CHECK(cudaFree(d_cand_deg));
        CUDA_CHECK(cudaFree(d_cand_hash));
        CUDA_CHECK(cudaFree(d_scores));
        CUDA_CHECK(cudaFree(d_indices));
        CUDA_CHECK(cudaFree(d_hist));
        CUDA_CHECK(cudaFree(d_win_packed));
        CUDA_CHECK(cudaFree(d_tie_packed));
    }
};

struct Job {
    bool bridge_mode;
    int p1, p2;
    int rev;        // 0 or 1 (works for BOTH end AND bridge!)
    int B;
    int allow_tie;  // 0=strict only, 1=save diverse tie if no strict win
    int use_2core;  // 0 or 1
    int w_reach, w_bip, w_deg, w_dead, w_tot, w_jit, w_novel;
    uint64_t seed;
    std::string tie_out; // optional path for tie output
};

static int run_single_job(
    GpuBufs& g,
    const std::vector<int>& orig_acts,
    const Job& job,
    std::vector<int>& out_acts,
    std::vector<int>& tie_acts,
    int& out_tie_div,
    int& out_final_step
) {
    int N = (int)orig_acts.size();
    int B = std::min(job.B, g.max_B);
    out_tie_div = 0;

    std::vector<int> acts = orig_acts;
    int pos_a = job.p1, pos_b = job.p2, cut_K = job.p1;
    bool reversed = (job.rev != 0);
    if (reversed) {
        std::reverse(acts.begin(), acts.end());
        if (job.bridge_mode) {
            int na = N - job.p2;
            int nb = N - job.p1;
            pos_a = na;
            pos_b = nb;
        }
    }

    std::vector<int> path(N + 1);
    path[0] = 0;
    for (int i = 0; i < N; i++) path[i + 1] = path[i] ^ (1 << acts[i]);

    uint64_t zseed = job.seed ^ 0x123456789abcdef0ULL;
    CUDA_CHECK(cudaMemcpyToSymbol(c_zseed, &zseed, sizeof(zseed)));
    auto h_zhash_blk = [&](int v) -> uint64_t {
        uint64_t z = ((uint64_t)(v + 1) * 0x9e3779b97f4a7c15ULL) ^ zseed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    auto h_zhash_head = [&](int v) -> uint64_t {
        uint64_t z = ((uint64_t)(v + 16385) * 0x9e3779b97f4a7c15ULL) ^ (zseed * 0x517cc1b727220a95ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

    uint64_t init_blk[NWORDS] = {0};
    uint64_t init_tmask[NWORDS] = {0};
    uint64_t init_origmask[NWORDS] = {0};
    int start_head = 0;
    int orig_edges = 0;
    int max_steps = 0;
    int target_parity = 0;

    if (!job.bridge_mode) {
        if (cut_K < 4 || cut_K >= N - 1) return 0;
        int L0 = N - cut_K;
        for (int i = 0; i < L0; i++) {
            int v = path[i];
            set_host_bit(init_blk, v);
            for (int c = 0; c < DIM; c++) set_host_bit(init_blk, v ^ (1 << c));
        }
        for (int i = L0 + 1; i <= N; i++) set_host_bit(init_origmask, path[i]);
        start_head = path[L0];
        orig_edges = cut_K;
        max_steps = std::min(g.max_steps, cut_K + 80);
    } else {
        pos_a = std::max(1, std::min(pos_a, N - 6));
        pos_b = std::max(pos_a + 4, std::min(pos_b, N - 1));
        for (int i = 0; i < pos_a; i++) {
            int v = path[i];
            set_host_bit(init_blk, v);
            for (int c = 0; c < DIM; c++) set_host_bit(init_blk, v ^ (1 << c));
        }
        for (int i = pos_b + 1; i <= N; i++) {
            int v = path[i];
            set_host_bit(init_blk, v);
            for (int c = 0; c < DIM; c++) set_host_bit(init_blk, v ^ (1 << c));
        }
        set_host_bit(init_blk, path[pos_a]);
        set_host_bit(init_blk, path[pos_b]);
        for (int c = 0; c < DIM; c++) {
            int w = path[pos_b] ^ (1 << c);
            if (!test_host_bit(init_blk, w)) set_host_bit(init_tmask, w);
        }
        for (int i = pos_a + 1; i < pos_b; i++) set_host_bit(init_origmask, path[i]);
        start_head = path[pos_a];
        orig_edges = pos_b - pos_a;
        max_steps = std::min(g.max_steps, orig_edges + 60);
        target_parity = __builtin_popcount(path[pos_b]) & 1;
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_tmask, init_tmask, sizeof(init_tmask)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_origmask, init_origmask, sizeof(init_origmask)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_target_parity, &target_parity, sizeof(target_parity)));

    uint64_t init_hash = h_zhash_head(start_head);
    for (int v = 0; v < NVERT; v++) {
        if (test_host_bit(init_blk, v)) init_hash ^= h_zhash_blk(v);
    }

    uint64_t *d_blk_cur = g.d_blk_cur, *d_blk_nxt = g.d_blk_nxt;
    uint16_t *d_head_cur = g.d_head_cur, *d_head_nxt = g.d_head_nxt;
    uint16_t *d_div_cur = g.d_div_cur, *d_div_nxt = g.d_div_nxt;
    uint64_t *d_hash_cur = g.d_hash_cur, *d_hash_nxt = g.d_hash_nxt;

    CUDA_CHECK(cudaMemcpy(d_blk_cur, init_blk, NWORDS * sizeof(uint64_t), cudaMemcpyHostToDevice));
    uint16_t sh16 = (uint16_t)start_head;
    uint16_t z16 = 0;
    CUDA_CHECK(cudaMemcpy(d_head_cur, &sh16, sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_div_cur, &z16, sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hash_cur, &init_hash, sizeof(uint64_t), cudaMemcpyHostToDevice));

    WinRecord best_win = {0, orig_edges, -1, -1, -1};
    WinRecord best_tie = {0, 0, -1, -1, -1};
    int best_win_step = -1;
    int best_tie_step = -1;
    unsigned long long init_win_p = ((unsigned long long)(uint16_t)orig_edges << 48);
    unsigned long long zero_p = 0ULL;
    CUDA_CHECK(cudaMemcpy(g.d_win_packed, &init_win_p, sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.d_tie_packed, &zero_p, sizeof(unsigned long long), cudaMemcpyHostToDevice));

    int cur_B = 1;
    int final_step = 0;

    for (int s = 0; s < max_steps && cur_B > 0; s++) {
        CUDA_CHECK(cudaMemset(g.d_ht, 0, HT_SIZE * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(g.d_num_cands, 0, sizeof(int)));

        int blocks_enum = (cur_B + 255) / 256;
        enumerate_children_kernel<<<blocks_enum, 256>>>(
            cur_B, d_blk_cur, d_head_cur, d_hash_cur, d_div_cur,
            job.bridge_mode ? 1 : 0, job.allow_tie, orig_edges, s, best_win.best_edges, g.max_cands,
            g.d_ht, g.d_num_cands, g.d_cand_parent, g.d_cand_dir, g.d_cand_head, g.d_cand_deg, g.d_cand_div, g.d_cand_hash,
            g.d_win_packed, g.d_tie_packed
        );
        CUDA_CHECK(cudaGetLastError());

        int num_cands = 0;
        CUDA_CHECK(cudaMemcpy(&num_cands, g.d_num_cands, sizeof(int), cudaMemcpyDeviceToHost));
        if (num_cands > g.max_cands) num_cands = g.max_cands;

        unsigned long long wp = 0;
        CUDA_CHECK(cudaMemcpy(&wp, g.d_win_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        WinRecord cur_win = unpack_win(wp);
        if (cur_win.best_edges > best_win.best_edges) {
            best_win = cur_win;
            best_win_step = s;
        }
        if (job.allow_tie && !best_win.found) {
            unsigned long long tp = 0;
            CUDA_CHECK(cudaMemcpy(&tp, g.d_tie_packed, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            WinRecord cur_tie = unpack_win(tp);
            if (cur_tie.found && cur_tie.best_edges > best_tie.best_edges) {
                best_tie = cur_tie;
                best_tie_step = s;
            }
        }

        if (num_cands == 0) break;

        int min_reach;
        if (job.bridge_mode) {
            // Total edges = s + L_v + 2.
            // Strict beat needs >= best_win.best_edges + 2 => L_v >= best_win.best_edges - s
            // Tie mode (while no strict win yet) allows == orig_edges => L_v >= orig_edges - s - 2
            if (job.allow_tie && !best_win.found) {
                min_reach = std::max(1, orig_edges - s - 2);
            } else {
                min_reach = std::max(1, best_win.best_edges - s);
            }
        } else {
            // Total edges = s + L_v.
            // Strict beat needs >= best_win.best_edges + 1 => L_v >= best_win.best_edges - s + 1
            if (job.allow_tie && !best_win.found) {
                min_reach = std::max(1, orig_edges - s);
            } else {
                min_reach = std::max(1, best_win.best_edges - s + 1);
            }
        }

        int warps_per_block = 4;
        int blocks_bfs = (num_cands + warps_per_block - 1) / warps_per_block;
        bfs_score_kernel<<<blocks_bfs, warps_per_block * 32>>>(
            num_cands, d_blk_cur, d_head_cur,
            g.d_cand_parent, g.d_cand_head, g.d_cand_deg, g.d_cand_div, g.d_cand_hash,
            job.bridge_mode ? 1 : 0, job.use_2core, min_reach,
            job.w_reach, job.w_bip, job.w_deg, job.w_dead, job.w_tot, job.w_jit, job.w_novel,
            g.d_scores, g.d_indices
        );
        CUDA_CHECK(cudaGetLastError());

        thrust::sort_by_key(
            thrust::device,
            g.d_scores, g.d_scores + num_cands,
            g.d_indices,
            thrust::greater<int32_t>()
        );

        int next_B = std::min(B, num_cands);
        int32_t top_score = 0, last_score = 0;
        CUDA_CHECK(cudaMemcpy(&top_score, g.d_scores, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (top_score <= -500000000) break;

        CUDA_CHECK(cudaMemcpy(&last_score, g.d_scores + next_B - 1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (last_score <= -500000000) {
            std::vector<int32_t> h_sc(next_B);
            CUDA_CHECK(cudaMemcpy(h_sc.data(), g.d_scores, next_B * sizeof(int32_t), cudaMemcpyDeviceToHost));
            int lo = 0, hi = next_B;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (h_sc[mid] > -500000000) lo = mid + 1; else hi = mid;
            }
            next_B = lo;
        }
        if (next_B == 0) break;

        int blocks_mat = (next_B + warps_per_block - 1) / warps_per_block;
        materialize_kernel<<<blocks_mat, warps_per_block * 32>>>(
            next_B, g.d_indices, g.d_cand_parent, g.d_cand_dir, g.d_cand_head, g.d_cand_div, g.d_cand_hash,
            d_blk_cur, d_head_cur, d_blk_nxt, d_head_nxt, d_div_nxt, d_hash_nxt,
            g.d_hist + (size_t)s * B
        );
        CUDA_CHECK(cudaGetLastError());

        std::swap(d_blk_cur, d_blk_nxt);
        std::swap(d_head_cur, d_head_nxt);
        std::swap(d_div_cur, d_div_nxt);
        std::swap(d_hash_cur, d_hash_nxt);
        cur_B = next_B;
        final_step = s + 1;
    }

    auto reconstruct = [&](const WinRecord& rec, int wstep, std::vector<int>& dst) -> bool {
        std::vector<uint32_t> h_hist((size_t)(wstep + 1) * B);
        if (wstep > 0) {
            CUDA_CHECK(cudaMemcpy(h_hist.data(), g.d_hist, (size_t)wstep * B * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        if (job.bridge_mode) {
            std::vector<int> rev;
            int idx = rec.parent_idx;
            for (int s = wstep - 1; s >= 0; s--) {
                uint32_t packed = h_hist[(size_t)s * B + idx];
                rev.push_back((int)(packed & 15));
                idx = (int)(packed >> 4);
            }
            std::reverse(rev.begin(), rev.end());
            rev.push_back(rec.dir1);
            rev.push_back(rec.dir2);
            int cur = path[pos_a];
            for (int a : rev) cur ^= (1 << a);
            int diff = cur ^ path[pos_b];
            int last_dir = -1;
            for (int c = 0; c < DIM; c++) if (diff == (1 << c)) last_dir = c;
            if (last_dir < 0) return false;
            rev.push_back(last_dir);
            dst.clear();
            dst.insert(dst.end(), acts.begin(), acts.begin() + pos_a);
            dst.insert(dst.end(), rev.begin(), rev.end());
            dst.insert(dst.end(), acts.begin() + pos_b, acts.end());
            if (reversed) std::reverse(dst.begin(), dst.end());
            return verify_host_snake(dst);
        } else {
            std::vector<int> rev;
            rev.push_back(rec.dir1);
            int idx = rec.parent_idx;
            for (int s = wstep - 1; s >= 0; s--) {
                uint32_t packed = h_hist[(size_t)s * B + idx];
                rev.push_back((int)(packed & 15));
                idx = (int)(packed >> 4);
            }
            std::reverse(rev.begin(), rev.end());
            int L0 = N - cut_K;
            dst.assign(acts.begin(), acts.begin() + L0);
            dst.insert(dst.end(), rev.begin(), rev.end());
            if (reversed) std::reverse(dst.begin(), dst.end());
            return verify_host_snake(dst);
        }
    };

    out_final_step = final_step;
    if (best_win.found) {
        if (reconstruct(best_win, best_win_step, out_acts)) {
            return (int)out_acts.size() - N;
        } else {
            fprintf(stderr, "ERROR: strict win failed verify!\n");
            return -1;
        }
    }
    if (job.allow_tie && best_tie.found) {
        if (reconstruct(best_tie, best_tie_step, tie_acts)) {
            out_tie_div = best_tie.best_edges;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    // Batch mode:
    //   snake_gpu_w9 batch <in.txt> <out_best.txt> <max_B> <max_steps> <jobs.txt>
    // Each line of jobs.txt:
    //   mode(bridge|end) p1 p2 rev B allow_tie use_2core w_reach w_bip w_deg w_dead w_tot w_jit w_novel seed [tie_out]
    if (argc < 7 || std::string(argv[1]) != "batch") {
        fprintf(stderr, "Usage: %s batch <in.txt> <out_best.txt> <max_B> <max_steps> <jobs.txt>\n", argv[0]);
        return 1;
    }
    std::string in_path = argv[2];
    std::string out_best = argv[3];
    int max_B = atoi(argv[4]);
    int max_steps = atoi(argv[5]);
    std::string jobs_path = argv[6];

    std::vector<int> cur_acts = load_actions(in_path);
    if (!verify_host_snake(cur_acts)) {
        fprintf(stderr, "Input snake invalid!\n");
        return 1;
    }

    std::ifstream jf(jobs_path);
    if (!jf) { fprintf(stderr, "Cannot open jobs file %s\n", jobs_path.c_str()); return 1; }
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(jf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string mode;
        Job j;
        if (!(iss >> mode >> j.p1 >> j.p2 >> j.rev >> j.B >> j.allow_tie >> j.use_2core
                  >> j.w_reach >> j.w_bip >> j.w_deg >> j.w_dead >> j.w_tot >> j.w_jit >> j.w_novel >> j.seed))
            continue;
        j.bridge_mode = (mode == "bridge");
        iss >> j.tie_out;
        jobs.push_back(j);
    }

    GpuBufs g;
    g.alloc(max_B, max_steps);

    auto t_start = std::chrono::steady_clock::now();
    int wins = 0;
    for (size_t ji = 0; ji < jobs.size(); ji++) {
        const Job& j = jobs[ji];
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> out_acts, tie_acts;
        int tie_div = 0, fstep = 0;
        int gain = run_single_job(g, cur_acts, j, out_acts, tie_acts, tie_div, fstep);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (gain > 0) {
            wins++;
            int old_len = (int)cur_acts.size();
            cur_acts = std::move(out_acts);
            save_actions(out_best, cur_acts);
            std::string snap = out_best + ".len" + std::to_string(cur_acts.size());
            save_actions(snap, cur_acts);
            printf("WIN [%zu/%zu] %s p1=%d p2=%d rev=%d B=%d 2c=%d w=(%d,%d,%d,%d,%d,%d,%d) s=%llu : %d -> %zu (+%d) [%.0f ms]\n",
                   ji + 1, jobs.size(), j.bridge_mode ? "bridge" : "end", j.p1, j.p2, j.rev, j.B, j.use_2core,
                   j.w_reach, j.w_bip, j.w_deg, j.w_dead, j.w_tot, j.w_jit, j.w_novel,
                   (unsigned long long)j.seed, old_len, cur_acts.size(), gain, ms);
            fflush(stdout);
        } else {
            if (tie_div > 0 && !j.tie_out.empty() && !tie_acts.empty()) {
                save_actions(j.tie_out, tie_acts);
            }
            if (jobs.size() <= 30 || (ji + 1) % 10 == 0 || tie_div > 0 || ji + 1 == jobs.size()) {
                printf("job [%zu/%zu] %s [%d,%d] rev=%d B=%d 2c=%d cur=%zu fstep=%d tie_div=%d [%.0f ms]\n",
                       ji + 1, jobs.size(), j.bridge_mode ? "bridge" : "end", j.p1, j.p2, j.rev, j.B, j.use_2core,
                       cur_acts.size(), fstep, tie_div, ms);
                fflush(stdout);
            }
        }
    }
    double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("BATCH DONE: jobs=%zu wins=%d final_len=%zu elapsed=%.2fs\n", jobs.size(), wins, cur_acts.size(), tot_s);

    g.free_all();
    return 0;
}
