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
#include <iostream>
#include <algorithm>

#define DIM 13
#define NVERT (1 << DIM) // 8192
#define NWORDS (NVERT / 64) // 128
#define HT_BITS 22
#define HT_SIZE (1 << HT_BITS)
#define HT_MASK (HT_SIZE - 1)

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

__constant__ uint64_t c_tmask[NWORDS]; // target neighbors mask for bridge mode (0 in end mode)
__constant__ uint64_t c_zseed;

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

__device__ __forceinline__ void set_bit(uint64_t* mask, int v) {
    mask[v >> 6] |= (1ULL << (v & 63));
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

struct WinRecord {
    int found;
    int best_edges;
    int parent_idx;
    int dir1; // move from parent to v
    int dir2; // for bridge mode: move from v to w in T_mask (then path[b])
};

// Stage 1a: Enumerate valid children + dedup in global hash table
__global__ void enumerate_children_kernel(
    int cur_B,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    const uint64_t* __restrict__ d_hash_cur,
    int bridge_mode,
    int step_s,
    int target_beat_edges,
    int max_cands,
    uint64_t* __restrict__ d_ht,
    int* __restrict__ d_num_cands,
    int* __restrict__ d_cand_parent,
    uint8_t* __restrict__ d_cand_dir,
    uint16_t* __restrict__ d_cand_head,
    uint8_t* __restrict__ d_cand_deg,
    uint64_t* __restrict__ d_cand_hash,
    WinRecord* __restrict__ d_win
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= cur_B) return;

    const uint64_t* blk = d_blk_cur + (size_t)s * NWORDS;
    int u = (int)d_head_cur[s];
    uint64_t base_h = d_hash_cur[s] ^ zhash_head(u);

    // Precompute delta hash for adding closed_neighborhood(u) to blk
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

        // Check immediate bridge completion: v -> w -> path[b] (edge count = step_s + 3)
        // Note: w must be in c_tmask and NOT in (blk | closed_neighborhood(u)).
        // Since Q13 is bipartite and v is adjacent to u, w = v ^ (1<<c) is adjacent to u ONLY if c == d (w == u).
        if (bridge_mode && (step_s + 3 > target_beat_edges)) {
            for (int c = 0; c < DIM; c++) {
                if (c == d) continue;
                int w = v ^ (1 << c);
                if (test_bit(c_tmask, w) && !test_bit(blk, w)) {
                    int prev_best = atomicMax(&d_win->best_edges, step_s + 3);
                    if (step_s + 3 > prev_best) {
                        d_win->found = 1;
                        d_win->parent_idx = s;
                        d_win->dir1 = d;
                        d_win->dir2 = c;
                    }
                }
            }
        }

        // Count valid continuing neighbors of v (deg_v)
        int deg_v = 0;
        #pragma unroll
        for (int c = 0; c < DIM; c++) {
            if (c == d) continue;
            int w = v ^ (1 << c);
            if (!test_bit(blk, w) && (!bridge_mode || !test_bit(c_tmask, w))) {
                deg_v++;
            }
        }

        // In end mode, even deg_v == 0 is a valid snake of length (L0 + step_s + 1);
        // keep deg_v == 0 only if we need to detect a win, or record win directly
        if (!bridge_mode && (step_s + 1 > target_beat_edges)) {
            int prev_best = atomicMax(&d_win->best_edges, step_s + 1);
            if (step_s + 1 > prev_best) {
                d_win->found = 1;
                d_win->parent_idx = s;
                d_win->dir1 = d;
                d_win->dir2 = -1;
            }
        }

        if (deg_v == 0) continue; // dead-end cannot continue further

        uint64_t ch = new_blk_h ^ zhash_head(v);
        if (ch == 0) ch = 1;

        // Deduplicate in open-addressed hash table (10 probes)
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
            d_cand_hash[idx] = ch;
        }
    }
}

// Stage 1c: Register-only Q13 Exact Bitset BFS scoring (1 warp = 32 threads per candidate)
__global__ void bfs_score_kernel(
    int num_cands,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    const int* __restrict__ d_cand_parent,
    const uint16_t* __restrict__ d_cand_head,
    const uint8_t* __restrict__ d_cand_deg,
    const uint64_t* __restrict__ d_cand_hash,
    int bridge_mode,
    int min_reach_needed,
    int w_reach,
    int w_bip,
    int w_deg,
    int w_jitter,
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

    const uint64_t* pblk = d_blk_cur + (size_t)parent * NWORDS;
    uint64_t b0 = pblk[lane];
    uint64_t b1 = pblk[lane + 32];
    uint64_t b2 = pblk[lane + 64];
    uint64_t b3 = pblk[lane + 96];

    // Add closed_neighborhood(u) to b0..b3 directly in registers
    // Word index for vertex x is x >> 6. Each lane owns words lane, lane+32, lane+64, lane+96.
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

    // Allowable vertices for continuing traversal: ~b & ~t
    uint64_t a0 = ~(b0 | t0);
    uint64_t a1 = ~(b1 | t1);
    uint64_t a2 = ~(b2 | t2);
    uint64_t a3 = ~(b3 | t3);

    // Seed BFS visited bitset with v (v is blocked in allow, then OR'd back each step)
    uint64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    {
        int wi = v >> 6;
        uint64_t bit = 1ULL << (v & 63);
        if (wi == lane) v0 = bit;
        else if (wi == lane + 32) v1 = bit;
        else if (wi == lane + 64) v2 = bit;
        else if (wi == lane + 96) v3 = bit;
    }

    // Bitset BFS in warp registers (exits early once frontier converges, cap 80 hops)
    for (int iter = 0; iter < 80; iter++) {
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

    // Check bridge reachability of unblocked target neighbors
    int t_reach = 1;
    if (bridge_mode) {
        uint64_t e0, e1, e2, e3;
        expand_q13(v0, v1, v2, v3, e0, e1, e2, e3);
        int th = __popcll(e0 & t0) + __popcll(e1 & t1) + __popcll(e2 & t2) + __popcll(e3 & t3);
        // warp sum
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) th += __shfl_down_sync(0xffffffff, th, off);
        t_reach = __shfl_sync(0xffffffff, th, 0);
    }

    // Compute exact reachable count AND bipartite even/odd parity counts
    // Even parity mask within word idx: popcount(idx) even -> 0x9669699669969669ULL else inverted
    const uint64_t EM = 0x9669699669969669ULL;
    uint64_t em0 = (__popc(lane) & 1) ? ~EM : EM;
    uint64_t em1 = (__popc(lane + 32) & 1) ? ~EM : EM;
    uint64_t em2 = (__popc(lane + 64) & 1) ? ~EM : EM;
    uint64_t em3 = (__popc(lane + 96) & 1) ? ~EM : EM;

    int ec = __popcll(v0 & em0) + __popcll(v1 & em1) + __popcll(v2 & em2) + __popcll(v3 & em3);
    int oc = __popcll(v0 & ~em0) + __popcll(v1 & ~em1) + __popcll(v2 & ~em2) + __popcll(v3 & ~em3);

    // Total unblocked free vertices
    int tot_a = __popcll(a0) + __popcll(a1) + __popcll(a2) + __popcll(a3);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ec += __shfl_down_sync(0xffffffff, ec, off);
        oc += __shfl_down_sync(0xffffffff, oc, off);
        tot_a += __shfl_down_sync(0xffffffff, tot_a, off);
    }

    if (lane == 0) {
        int reach = ec + oc;
        int bip = 2 * (ec < oc ? ec : oc) + (ec != oc ? 1 : 0);
        int32_t score;
        if (bridge_mode && (t_reach == 0 || reach < min_reach_needed || bip < min_reach_needed)) {
            score = -1000000000;
        } else if (!bridge_mode && (reach < min_reach_needed)) {
            score = -1000000000;
        } else {
            uint64_t h = d_cand_hash[warp_id];
            int jit = (w_jitter > 0) ? (int)((h ^ (h >> 27)) % (uint64_t)w_jitter) : 0;
            // Higher score = BETTER (we sort descending by negating or using greater)
            score = reach * w_reach + bip * w_bip - deg_v * w_deg + tot_a + jit;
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
    const uint64_t* __restrict__ d_cand_hash,
    const uint64_t* __restrict__ d_blk_cur,
    const uint16_t* __restrict__ d_head_cur,
    uint64_t* __restrict__ d_blk_nxt,
    uint16_t* __restrict__ d_head_nxt,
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

int main(int argc, char** argv) {
    // Usage:
    //   snake_gpu end <actions.txt> <out.txt> <cut_K> <reverse 0|1> <beam_B> <w_reach> <w_bip> <w_deg> <w_jitter> <seed>
    //   snake_gpu bridge <actions.txt> <out.txt> <pos_a> <pos_b> <beam_B> <w_reach> <w_bip> <w_deg> <w_jitter> <seed>
    if (argc < 12) {
        fprintf(stderr, "Usage: %s end|bridge <in> <out> <p1> <p2> <B> <w_reach> <w_bip> <w_deg> <w_jit> <seed>\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string in_path = argv[2];
    std::string out_path = argv[3];
    int p1 = atoi(argv[4]);
    int p2 = atoi(argv[5]);
    int B = atoi(argv[6]);
    int w_reach = atoi(argv[7]);
    int w_bip = atoi(argv[8]);
    int w_deg = atoi(argv[9]);
    int w_jit = atoi(argv[10]);
    uint64_t seed = strtoull(argv[11], nullptr, 10);

    bool bridge_mode = (mode == "bridge");

    std::vector<int> orig_acts = load_actions(in_path);
    int N = (int)orig_acts.size();
    if (!verify_host_snake(orig_acts)) {
        fprintf(stderr, "Input snake invalid!\n");
        return 1;
    }

    // Reverse if end mode with reverse=1
    bool reversed = (!bridge_mode && p2 == 1);
    std::vector<int> acts = orig_acts;
    if (reversed) std::reverse(acts.begin(), acts.end());

    // Build path vertices
    std::vector<int> path(N + 1);
    path[0] = 0;
    for (int i = 0; i < N; i++) path[i + 1] = path[i] ^ (1 << acts[i]);

    // Initialize Zobrist seed
    uint64_t zseed = seed ^ 0x123456789abcdef0ULL;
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

    // Build initial blocked mask & tmask
    uint64_t init_blk[NWORDS] = {0};
    uint64_t init_tmask[NWORDS] = {0};
    int start_head = 0;
    int target_beat_edges = 0; // beat strictly > this
    int max_steps = 0;

    int cut_K = p1, pos_a = p1, pos_b = p2;
    if (!bridge_mode) {
        int L0 = N - cut_K;
        if (L0 < 1 || L0 >= N) { fprintf(stderr, "Bad cut_K=%d\n", cut_K); return 1; }
        for (int i = 0; i < L0; i++) {
            int v = path[i];
            set_host_bit(init_blk, v);
            for (int c = 0; c < DIM; c++) set_host_bit(init_blk, v ^ (1 << c));
        }
        start_head = path[L0];
        target_beat_edges = cut_K; // need step_s + 1 > cut_K
        max_steps = cut_K + 80;
    } else {
        if (pos_a < 1 || pos_b >= N || pos_b - pos_a < 4) {
            fprintf(stderr, "Bad bridge [%d, %d]\n", pos_a, pos_b);
            return 1;
        }
        // Exterior = path[0..pos_a-1] U path[pos_b+1..N]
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
        start_head = path[pos_a];
        target_beat_edges = pos_b - pos_a; // need bridge length > pos_b - pos_a
        max_steps = (pos_b - pos_a) + 60;
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_tmask, init_tmask, sizeof(init_tmask)));

    uint64_t init_hash = h_zhash_head(start_head);
    for (int v = 0; v < NVERT; v++) {
        if (test_host_bit(init_blk, v)) init_hash ^= h_zhash_blk(v);
    }

    // Allocate GPU buffers
    int max_cands = B * 12;
    uint64_t *d_blk_cur, *d_blk_nxt, *d_hash_cur, *d_hash_nxt, *d_ht, *d_cand_hash;
    uint16_t *d_head_cur, *d_head_nxt, *d_cand_head;
    int *d_num_cands, *d_cand_parent;
    uint8_t *d_cand_dir, *d_cand_deg;
    int32_t *d_scores, *d_indices;
    uint32_t *d_hist;
    WinRecord *d_win;

    CUDA_CHECK(cudaMalloc(&d_blk_cur, (size_t)B * NWORDS * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_nxt, (size_t)B * NWORDS * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_head_cur, B * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_head_nxt, B * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_hash_cur, B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_hash_nxt, B * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ht, HT_SIZE * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_num_cands, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_parent, max_cands * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_cand_dir, max_cands * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_head, max_cands * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_deg, max_cands * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_hash, max_cands * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_scores, max_cands * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_indices, max_cands * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hist, (size_t)max_steps * B * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_win, sizeof(WinRecord)));

    // Initialize beam with single state
    CUDA_CHECK(cudaMemcpy(d_blk_cur, init_blk, NWORDS * sizeof(uint64_t), cudaMemcpyHostToDevice));
    uint16_t sh16 = (uint16_t)start_head;
    CUDA_CHECK(cudaMemcpy(d_head_cur, &sh16, sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hash_cur, &init_hash, sizeof(uint64_t), cudaMemcpyHostToDevice));

    WinRecord best_win = {0, target_beat_edges, -1, -1, -1};
    int best_win_step = -1;
    CUDA_CHECK(cudaMemcpy(d_win, &best_win, sizeof(WinRecord), cudaMemcpyHostToDevice));

    int cur_B = 1;
    int final_step = 0;

    for (int s = 0; s < max_steps && cur_B > 0; s++) {
        CUDA_CHECK(cudaMemset(d_ht, 0, HT_SIZE * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemset(d_num_cands, 0, sizeof(int)));

        int blocks_enum = (cur_B + 255) / 256;
        enumerate_children_kernel<<<blocks_enum, 256>>>(
            cur_B, d_blk_cur, d_head_cur, d_hash_cur,
            bridge_mode ? 1 : 0, s, best_win.best_edges, max_cands,
            d_ht, d_num_cands, d_cand_parent, d_cand_dir, d_cand_head, d_cand_deg, d_cand_hash,
            d_win
        );
        CUDA_CHECK(cudaGetLastError());

        int num_cands = 0;
        CUDA_CHECK(cudaMemcpy(&num_cands, d_num_cands, sizeof(int), cudaMemcpyDeviceToHost));
        if (num_cands > max_cands) num_cands = max_cands;

        WinRecord cur_win;
        CUDA_CHECK(cudaMemcpy(&cur_win, d_win, sizeof(WinRecord), cudaMemcpyDeviceToHost));
        if (cur_win.found && cur_win.best_edges > best_win.best_edges) {
            best_win = cur_win;
            best_win_step = s;
            int total_new_len = bridge_mode ? (N - (pos_b - pos_a) + best_win.best_edges) : ((N - cut_K) + best_win.best_edges);
            printf("improved: step=%d len=%d (+%d)\n", s, total_new_len, total_new_len - N);
            fflush(stdout);
        }

        if (num_cands == 0) break;

        int min_reach = bridge_mode ? std::max(1, best_win.best_edges - s) : 0;

        int warps_per_block = 4;
        int blocks_bfs = (num_cands + warps_per_block - 1) / warps_per_block;
        bfs_score_kernel<<<blocks_bfs, warps_per_block * 32>>>(
            num_cands, d_blk_cur, d_head_cur,
            d_cand_parent, d_cand_head, d_cand_deg, d_cand_hash,
            bridge_mode ? 1 : 0, min_reach,
            w_reach, w_bip, w_deg, w_jit,
            d_scores, d_indices
        );
        CUDA_CHECK(cudaGetLastError());

        // Sort descending by score
        thrust::sort_by_key(
            thrust::device,
            d_scores, d_scores + num_cands,
            d_indices,
            thrust::greater<int32_t>()
        );

        // Check how many valid (score > -500000000) candidates exist
        int next_B = std::min(B, num_cands);
        int32_t top_score = 0, last_score = 0;
        CUDA_CHECK(cudaMemcpy(&top_score, d_scores, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (top_score <= -500000000) break;

        CUDA_CHECK(cudaMemcpy(&last_score, d_scores + next_B - 1, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (last_score <= -500000000) {
            // binary search exact valid count on host via small copy or simple scan
            std::vector<int32_t> h_sc(next_B);
            CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scores, next_B * sizeof(int32_t), cudaMemcpyDeviceToHost));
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
            next_B, d_indices, d_cand_parent, d_cand_dir, d_cand_head, d_cand_hash,
            d_blk_cur, d_head_cur, d_blk_nxt, d_head_nxt, d_hash_nxt,
            d_hist + (size_t)s * B
        );
        CUDA_CHECK(cudaGetLastError());

        std::swap(d_blk_cur, d_blk_nxt);
        std::swap(d_head_cur, d_head_nxt);
        std::swap(d_hash_cur, d_hash_nxt);
        cur_B = next_B;
        final_step = s + 1;
    }

    if (best_win.found) {
        // Reconstruct winning path from d_hist
        std::vector<uint32_t> h_hist((size_t)(best_win_step + 1) * B);
        if (best_win_step > 0) {
            CUDA_CHECK(cudaMemcpy(h_hist.data(), d_hist, (size_t)best_win_step * B * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
        std::vector<int> seg_acts;
        if (bridge_mode) {
            // Reconstruct forward up to u_{best_win_step}, then dir1 -> v, then dir2 -> w, then edge(w, path[pos_b])
            std::vector<int> rev;
            int idx = best_win.parent_idx;
            for (int s = best_win_step - 1; s >= 0; s--) {
                uint32_t packed = h_hist[(size_t)s * B + idx];
                rev.push_back((int)(packed & 15));
                idx = (int)(packed >> 4);
            }
            std::reverse(rev.begin(), rev.end());
            rev.push_back(best_win.dir1);
            rev.push_back(best_win.dir2);
            // Compute w vertex and final move to path[pos_b]
            int cur = path[pos_a];
            for (int a : rev) cur ^= (1 << a);
            int diff = cur ^ path[pos_b];
            int last_dir = -1;
            for (int c = 0; c < DIM; c++) if (diff == (1 << c)) last_dir = c;
            if (last_dir < 0) {
                fprintf(stderr, "ERROR: bridge reconstruction mismatch! cur=%d target=%d\n", cur, path[pos_b]);
                return 2;
            }
            rev.push_back(last_dir);
            // Splice into acts
            std::vector<int> new_acts;
            new_acts.insert(new_acts.end(), acts.begin(), acts.begin() + pos_a);
            new_acts.insert(new_acts.end(), rev.begin(), rev.end());
            new_acts.insert(new_acts.end(), acts.begin() + pos_b, acts.end());
            if (!verify_host_snake(new_acts)) {
                fprintf(stderr, "ERROR: reconstructed bridge snake FAILED host verify!\n");
                return 2;
            }
            save_actions(out_path, new_acts);
            printf("SAVED VERIFIED BRIDGE SNAKE len=%zu -> %s\n", new_acts.size(), out_path.c_str());
        } else {
            std::vector<int> rev;
            rev.push_back(best_win.dir1);
            int idx = best_win.parent_idx;
            for (int s = best_win_step - 1; s >= 0; s--) {
                uint32_t packed = h_hist[(size_t)s * B + idx];
                rev.push_back((int)(packed & 15));
                idx = (int)(packed >> 4);
            }
            std::reverse(rev.begin(), rev.end());
            int L0 = N - cut_K;
            std::vector<int> new_acts(acts.begin(), acts.begin() + L0);
            new_acts.insert(new_acts.end(), rev.begin(), rev.end());
            if (reversed) std::reverse(new_acts.begin(), new_acts.end());
            if (!verify_host_snake(new_acts)) {
                fprintf(stderr, "ERROR: reconstructed end snake FAILED host verify!\n");
                return 2;
            }
            save_actions(out_path, new_acts);
            printf("SAVED VERIFIED END SNAKE len=%zu -> %s\n", new_acts.size(), out_path.c_str());
        }
    } else {
        int reached = bridge_mode ? final_step : ((N - cut_K) + final_step);
        printf("NO_WIN mode=%s p1=%d p2=%d B=%d reached_steps=%d (total=%d)\n",
               mode.c_str(), p1, p2, B, final_step, reached);
    }

    CUDA_CHECK(cudaFree(d_blk_cur));
    CUDA_CHECK(cudaFree(d_blk_nxt));
    CUDA_CHECK(cudaFree(d_head_cur));
    CUDA_CHECK(cudaFree(d_head_nxt));
    CUDA_CHECK(cudaFree(d_hash_cur));
    CUDA_CHECK(cudaFree(d_hash_nxt));
    CUDA_CHECK(cudaFree(d_ht));
    CUDA_CHECK(cudaFree(d_num_cands));
    CUDA_CHECK(cudaFree(d_cand_parent));
    CUDA_CHECK(cudaFree(d_cand_dir));
    CUDA_CHECK(cudaFree(d_cand_head));
    CUDA_CHECK(cudaFree(d_cand_deg));
    CUDA_CHECK(cudaFree(d_cand_hash));
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_indices));
    CUDA_CHECK(cudaFree(d_hist));
    CUDA_CHECK(cudaFree(d_win));
    return 0;
}
