// Native CUDA kernels for GLM-5.3-Flash (`glm5_next`):
//   - 4-stream mHC (Sinkhorn-20 + unweighted mean HyperHead)
//   - KDA linear attention (causal depthwise conv1d + SiLU, per-k_dim exponential decay, sigmoid-gated RMSNorm)
//   - NoPE MLA (absorbed Q/V projections, sparse/dense MQA over 512-d latent KV)
//   - DSA indexer with 4-token learned key-pool compression (`index_kpool=4`) + persistent tail
//   - Clamped SwiGLU (`swiglu_limit=10.0`) & FP32 sigmoid MoE router with `e_score_correction_bias`

#include "inkling2_common.cuh"

// ============================================================================
// ABI-verified C mirror structs (must match `crates/cuda/src/params.rs`)
// ============================================================================

struct Glm5EmbedArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    bf16_t* streams_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t vocab_size;
    int32_t _pad;
};
static_assert(sizeof(Glm5EmbedArgs) == 40, "Glm5EmbedArgs layout");

struct Glm5NormArgs {
    const bf16_t* inp;
    const bf16_t* weight;
    const bf16_t* bias;
    bf16_t* out;
    int32_t rows;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Glm5NormArgs) == 48, "Glm5NormArgs layout");

struct Glm5KvWriteArgs {
    const bf16_t* src;
    bf16_t* cache;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t kv_rank;
    int32_t _pad;
};
static_assert(sizeof(Glm5KvWriteArgs) == 40, "Glm5KvWriteArgs layout");

struct Glm5RouterLogitsArgs {
    const bf16_t* x;
    const float* router_w;
    float* logits_out;
    int32_t num_tokens;
    int32_t n_experts;
    int32_t dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5RouterLogitsArgs) == 40, "Glm5RouterLogitsArgs layout");

struct Glm5MoeGateUpArgs {
    const bf16_t* x;
    const int32_t* topk_idx;
    const uint8_t* gate_codes;
    const uint8_t* gate_params;
    const float* gate_scales;
    const uint8_t* up_codes;
    const uint8_t* up_params;
    const float* up_scales;
    bf16_t* mid_out;
    int32_t num_tokens;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    int32_t is_nvfp4;
    float limit;
};
static_assert(sizeof(Glm5MoeGateUpArgs) == 96, "Glm5MoeGateUpArgs layout");

struct Glm5MoeDownArgs {
    const bf16_t* mid;
    const int32_t* topk_idx;
    const float* topk_w;
    const uint8_t* down_codes;
    const uint8_t* down_params;
    const float* down_scales;
    const bf16_t* shared_out;
    bf16_t* out;
    int32_t num_tokens;
    int32_t top_k;
    int32_t dim;
    int32_t inter_local;
    int32_t is_nvfp4;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeDownArgs) == 88, "Glm5MoeDownArgs layout");

struct Glm5ArgmaxArgs {
    const float* logits;
    float* out_val;
    int32_t* out_idx;
    int32_t vocab_local;
    int32_t vocab_start;
};
static_assert(sizeof(Glm5ArgmaxArgs) == 32, "Glm5ArgmaxArgs layout");

struct Glm5MhcPrepArgs {
    const bf16_t* streams;
    const float* fn_w;
    const float* base;
    const float* scale;
    const bf16_t* ln_w;
    float* post_out;
    float* comb_out;
    bf16_t* normed_out;
    int32_t num_tokens;
    int32_t dim;
    int32_t sinkhorn_iters;
    int32_t _pad;
    float hc_eps;
    float rms_eps;
};
static_assert(sizeof(Glm5MhcPrepArgs) == 88, "Glm5MhcPrepArgs layout");

struct Glm5MhcCombineArgs {
    bf16_t* streams;
    const bf16_t* sub_out;
    const float* post;
    const float* comb;
    int32_t num_tokens;
    int32_t dim;
};
static_assert(sizeof(Glm5MhcCombineArgs) == 40, "Glm5MhcCombineArgs layout");

struct Glm5MhcHeadArgs {
    const bf16_t* streams;
    const bf16_t* norm_w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t dim;
    float eps;
    int32_t _pad;
};
static_assert(sizeof(Glm5MhcHeadArgs) == 40, "Glm5MhcHeadArgs layout");

struct Glm5KdaConvArgs {
    const bf16_t* q_in;
    const bf16_t* k_in;
    const bf16_t* v_in;
    const float* conv_w;
    float* conv_state;
    float* q_out;
    float* k_out;
    float* v_out;
    int32_t num_tokens;
    int32_t qkv_local;
};
static_assert(sizeof(Glm5KdaConvArgs) == 72, "Glm5KdaConvArgs layout");

struct Glm5KdaForgetArgs {
    const bf16_t* fb_in;
    const float* dt_bias;
    const float* a_log;
    const bf16_t* b_in;
    float* g_out;
    float* beta_out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    float lower_bound;
};
static_assert(sizeof(Glm5KdaForgetArgs) == 64, "Glm5KdaForgetArgs layout");

struct Glm5KdaRecurArgs {
    const float* q;
    const float* k;
    const float* v;
    const float* g;
    const float* beta;
    float* state;
    float* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KdaRecurArgs) == 72, "Glm5KdaRecurArgs layout");

struct Glm5KdaOutNormArgs {
    const float* x;
    const bf16_t* gate;
    const float* norm_w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    float eps;
};
static_assert(sizeof(Glm5KdaOutNormArgs) == 48, "Glm5KdaOutNormArgs layout");

struct Glm5KpoolCompressArgs {
    const bf16_t* k_in;
    const bf16_t* gate_in;
    const float* ape;
    float* tail_k;
    float* tail_g;
    bf16_t* k_pool;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t head_dim;
    int32_t _pad;
};
static_assert(sizeof(Glm5KpoolCompressArgs) == 72, "Glm5KpoolCompressArgs layout");

struct Glm5DsaScoreTopkArgs {
    const bf16_t* q_idx;
    const bf16_t* weights_in;
    const bf16_t* k_pool;
    float* scores_scratch;
    int32_t* topk_out;
    int32_t* sel_counts;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t head_dim;
    int32_t topk_tokens;
    int32_t max_groups;
    int32_t always_select_tail;
    int32_t _pad;
};
static_assert(sizeof(Glm5DsaScoreTopkArgs) == 88, "Glm5DsaScoreTopkArgs layout");

struct Glm5MlaAbsorbArgs {
    const bf16_t* inp;
    const bf16_t* w;
    bf16_t* out;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t in_dim;
    int32_t out_dim;
};
static_assert(sizeof(Glm5MlaAbsorbArgs) == 40, "Glm5MlaAbsorbArgs layout");

struct Glm5MlaAttnArgs {
    const bf16_t* q_abs;
    const bf16_t* c_kv;
    const int32_t* topk_idx;
    const int32_t* sel_counts;
    bf16_t* out_lat;
    const int32_t* pos_ptr;
    int32_t start_pos;
    int32_t num_tokens;
    int32_t n_heads;
    int32_t kv_rank;
    int32_t max_sel;
    float scale;
};
static_assert(sizeof(Glm5MlaAttnArgs) == 72, "Glm5MlaAttnArgs layout");

struct Glm5ClampedSwigluArgs {
    const bf16_t* gate;
    const bf16_t* up;
    bf16_t* out;
    int32_t n_elems;
    float limit;
};
static_assert(sizeof(Glm5ClampedSwigluArgs) == 32, "Glm5ClampedSwigluArgs layout");

struct Glm5MoeRouterArgs {
    const float* logits;
    const float* bias;
    int32_t* topk_idx;
    float* topk_w;
    int32_t num_tokens;
    int32_t n_experts;
    int32_t top_k;
    int32_t norm_topk_prob;
    float scaling_factor;
    int32_t _pad;
};
static_assert(sizeof(Glm5MoeRouterArgs) == 56, "Glm5MoeRouterArgs layout");

// ============================================================================
// Device helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(bf16_t x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ bf16_t f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float glm5_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float glm5_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = glm5_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < n_warps) ? smem[lane] : 0.0f;
        x = glm5_warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float glm5_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1. mHC kernels (4 streams, Sinkhorn-20)
// ============================================================================

extern "C" __global__ void glm5_mhc_prep_f32(Glm5MhcPrepArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;
    int flat_d = 4 * d;
    const bf16_t* s_ptr = a.streams + (size_t)tok * flat_d;

    __shared__ float smem[32];
    __shared__ float s_proj[24];
    __shared__ float s_pre[4];

    // 1. Unweighted RMSNorm over flattened [4 * D]
    float ss = 0.0f;
    for (int i = tid; i < flat_d; i += bdim) {
        float v = bf16_to_f32(s_ptr[i]);
        ss += v * v;
    }
    float total_ss = glm5_block_sum(ss, smem);
    float inv_rms = rsqrtf(total_ss / (float)flat_d + a.rms_eps);

    // 2. Linear projection fn_w [24, 4*D]
    for (int r = 0; r < 24; ++r) {
        const float* w_row = a.fn_w + (size_t)r * flat_d;
        float acc = 0.0f;
        for (int i = tid; i < flat_d; i += bdim) {
            acc += (bf16_to_f32(s_ptr[i]) * inv_rms) * w_row[i];
        }
        float dot = glm5_block_sum(acc, smem);
        if (tid == 0) s_proj[r] = dot;
    }
    __syncthreads();

    // 3. pre, post, comb + Sinkhorn-20
    if (tid == 0) {
        float sc_pre = a.scale[0];
        float sc_post = a.scale[1];
        float sc_comb = a.scale[2];
        float* post_dst = a.post_out + (size_t)tok * 4;
        float* comb_dst = a.comb_out + (size_t)tok * 16;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_pre[i] = glm5_sigmoid(s_proj[i] * sc_pre + a.base[i]) + a.hc_eps;
            post_dst[i] = 2.0f * glm5_sigmoid(s_proj[4 + i] * sc_post + a.base[4 + i]);
        }

        float comb[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = s_proj[8 + r * 4 + c] * sc_comb + a.base[8 + r * 4 + c];
                comb[r][c] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = expf(comb[r][c] - mx);
                sum += comb[r][c];
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb[r][c] = comb[r][c] / sum + a.hc_eps;
            }
        }
        // Sinkhorn-Knopp: col norm first, then (iters - 1) x (row norm, col norm)
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
            float inv = 1.0f / s;
            comb[0][c] *= inv;
            comb[1][c] *= inv;
            comb[2][c] *= inv;
            comb[3][c] *= inv;
        }
        for (int it = 0; it < a.sinkhorn_iters - 1; ++it) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float s = comb[r][0] + comb[r][1] + comb[r][2] + comb[r][3] + a.hc_eps;
                float inv = 1.0f / s;
                comb[r][0] *= inv;
                comb[r][1] *= inv;
                comb[r][2] *= inv;
                comb[r][3] *= inv;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = comb[0][c] + comb[1][c] + comb[2][c] + comb[3][c] + a.hc_eps;
                float inv = 1.0f / s;
                comb[0][c] *= inv;
                comb[1][c] *= inv;
                comb[2][c] *= inv;
                comb[3][c] *= inv;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                comb_dst[r * 4 + c] = comb[r][c];
            }
        }
    }
    __syncthreads();

    // 4. Collapse 4 streams -> bf16 + RMSNorm
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    bf16_t* out_ptr = a.normed_out + (size_t)tok * d;
    float css = 0.0f;
    for (int j = tid; j < d; j += bdim) {
        float cval = p0 * bf16_to_f32(s_ptr[0 * d + j])
                   + p1 * bf16_to_f32(s_ptr[1 * d + j])
                   + p2 * bf16_to_f32(s_ptr[2 * d + j])
                   + p3 * bf16_to_f32(s_ptr[3 * d + j]);
        bf16_t cb = f32_to_bf16(cval);
        out_ptr[j] = cb;
        float cf = bf16_to_f32(cb);
        css += cf * cf;
    }
    float total_css = glm5_block_sum(css, smem);
    float cinv = rsqrtf(total_css / (float)d + a.rms_eps);
    for (int j = tid; j < d; j += bdim) {
        float cf = bf16_to_f32(out_ptr[j]);
        float n = bf16_to_f32(f32_to_bf16(cf * cinv));
        out_ptr[j] = f32_to_bf16(n * bf16_to_f32(a.ln_w[j]));
    }
}

extern "C" __global__ void glm5_mhc_combine_bf16(Glm5MhcCombineArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;

    __shared__ float s_post[4];
    __shared__ float s_comb[16];
    if (tid < 4) s_post[tid] = a.post[(size_t)tok * 4 + tid];
    if (tid < 16) s_comb[tid] = a.comb[(size_t)tok * 16 + tid];
    __syncthreads();

    bf16_t* s_ptr = a.streams + (size_t)tok * 4 * d;
    const bf16_t* y_ptr = a.sub_out + (size_t)tok * d;

    for (int j = tid; j < d; j += bdim) {
        float x0 = bf16_to_f32(s_ptr[0 * d + j]);
        float x1 = bf16_to_f32(s_ptr[1 * d + j]);
        float x2 = bf16_to_f32(s_ptr[2 * d + j]);
        float x3 = bf16_to_f32(s_ptr[3 * d + j]);
        float y = bf16_to_f32(y_ptr[j]);

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            // comb.T @ residual: sum_r comb[r, s] * x[r]
            float v = s_post[s] * y
                    + s_comb[0 * 4 + s] * x0
                    + s_comb[1 * 4 + s] * x1
                    + s_comb[2 * 4 + s] * x2
                    + s_comb[3 * 4 + s] * x3;
            s_ptr[s * d + j] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ void glm5_mhc_head_mean_rmsnorm(Glm5MhcHeadArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int d = a.dim;

    __shared__ float smem[32];
    const bf16_t* s_ptr = a.streams + (size_t)tok * 4 * d;
    bf16_t* out_ptr = a.out + (size_t)tok * d;

    float ss = 0.0f;
    for (int j = tid; j < d; j += bdim) {
        float m = 0.25f * (bf16_to_f32(s_ptr[0 * d + j])
                         + bf16_to_f32(s_ptr[1 * d + j])
                         + bf16_to_f32(s_ptr[2 * d + j])
                         + bf16_to_f32(s_ptr[3 * d + j]));
        ss += m * m;
    }
    float total_ss = glm5_block_sum(ss, smem);
    float inv = rsqrtf(total_ss / (float)d + a.eps);
    for (int j = tid; j < d; j += bdim) {
        float m = 0.25f * (bf16_to_f32(s_ptr[0 * d + j])
                         + bf16_to_f32(s_ptr[1 * d + j])
                         + bf16_to_f32(s_ptr[2 * d + j])
                         + bf16_to_f32(s_ptr[3 * d + j]));
        out_ptr[j] = f32_to_bf16(m * inv * bf16_to_f32(a.norm_w[j]));
    }
}

// ============================================================================
// 2. KDA linear attention kernels
// ============================================================================

extern "C" __global__ void glm5_kda_conv_silu(Glm5KdaConvArgs a) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int total_ch = 3 * a.qkv_local;
    if (ch >= total_ch) return;

    int part = ch / a.qkv_local;
    int c = ch - part * a.qkv_local;
    const bf16_t* src = (part == 0) ? a.q_in : ((part == 1) ? a.k_in : a.v_in);
    float* dst = (part == 0) ? a.q_out : ((part == 1) ? a.k_out : a.v_out);

    const float* w = a.conv_w + (size_t)ch * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* st = a.conv_state + (size_t)ch * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        float x = bf16_to_f32(src[(size_t)tok * a.qkv_local + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        dst[(size_t)tok * a.qkv_local + c] = acc * glm5_sigmoid(acc);
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

extern "C" __global__ void glm5_kda_forget_gate(Glm5KdaForgetArgs a) {
    int th = blockIdx.x;
    int total_th = a.num_tokens * a.n_heads;
    if (th >= total_th) return;
    int tok = th / a.n_heads;
    int h = th - tok * a.n_heads;
    int j = threadIdx.x;
    if (j >= a.head_dim) return;

    int idx = h * a.head_dim + j;
    size_t off = (size_t)tok * (a.n_heads * a.head_dim) + idx;
    float decay = expf(a.a_log[h]);
    float raw = bf16_to_f32(a.fb_in[off]) + a.dt_bias[idx];
    a.g_out[off] = a.lower_bound * glm5_sigmoid(decay * raw);

    if (j == 0) {
        a.beta_out[(size_t)tok * a.n_heads + h] = glm5_sigmoid(bf16_to_f32(a.b_in[(size_t)tok * a.n_heads + h]));
    }
}

__device__ void glm5_kda_recur_impl(const Glm5KdaRecurArgs& a) {
    int h = blockIdx.x;
    if (h >= a.n_heads) return;
    int v = threadIdx.x;
    int hd = a.head_dim;
    if (v >= hd) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_eg[128];
    __shared__ float smem[32];

    float* S = a.state + (size_t)h * hd * hd;
    float q_scale = rsqrtf((float)hd);

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        size_t off = (size_t)tok * (a.n_heads * hd) + (size_t)h * hd;
        float qv = a.q[off + v];
        float kv = a.k[off + v];
        float vv = a.v[off + v];
        float gv = a.g[off + v];
        float beta = a.beta[(size_t)tok * a.n_heads + h];

        float q_ss = glm5_block_sum(qv * qv, smem);
        float k_ss = glm5_block_sum(kv * kv, smem);
        s_q[v] = (qv * rsqrtf(q_ss + 1e-6f)) * q_scale;
        s_k[v] = kv * rsqrtf(k_ss + 1e-6f);
        s_eg[v] = expf(gv);
        __syncthreads();

        // Pass 1: kv_mem[v] = sum_k (S[k, v] * exp(g[k])) * k[k]
        float kv_mem = 0.0f;
        for (int k = 0; k < hd; ++k) {
            kv_mem += (S[k * hd + v] * s_eg[k]) * s_k[k];
        }
        float delta = (vv - kv_mem) * beta;

        // Pass 2: update S[k, v] and accumulate out[v] = sum_k S_new[k, v] * q[k]
        float out_v = 0.0f;
        for (int k = 0; k < hd; ++k) {
            float s_new = S[k * hd + v] * s_eg[k] + s_k[k] * delta;
            S[k * hd + v] = s_new;
            out_v += s_new * s_q[k];
        }
        a.out[off + v] = out_v;
        __syncthreads();
    }
}

extern "C" __global__ void glm5_kda_step_m1(Glm5KdaRecurArgs a) {
    glm5_kda_recur_impl(a);
}

extern "C" __global__ void glm5_kda_prefill(Glm5KdaRecurArgs a) {
    glm5_kda_recur_impl(a);
}

extern "C" __global__ void glm5_kda_out_norm_gate(Glm5KdaOutNormArgs a) {
    int th = blockIdx.x;
    int total_th = a.num_tokens * a.n_heads;
    if (th >= total_th) return;
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (j >= hd) return;

    __shared__ float smem[32];
    size_t off = (size_t)th * hd;
    float xv = a.x[off + j];
    float total_ss = glm5_block_sum(xv * xv, smem);
    float inv = rsqrtf(total_ss / (float)hd + a.eps);
    float g = glm5_sigmoid(bf16_to_f32(a.gate[off + j]));
    a.out[off + j] = f32_to_bf16((xv * inv * a.norm_w[j]) * g);
}

// ============================================================================
// 3. DSA kpool=4 compression & scoring + NoPE MLA absorbed attention
// ============================================================================

extern "C" __global__ void glm5_dsa_kpool_compress(Glm5KpoolCompressArgs a) {
    int j = threadIdx.x;
    int hd = a.head_dim;
    if (j >= hd) return;

    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    float ape0 = a.ape[0 * hd + j];
    float ape1 = a.ape[1 * hd + j];
    float ape2 = a.ape[2 * hd + j];
    float ape3 = a.ape[3 * hd + j];

    for (int tok = 0; tok < a.num_tokens; ++tok) {
        int pos = p0 + tok;
        int rem = pos & 3;
        float kv = bf16_to_f32(a.k_in[(size_t)tok * hd + j]);
        float gv = bf16_to_f32(a.gate_in[(size_t)tok * hd + j]);
        if (rem < 3) {
            a.tail_k[(size_t)rem * hd + j] = kv;
            a.tail_g[(size_t)rem * hd + j] = gv;
        } else {
            float k0 = a.tail_k[0 * hd + j];
            float k1 = a.tail_k[1 * hd + j];
            float k2 = a.tail_k[2 * hd + j];
            float l0 = a.tail_g[0 * hd + j] + ape0;
            float l1 = a.tail_g[1 * hd + j] + ape1;
            float l2 = a.tail_g[2 * hd + j] + ape2;
            float l3 = gv + ape3;
            float mx = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            float e0 = expf(l0 - mx);
            float e1 = expf(l1 - mx);
            float e2 = expf(l2 - mx);
            float e3 = expf(l3 - mx);
            float inv = 1.0f / (e0 + e1 + e2 + e3);
            float out = (e0 * k0 + e1 * k1 + e2 * k2 + e3 * kv) * inv;
            int grp = pos >> 2;
            a.k_pool[(size_t)grp * hd + j] = f32_to_bf16(out);
        }
    }
}

extern "C" __global__ void glm5_dsa_score_topk(Glm5DsaScoreTopkArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_complete = (q_pos + 1) >> 2;
    int tail_start = n_complete << 2;
    int tail_len = (q_pos + 1) - tail_start;
    int k_groups = a.topk_tokens >> 2;
    int max_sel = a.topk_tokens + 3;
    int* dst = a.topk_out + (size_t)tok * max_sel;

    // Fast path: all complete groups fit within topk budget -> select all [0..=q_pos]
    if (n_complete <= k_groups) {
        int n_sel = a.always_select_tail ? (q_pos + 1) : tail_start;
        for (int i = tid; i < n_sel; i += bdim) {
            dst[i] = i;
        }
        if (tid == 0) a.sel_counts[tok] = n_sel;
        return;
    }

    // Score each complete group g in [0, n_complete)
    float* sc_row = a.scores_scratch + (size_t)tok * a.max_groups;
    const bf16_t* q_tok = a.q_idx + (size_t)tok * a.n_heads * a.head_dim;
    const bf16_t* w_tok = a.weights_in + (size_t)tok * a.n_heads;
    float q_scale = rsqrtf((float)a.head_dim);
    float w_scale = rsqrtf((float)a.n_heads);

    for (int g = tid; g < n_complete; g += bdim) {
        const bf16_t* kp = a.k_pool + (size_t)g * a.head_dim;
        float score = 0.0f;
        for (int h = 0; h < a.n_heads; ++h) {
            const bf16_t* qh = q_tok + (size_t)h * a.head_dim;
            float dot = 0.0f;
            for (int d = 0; d < a.head_dim; ++d) {
                dot += bf16_to_f32(qh[d]) * bf16_to_f32(kp[d]);
            }
            float r = dot * q_scale;
            if (r > 0.0f) {
                score += (bf16_to_f32(w_tok[h]) * w_scale) * r;
            }
        }
        sc_row[g] = score;
    }
    __syncthreads();

    // Select top k_groups via parallel block-max reduction (k_groups <= 512)
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    for (int pick = 0; pick < k_groups; ++pick) {
        float best_v = -1e30f;
        int best_g = -1;
        for (int g = tid; g < n_complete; g += bdim) {
            float v = sc_row[g];
            if (v > best_v || (v == best_v && (best_g < 0 || g < best_g))) {
                best_v = v;
                best_g = g;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_g;
        __syncthreads();

        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int og = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && og >= 0 && (s_idx[tid] < 0 || og < s_idx[tid]))) {
                    s_val[tid] = ov;
                    s_idx[tid] = og;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int wg = s_idx[0];
            sc_row[wg] = -1e38f; // mask out picked group
            int base_tok = wg << 2;
            dst[pick * 4 + 0] = base_tok + 0;
            dst[pick * 4 + 1] = base_tok + 1;
            dst[pick * 4 + 2] = base_tok + 2;
            dst[pick * 4 + 3] = base_tok + 3;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int out_n = k_groups * 4;
        if (a.always_select_tail) {
            for (int i = 0; i < tail_len; ++i) {
                dst[out_n + i] = tail_start + i;
            }
            out_n += tail_len;
        }
        a.sel_counts[tok] = out_n;
    }
}

__device__ void glm5_mla_per_head_gemv_impl(const Glm5MlaAbsorbArgs& a) {
    // Grid: num_tokens * n_heads * out_dim, Block: 32 (1 warp per output element)
    int idx = blockIdx.x;
    int total = a.num_tokens * a.n_heads * a.out_dim;
    if (idx >= total) return;

    int o = idx % a.out_dim;
    int th = idx / a.out_dim;
    int h = th % a.n_heads;
    int tok = th / a.n_heads;
    int lane = threadIdx.x;

    const bf16_t* x = a.inp + ((size_t)tok * a.n_heads + h) * a.in_dim;
    const bf16_t* w = a.w + ((size_t)h * a.out_dim + o) * a.in_dim;

    float acc = 0.0f;
    for (int i = lane; i < a.in_dim; i += 32) {
        acc += bf16_to_f32(x[i]) * bf16_to_f32(w[i]);
    }
    acc = glm5_warp_sum(acc);
    if (lane == 0) {
        a.out[((size_t)tok * a.n_heads + h) * a.out_dim + o] = f32_to_bf16(acc);
    }
}

extern "C" __global__ void glm5_mla_absorb_q(Glm5MlaAbsorbArgs a) {
    glm5_mla_per_head_gemv_impl(a);
}

extern "C" __global__ void glm5_mla_project_v(Glm5MlaAbsorbArgs a) {
    glm5_mla_per_head_gemv_impl(a);
}

extern "C" __global__ void glm5_mla_decode_mqa(Glm5MlaAttnArgs a) {
    // Grid: num_tokens * n_heads, Block: 128
    int th = blockIdx.x;
    int total = a.num_tokens * a.n_heads;
    if (th >= total) return;
    int tok = th / a.n_heads;
    int h = th - tok * a.n_heads;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int kv_rank = a.kv_rank;

    __shared__ float s_q[512];
    __shared__ float s_acc[512];
    __shared__ float smem[32];

    const bf16_t* q_ptr = a.q_abs + ((size_t)tok * a.n_heads + h) * kv_rank;
    for (int r = tid; r < kv_rank; r += bdim) {
        s_q[r] = bf16_to_f32(q_ptr[r]);
        s_acc[r] = 0.0f;
    }
    __syncthreads();

    int q_pos = (a.pos_ptr ? *a.pos_ptr : a.start_pos) + tok;
    int n_keys = (a.topk_idx && a.sel_counts) ? a.sel_counts[tok] : (q_pos + 1);
    const int32_t* idx_row = a.topk_idx ? (a.topk_idx + (size_t)tok * a.max_sel) : nullptr;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int i = 0; i < n_keys; ++i) {
        int k_pos = idx_row ? idx_row[i] : i;
        if (k_pos < 0 || k_pos > q_pos) continue;
        const bf16_t* kv = a.c_kv + (size_t)k_pos * kv_rank;

        float dot = 0.0f;
        for (int r = tid; r < kv_rank; r += bdim) {
            dot += s_q[r] * bf16_to_f32(kv[r]);
        }
        float score = glm5_block_sum(dot, smem) * a.scale;

        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        for (int r = tid; r < kv_rank; r += bdim) {
            s_acc[r] = s_acc[r] * alpha + p * bf16_to_f32(kv[r]);
        }
        __syncthreads();
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    bf16_t* out_ptr = a.out_lat + ((size_t)tok * a.n_heads + h) * kv_rank;
    for (int r = tid; r < kv_rank; r += bdim) {
        out_ptr[r] = f32_to_bf16(s_acc[r] * inv_l);
    }
}

// ============================================================================
// 4. Clamped SwiGLU & FP32 Sigmoid MoE Router
// ============================================================================

extern "C" __global__ void glm5_clamped_swiglu(Glm5ClampedSwigluArgs a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    float g = bf16_to_f32(a.gate[i]);
    float u = bf16_to_f32(a.up[i]);
    if (g > a.limit) g = a.limit;
    if (u > a.limit) u = a.limit;
    if (u < -a.limit) u = -a.limit;
    float y = (g * glm5_sigmoid(g)) * u;
    a.out[i] = f32_to_bf16(y);
}

extern "C" __global__ void glm5_moe_router_topk(Glm5MoeRouterArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_exp = a.n_experts;

    __shared__ float s_raw[512];
    __shared__ float s_choice[512];
    __shared__ float s_bval[256];
    __shared__ int s_bidx[256];
    __shared__ int s_top_idx[16];
    __shared__ float s_top_raw[16];

    const float* lrow = a.logits + (size_t)tok * n_exp;
    for (int e = tid; e < n_exp; e += bdim) {
        float sig = glm5_sigmoid(lrow[e]);
        s_raw[e] = sig;
        s_choice[e] = sig + a.bias[e];
    }
    __syncthreads();

    for (int k = 0; k < a.top_k; ++k) {
        float bv = -1e30f;
        int be = -1;
        for (int e = tid; e < n_exp; e += bdim) {
            float v = s_choice[e];
            if (v > bv || (v == bv && (be < 0 || e < be))) {
                bv = v;
                be = e;
            }
        }
        s_bval[tid] = bv;
        s_bidx[tid] = be;
        __syncthreads();

        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = s_bval[tid + s];
                int oe = s_bidx[tid + s];
                if (ov > s_bval[tid] || (ov == s_bval[tid] && oe >= 0 && (s_bidx[tid] < 0 || oe < s_bidx[tid]))) {
                    s_bval[tid] = ov;
                    s_bidx[tid] = oe;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int we = s_bidx[0];
            s_choice[we] = -1e38f;
            s_top_idx[k] = we;
            s_top_raw[k] = s_raw[we];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 1.0f;
        if (a.norm_topk_prob) {
            float sum = 0.0f;
            for (int k = 0; k < a.top_k; ++k) sum += s_top_raw[k];
            denom = sum + 1e-20f;
        }
        int* idx_dst = a.topk_idx + (size_t)tok * a.top_k;
        float* w_dst = a.topk_w + (size_t)tok * a.top_k;
        for (int k = 0; k < a.top_k; ++k) {
            idx_dst[k] = s_top_idx[k];
            w_dst[k] = (s_top_raw[k] / denom) * a.scaling_factor;
        }
    }
}

// ============================================================================
// 5. Embed broadcast, Norms, KV write, Router GEMV, Routed MoE (NVFP4/BF16), Argmax
// ============================================================================

extern "C" __global__ void glm5_embed_broadcast(Glm5EmbedArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int id = a.tokens[tok];
    if (id < 0 || id >= a.vocab_size) id = 0;
    const bf16_t* src = a.embed_w + (size_t)id * a.dim;
    bf16_t* dst = a.streams_out + (size_t)tok * 4 * a.dim;
    for (int j = tid; j < a.dim; j += bdim) {
        bf16_t v = src[j];
        dst[0 * a.dim + j] = v;
        dst[1 * a.dim + j] = v;
        dst[2 * a.dim + j] = v;
        dst[3 * a.dim + j] = v;
    }
}

extern "C" __global__ void glm5_rmsnorm_bf16(Glm5NormArgs a) {
    int r = blockIdx.x;
    if (r >= a.rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float smem[32];
    const bf16_t* x = a.inp + (size_t)r * a.dim;
    bf16_t* y = a.out + (size_t)r * a.dim;
    float ss = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        float v = bf16_to_f32(x[j]);
        ss += v * v;
    }
    float inv = rsqrtf(glm5_block_sum(ss, smem) / (float)a.dim + a.eps);
    for (int j = tid; j < a.dim; j += bdim) {
        float n = bf16_to_f32(f32_to_bf16(bf16_to_f32(x[j]) * inv));
        y[j] = f32_to_bf16(n * bf16_to_f32(a.weight[j]));
    }
}

extern "C" __global__ void glm5_layernorm_bf16(Glm5NormArgs a) {
    int r = blockIdx.x;
    if (r >= a.rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float smem[32];
    const bf16_t* x = a.inp + (size_t)r * a.dim;
    bf16_t* y = a.out + (size_t)r * a.dim;
    float sum = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        sum += bf16_to_f32(x[j]);
    }
    float mean = glm5_block_sum(sum, smem) / (float)a.dim;
    float var = 0.0f;
    for (int j = tid; j < a.dim; j += bdim) {
        float d = bf16_to_f32(x[j]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(glm5_block_sum(var, smem) / (float)a.dim + a.eps);
    for (int j = tid; j < a.dim; j += bdim) {
        float n = (bf16_to_f32(x[j]) - mean) * inv;
        float w = bf16_to_f32(a.weight[j]);
        float b = a.bias ? bf16_to_f32(a.bias[j]) : 0.0f;
        y[j] = f32_to_bf16(n * w + b);
    }
}

extern "C" __global__ void glm5_kv_write_bf16(Glm5KvWriteArgs a) {
    int tok = blockIdx.x;
    if (tok >= a.num_tokens) return;
    int p0 = a.pos_ptr ? *a.pos_ptr : a.start_pos;
    int pos = p0 + tok;
    const bf16_t* src = a.src + (size_t)tok * a.kv_rank;
    bf16_t* dst = a.cache + (size_t)pos * a.kv_rank;
    for (int j = threadIdx.x; j < a.kv_rank; j += blockDim.x) {
        dst[j] = src[j];
    }
}

extern "C" __global__ void glm5_router_logits_f32(Glm5RouterLogitsArgs a) {
    // Grid: num_tokens * n_experts, Block: 32 (1 warp per (tok, expert))
    int idx = blockIdx.x;
    if (idx >= a.num_tokens * a.n_experts) return;
    int e = idx % a.n_experts;
    int tok = idx / a.n_experts;
    int lane = threadIdx.x;
    const bf16_t* x = a.x + (size_t)tok * a.dim;
    const float* w = a.router_w + (size_t)e * a.dim;
    float acc = 0.0f;
    for (int j = lane; j < a.dim; j += 32) {
        acc += bf16_to_f32(x[j]) * w[j];
    }
    acc = glm5_warp_sum(acc);
    if (lane == 0) a.logits_out[(size_t)tok * a.n_experts + e] = acc;
}

__device__ __forceinline__ float glm5_e2m1_lut(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float glm5_fp8_e4m3_to_f32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 1u;
    uint32_t exp = (bits >> 3) & 15u;
    uint32_t mant = bits & 7u;
    float val;
    if (exp == 0) {
        val = ldexpf((float)mant, -9);
    } else if (exp == 15 && mant == 7) {
        val = 0.0f;
    } else {
        val = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -val : val;
}

__device__ __forceinline__ float glm5_dot_nvfp4_row(
    const bf16_t* x,
    const uint8_t* w_row,
    const uint8_t* s_row,
    float scale_2,
    int cols,
    int lane
) {
    // ModelOpt NVFP4: 16 elems per group, 8 bytes per group (elem 2i in lo nibble, 2i+1 in hi nibble)
    int n_groups = cols >> 4;
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        float sc = glm5_fp8_e4m3_to_f32(s_row[g]) * scale_2;
        const uint8_t* pg = w_row + (g << 3);
        const bf16_t* xg = x + (g << 4);
        float gdot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t b = pg[i];
            gdot += bf16_to_f32(xg[2 * i + 0]) * glm5_e2m1_lut(b & 0x0Fu);
            gdot += bf16_to_f32(xg[2 * i + 1]) * glm5_e2m1_lut(b >> 4);
        }
        acc += gdot * sc;
    }
    return glm5_warp_sum(acc);
}

__device__ __forceinline__ float glm5_dot_bf16_row(
    const bf16_t* x,
    const bf16_t* w_row,
    int cols,
    int lane
) {
    float acc = 0.0f;
    for (int j = lane; j < cols; j += 32) {
        acc += bf16_to_f32(x[j]) * bf16_to_f32(w_row[j]);
    }
    return glm5_warp_sum(acc);
}

extern "C" __global__ void glm5_moe_gate_up_swiglu(Glm5MoeGateUpArgs a) {
    // Grid: (num_tokens * top_k * inter_local + 3) / 4, Block: 128 (4 warps per block, 1 warp per output elem)
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total = a.num_tokens * a.top_k * a.inter_local;
    if (warp_global >= total) return;

    int row = warp_global % a.inter_local;
    int pair = warp_global / a.inter_local;
    int tok = pair / a.top_k;
    int lane = threadIdx.x & 31;

    int e = a.topk_idx[pair];
    const bf16_t* x = a.x + (size_t)tok * a.dim;
    float g_val, u_val;
    if (a.is_nvfp4) {
        size_t w_e_stride = (size_t)a.inter_local * (a.dim >> 1);
        size_t s_e_stride = (size_t)a.inter_local * (a.dim >> 4);
        const uint8_t* gw = a.gate_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
        const uint8_t* gs = a.gate_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);
        const uint8_t* uw = a.up_codes + (size_t)e * w_e_stride + (size_t)row * (a.dim >> 1);
        const uint8_t* us = a.up_params + (size_t)e * s_e_stride + (size_t)row * (a.dim >> 4);
        g_val = glm5_dot_nvfp4_row(x, gw, gs, a.gate_scales[e], a.dim, lane);
        u_val = glm5_dot_nvfp4_row(x, uw, us, a.up_scales[e], a.dim, lane);
    } else {
        size_t e_stride = (size_t)a.inter_local * a.dim;
        const bf16_t* gw = reinterpret_cast<const bf16_t*>(a.gate_codes) + (size_t)e * e_stride + (size_t)row * a.dim;
        const bf16_t* uw = reinterpret_cast<const bf16_t*>(a.up_codes) + (size_t)e * e_stride + (size_t)row * a.dim;
        g_val = glm5_dot_bf16_row(x, gw, a.dim, lane);
        u_val = glm5_dot_bf16_row(x, uw, a.dim, lane);
    }
    if (lane == 0) {
        if (g_val > a.limit) g_val = a.limit;
        if (u_val > a.limit) u_val = a.limit;
        if (u_val < -a.limit) u_val = -a.limit;
        float y = (g_val * glm5_sigmoid(g_val)) * u_val;
        a.mid_out[(size_t)pair * a.inter_local + row] = f32_to_bf16(y);
    }
}

extern "C" __global__ void glm5_moe_down_add(Glm5MoeDownArgs a) {
    // Grid: (num_tokens * dim + 3) / 4, Block: 128 (4 warps per block, 1 warp per (tok, r))
    int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total = a.num_tokens * a.dim;
    if (warp_global >= total) return;

    int r = warp_global % a.dim;
    int tok = warp_global / a.dim;
    int lane = threadIdx.x & 31;

    float sum = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        int pair = tok * a.top_k + k;
        int e = a.topk_idx[pair];
        float w_route = a.topk_w[pair];
        const bf16_t* mid = a.mid + (size_t)pair * a.inter_local;
        float d_val;
        if (a.is_nvfp4) {
            size_t w_e_stride = (size_t)a.dim * (a.inter_local >> 1);
            size_t s_e_stride = (size_t)a.dim * (a.inter_local >> 4);
            const uint8_t* dw = a.down_codes + (size_t)e * w_e_stride + (size_t)r * (a.inter_local >> 1);
            const uint8_t* ds = a.down_params + (size_t)e * s_e_stride + (size_t)r * (a.inter_local >> 4);
            d_val = glm5_dot_nvfp4_row(mid, dw, ds, a.down_scales[e], a.inter_local, lane);
        } else {
            size_t e_stride = (size_t)a.dim * a.inter_local;
            const bf16_t* dw = reinterpret_cast<const bf16_t*>(a.down_codes) + (size_t)e * e_stride + (size_t)r * a.inter_local;
            d_val = glm5_dot_bf16_row(mid, dw, a.inter_local, lane);
        }
        sum += w_route * d_val;
    }
    if (lane == 0) {
        float sh = a.shared_out ? bf16_to_f32(a.shared_out[(size_t)tok * a.dim + r]) : 0.0f;
        a.out[(size_t)tok * a.dim + r] = f32_to_bf16(sum + sh);
    }
}

extern "C" __global__ void glm5_argmax_f32(Glm5ArgmaxArgs a) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    float bv = -1e38f;
    int bi = 0;
    for (int i = tid; i < a.vocab_local; i += bdim) {
        float v = a.logits[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] || (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *a.out_val = s_val[0];
        *a.out_idx = s_idx[0] + a.vocab_start;
    }
}
