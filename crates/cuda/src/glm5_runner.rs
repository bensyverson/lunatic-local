//! Native CUDA inference runner for GLM-5.3-Flash (`glm5_next`) — `TP=1` and `TP=2` (local & 2-Spark RDMA).

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    PeerSpec,
};
use crate::engine::resolve_cluster_path;
use crate::glm5_config::{Glm5Config, Glm5LayerKind};
use crate::glm5_weights::{Glm5FfnGpu, Glm5MixerGpu, Glm5TpShard, Glm5Weights};
use crate::host::inkling_sample_seed;
use crate::params::*;
use crate::qsc_cuda::QscLinear;
use crate::rdma_proxy::RdmaMailbox;
use crate::runner::{env_flag, CudaOpts, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, Context as CudaContext, Device, DeviceBuffer, Graph, GraphExec, Kernels,
    LaunchConfig, Sm, Stream,
};
use crate::tp::{resolve_tp_devices, Tp2Comm, TpBulkMode, TpRankEndpoints};
use anyhow::{anyhow, bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

struct KdaStateGpu {
    conv_state: DeviceBuffer, // [3 * qkv_local, 3] f32
    state: DeviceBuffer,      // [nh_local, hd, hd] f32
}

struct DsaStateGpu {
    c_kv: DeviceBuffer,   // [ctx_len, kv_lora_rank] bf16
    k_pool: DeviceBuffer, // [max_groups, index_head_dim] bf16
    tail_k: DeviceBuffer, // [3, index_head_dim] f32
    tail_g: DeviceBuffer, // [3, index_head_dim] f32
}

enum LayerStateGpu {
    Kda(KdaStateGpu),
    Dsa(DsaStateGpu),
}

enum PrefixLayerSnap {
    Kda {
        conv_state: DeviceBuffer,
        state: DeviceBuffer,
    },
    Dsa {
        tail_k: DeviceBuffer,
        tail_g: DeviceBuffer,
    },
}

struct Glm5PrefixCache {
    tokens: Vec<u32>,
    layers: Vec<PrefixLayerSnap>,
}

struct Glm5Workspace {
    streams: DeviceBuffer,    // [chunk, 4, D] bf16
    mhc_flat: DeviceBuffer,   // [chunk, 4 * D] bf16
    mhc_proj: DeviceBuffer,   // [chunk, 24] f32
    hc_post: DeviceBuffer,    // [chunk, 4] f32
    hc_comb: DeviceBuffer,    // [chunk, 16] f32
    normed: DeviceBuffer,     // [chunk, D] bf16
    sub_out: DeviceBuffer,    // [chunk, D] bf16
    head_in: DeviceBuffer,    // [1, D] bf16
    logits: DeviceBuffer,     // [vocab_local] f32
    x_q8: DeviceBuffer,       // Q8_1_16 scratch
    x_ds: DeviceBuffer,       // Q8_1_16 scales
    splitk: DeviceBuffer,     // split-K / W4A4 scratch
    // KDA scratch
    kda_q_bf16: DeviceBuffer,
    kda_k_bf16: DeviceBuffer,
    kda_v_bf16: DeviceBuffer,
    kda_q_f32: DeviceBuffer,
    kda_k_f32: DeviceBuffer,
    kda_v_f32: DeviceBuffer,
    kda_fa: DeviceBuffer,
    kda_fb: DeviceBuffer,
    kda_b: DeviceBuffer,
    kda_g: DeviceBuffer,
    kda_beta: DeviceBuffer,
    kda_rout: DeviceBuffer,
    kda_ga: DeviceBuffer,
    kda_gb: DeviceBuffer,
    kda_gated: DeviceBuffer,
    // DSA / MLA scratch
    dsa_qa: DeviceBuffer,
    dsa_qa_n: DeviceBuffer,
    dsa_qb: DeviceBuffer,
    dsa_kva: DeviceBuffer,
    dsa_kva_n: DeviceBuffer,
    dsa_qabs: DeviceBuffer,
    dsa_olat: DeviceBuffer,
    dsa_ohead: DeviceBuffer,
    dsa_qidx: DeviceBuffer,
    dsa_kidx: DeviceBuffer,
    dsa_kidx_n: DeviceBuffer,
    dsa_kgate: DeviceBuffer,
    dsa_widx: DeviceBuffer,
    dsa_scores: DeviceBuffer,
    dsa_topk: DeviceBuffer,
    dsa_sel_cnt: DeviceBuffer,
    dsa_sk_out: DeviceBuffer,
    dsa_sk_ml: DeviceBuffer,
    // FFN / MoE scratch
    ffn_gate: DeviceBuffer,
    ffn_up: DeviceBuffer,
    ffn_mid: DeviceBuffer,
    moe_logits: DeviceBuffer,
    moe_tidx: DeviceBuffer,
    moe_tw: DeviceBuffer,
    moe_mid: DeviceBuffer,
    moe_shared_g: DeviceBuffer,
    moe_shared_u: DeviceBuffer,
    moe_shared_out: DeviceBuffer,
    moe_sorted_pairs: DeviceBuffer,
    moe_tile_exp: DeviceBuffer,
    moe_tile_start: DeviceBuffer,
    moe_tile_cnt: DeviceBuffer,
    moe_num_tiles: DeviceBuffer,
    moe_acc_f32: DeviceBuffer,
    // Device scalars for CUDA graph
    d_tok_in: DeviceBuffer,     // [chunk] i32
    d_pos: DeviceBuffer,        // [1] i32
    d_argmax_val: DeviceBuffer, // [1] f32
    d_argmax_idx: DeviceBuffer, // [1] i32
}

pub struct Glm5Runner {
    ctx: CudaContext,
    stream: Stream,
    kernels: Kernels,
    sm: Sm,
    cfg: Glm5Config,
    weights: Glm5Weights,
    states: Vec<LayerStateGpu>,
    ws: Glm5Workspace,
    ctx_len: usize,
    chunk_size: usize,
    max_groups: usize,
    pos: usize,
    hist: Vec<u32>,
    prefix_cache: Option<Glm5PrefixCache>,
    last_prefix_hit: usize,
    decode_graph: Option<GraphExec>,
    no_graph: bool,
    pub(crate) tp_ep: Option<TpRankEndpoints>,
}

fn alloc_zero(ctx: &CudaContext, bytes: usize) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, bytes.max(4))?;
    b.zero()?;
    Ok(b)
}

impl Glm5Runner {
    #[allow(clippy::too_many_arguments)]
    pub fn open_rank(
        dir: &Path,
        ctx_len: usize,
        chunk_size: usize,
        _opts: CudaOpts,
        device: Device,
        shard: Glm5TpShard,
        tp_ep: Option<TpRankEndpoints>,
    ) -> Result<Self> {
        let cfg = Glm5Config::from_dir(dir)?;
        let sm = Sm::from_cc(device.compute_capability()?);
        let ctx = CudaContext::primary(&device)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let weights = Glm5Weights::load(&ctx, &kernels, dir, &cfg, shard, sm, &stream)?;

        let eff_chunk = chunk_size.clamp(1, ctx_len.max(1));
        let max_groups = ctx_len.div_ceil(cfg.index_kpool).max(1);
        let d = cfg.hidden_size;
        let qkv_loc = (cfg.linear_num_heads / shard.world) * cfg.linear_head_dim;
        let nh_kda_loc = cfg.linear_num_heads / shard.world;
        let nh_dsa_loc = cfg.num_attention_heads / shard.world;
        let inter_loc = cfg.intermediate_size / shard.world;
        let moe_inter_loc = cfg.moe_intermediate_size / shard.world;
        let shared_inter_loc = (cfg.moe_intermediate_size * cfg.n_shared_experts) / shard.world;
        let max_k = d
            .max(qkv_loc)
            .max(inter_loc)
            .max(moe_inter_loc)
            .max(nh_dsa_loc * cfg.v_head_dim)
            .max(cfg.q_lora_rank);
        let max_sel = cfg.index_topk + 3;

        let mut states = Vec::with_capacity(cfg.num_hidden_layers);
        for &lk in &cfg.layer_types {
            match lk {
                Glm5LayerKind::Kda => {
                    states.push(LayerStateGpu::Kda(KdaStateGpu {
                        conv_state: alloc_zero(&ctx, 3 * qkv_loc * 3 * 4)?,
                        state: alloc_zero(&ctx, nh_kda_loc * cfg.linear_head_dim * cfg.linear_head_dim * 4)?,
                    }));
                }
                Glm5LayerKind::Dsa => {
                    states.push(LayerStateGpu::Dsa(DsaStateGpu {
                        c_kv: alloc_zero(&ctx, ctx_len * cfg.kv_lora_rank * 2)?,
                        k_pool: alloc_zero(&ctx, max_groups * cfg.index_head_dim * 2)?,
                        tail_k: alloc_zero(&ctx, 3 * cfg.index_head_dim * 4)?,
                        tail_g: alloc_zero(&ctx, 3 * cfg.index_head_dim * 4)?,
                    }));
                }
            }
        }

        let max_moe_tiles = cfg.n_routed_experts + (eff_chunk * cfg.num_experts_per_tok).div_ceil(8);
        let ws = Glm5Workspace {
            streams: DeviceBuffer::alloc(&ctx, eff_chunk * 4 * d * 2)?,
            mhc_flat: DeviceBuffer::alloc(&ctx, eff_chunk * 4 * d * 2)?,
            mhc_proj: DeviceBuffer::alloc(&ctx, eff_chunk * 24 * 4)?,
            hc_post: DeviceBuffer::alloc(&ctx, eff_chunk * 4 * 4)?,
            hc_comb: DeviceBuffer::alloc(&ctx, eff_chunk * 16 * 4)?,
            normed: DeviceBuffer::alloc(&ctx, eff_chunk * d * 2)?,
            sub_out: DeviceBuffer::alloc(&ctx, eff_chunk * d * 2)?,
            head_in: DeviceBuffer::alloc(&ctx, d * 2)?,
            logits: DeviceBuffer::alloc(&ctx, weights.vocab_local * 4)?,
            x_q8: DeviceBuffer::alloc(&ctx, eff_chunk * max_k)?,
            x_ds: DeviceBuffer::alloc(&ctx, eff_chunk * (max_k.div_ceil(16)) * 4)?,
            splitk: DeviceBuffer::alloc(&ctx, (eff_chunk * max_k * 4).max(32 * 1024 * 1024))?,
            kda_q_bf16: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            kda_k_bf16: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            kda_v_bf16: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            kda_q_f32: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 4)?,
            kda_k_f32: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 4)?,
            kda_v_f32: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 4)?,
            kda_fa: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.linear_head_dim * 2)?,
            kda_fb: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            kda_b: DeviceBuffer::alloc(&ctx, eff_chunk * nh_kda_loc * 2)?,
            kda_g: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 4)?,
            kda_beta: DeviceBuffer::alloc(&ctx, eff_chunk * nh_kda_loc * 4)?,
            kda_rout: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 4)?,
            kda_ga: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.linear_head_dim * 2)?,
            kda_gb: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            kda_gated: DeviceBuffer::alloc(&ctx, eff_chunk * qkv_loc * 2)?,
            dsa_qa: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.q_lora_rank * 2)?,
            dsa_qa_n: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.q_lora_rank * 2)?,
            dsa_qb: DeviceBuffer::alloc(&ctx, eff_chunk * nh_dsa_loc * cfg.qk_nope_head_dim * 2)?,
            dsa_kva: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.kv_lora_rank * 2)?,
            dsa_kva_n: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.kv_lora_rank * 2)?,
            dsa_qabs: DeviceBuffer::alloc(&ctx, eff_chunk * nh_dsa_loc * cfg.kv_lora_rank * 2)?,
            dsa_olat: DeviceBuffer::alloc(&ctx, eff_chunk * nh_dsa_loc * cfg.kv_lora_rank * 2)?,
            dsa_ohead: DeviceBuffer::alloc(&ctx, eff_chunk * nh_dsa_loc * cfg.v_head_dim * 2)?,
            dsa_qidx: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.index_n_heads * cfg.index_head_dim * 2)?,
            dsa_kidx: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.index_head_dim * 2)?,
            dsa_kidx_n: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.index_head_dim * 2)?,
            dsa_kgate: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.index_head_dim * 2)?,
            dsa_widx: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.index_n_heads * 2)?,
            dsa_scores: DeviceBuffer::alloc(&ctx, eff_chunk * max_groups * 4)?,
            dsa_topk: DeviceBuffer::alloc(&ctx, eff_chunk * max_sel * 4)?,
            dsa_sel_cnt: DeviceBuffer::alloc(&ctx, eff_chunk * 4)?,
            dsa_sk_out: DeviceBuffer::alloc(&ctx, nh_dsa_loc * 8 * cfg.kv_lora_rank * 4)?,
            dsa_sk_ml: DeviceBuffer::alloc(&ctx, nh_dsa_loc * 8 * 2 * 4)?,
            ffn_gate: DeviceBuffer::alloc(&ctx, eff_chunk * inter_loc * 2)?,
            ffn_up: DeviceBuffer::alloc(&ctx, eff_chunk * inter_loc * 2)?,
            ffn_mid: DeviceBuffer::alloc(&ctx, eff_chunk * inter_loc * 2)?,
            moe_logits: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.n_routed_experts * 4)?,
            moe_tidx: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.num_experts_per_tok * 4)?,
            moe_tw: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.num_experts_per_tok * 4)?,
            moe_mid: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.num_experts_per_tok * moe_inter_loc * 2)?,
            moe_shared_g: DeviceBuffer::alloc(&ctx, eff_chunk * shared_inter_loc * 2)?,
            moe_shared_u: DeviceBuffer::alloc(&ctx, eff_chunk * shared_inter_loc * 2)?,
            moe_shared_out: DeviceBuffer::alloc(&ctx, eff_chunk * d * 2)?,
            moe_sorted_pairs: DeviceBuffer::alloc(&ctx, eff_chunk * cfg.num_experts_per_tok * 4)?,
            moe_tile_exp: DeviceBuffer::alloc(&ctx, max_moe_tiles * 4)?,
            moe_tile_start: DeviceBuffer::alloc(&ctx, max_moe_tiles * 4)?,
            moe_tile_cnt: DeviceBuffer::alloc(&ctx, max_moe_tiles * 4)?,
            moe_num_tiles: alloc_zero(&ctx, 4)?,
            moe_acc_f32: DeviceBuffer::alloc(&ctx, eff_chunk * d * 4)?,
            d_tok_in: DeviceBuffer::alloc(&ctx, eff_chunk * 4)?,
            d_pos: alloc_zero(&ctx, 4)?,
            d_argmax_val: DeviceBuffer::alloc(&ctx, 4)?,
            d_argmax_idx: DeviceBuffer::alloc(&ctx, 4)?,
        };

        Ok(Self {
            ctx,
            stream,
            kernels,
            sm,
            cfg,
            weights,
            states,
            ws,
            ctx_len,
            chunk_size: eff_chunk,
            max_groups,
            pos: 0,
            hist: Vec::new(),
            prefix_cache: None,
            last_prefix_hit: 0,
            decode_graph: None,
            no_graph: env_flag("GLM5_NO_GRAPH"),
            tp_ep,
        })
    }

    pub fn cfg(&self) -> &Glm5Config {
        &self.cfg
    }

    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    pub fn weights_vram_bytes(&self) -> usize {
        self.weights.vram_bytes
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.last_prefix_hit
    }

    pub fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.hist.clear();
        self.last_prefix_hit = 0;
        for st in &self.states {
            match st {
                LayerStateGpu::Kda(k) => {
                    k.conv_state.zero()?;
                    k.state.zero()?;
                }
                LayerStateGpu::Dsa(d) => {
                    d.tail_k.zero()?;
                    d.tail_g.zero()?;
                }
            }
        }
        Ok(())
    }

    fn launch_linear(
        &self,
        lin: &QscLinear,
        x_bf16: u64,
        out_ptr: u64,
        m: usize,
        mode: i32,
    ) -> Result<()> {
        let need_q8 = !matches!(
            lin.canonical,
            quant::Canonical::Bf16 | quant::Canonical::F16 | quant::Canonical::F32
        ) && (!lin.nvfp4_rep_sm120 || QscLinear::nvfp4_rep_needs_q8_for(&self.kernels, m));
        if need_q8 {
            let mut qa = QscQuantXArgs {
                x_bf16,
                x_q8: self.ws.x_q8.ptr(),
                x_ds: self.ws.x_ds.ptr(),
                rows: m as i32,
                cols: lin.cols as i32,
            };
            unsafe {
                self.kernels.launch(
                    "qsc_quant_x_q8_1_16",
                    &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream),
                    &mut qa,
                )?;
            }
        }
        lin.launch_prequant_ex(
            &self.kernels,
            &self.stream,
            x_bf16,
            if need_q8 { self.ws.x_q8.ptr() } else { 0 },
            if need_q8 { self.ws.x_ds.ptr() } else { 0 },
            out_ptr,
            m,
            mode,
            0.0,
            0,
            Some((self.ws.splitk.ptr(), self.ws.splitk.len())),
        )
    }

    fn launch_mhc_prep(&self, hc: &crate::glm5_weights::Glm5HcGpu, ln_w: &DeviceBuffer, m: usize) -> Result<()> {
        let d = self.cfg.hidden_size;
        let mut na = Glm5MhcNormArgs {
            streams: self.ws.streams.ptr(),
            flat_out: self.ws.mhc_flat.ptr(),
            num_tokens: m as i32,
            flat_dim: (4 * d) as i32,
            rms_eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "glm5_mhc_norm_bf16",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut na,
            )?;
        }
        self.launch_linear(&hc.fn_w, self.ws.mhc_flat.ptr(), self.ws.mhc_proj.ptr(), m, 1)?;
        let mut fa = Glm5MhcFinishArgs {
            streams: self.ws.streams.ptr(),
            proj_in: self.ws.mhc_proj.ptr(),
            base: hc.base.ptr(),
            scale: hc.scale.ptr(),
            ln_w: ln_w.ptr(),
            post_out: self.ws.hc_post.ptr(),
            comb_out: self.ws.hc_comb.ptr(),
            normed_out: self.ws.normed.ptr(),
            num_tokens: m as i32,
            dim: d as i32,
            sinkhorn_iters: self.cfg.hc_sinkhorn_iters as i32,
            _pad: 0,
            hc_eps: self.cfg.hc_eps,
            rms_eps: self.cfg.rms_norm_eps,
        };
        unsafe {
            self.kernels.launch(
                "glm5_mhc_finish_f32",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut fa,
            )?;
        }
        Ok(())
    }

    fn maybe_allreduce_bf16(&self, sync_idx: i32, buf_ptr: u64, m: usize, d: usize) -> Result<()> {
        if let Some(ref tp) = self.tp_ep {
            tp.launch_allreduce_bf16(
                &self.kernels,
                &self.stream,
                sync_idx,
                buf_ptr,
                0,
                0,
                buf_ptr,
                0,
                0,
                0,
                m,
                d,
                0.0,
            )?;
        }
        Ok(())
    }

    fn forward_chunk_impl(
        &self,
        tokens_ptr: u64,
        m: usize,
        pos0: usize,
        use_pos_ptr: bool,
        compute_logits: bool,
    ) -> Result<()> {
        let d = self.cfg.hidden_size;
        let pos_ptr = if use_pos_ptr { self.ws.d_pos.ptr() } else { 0 };
        let start_pos = pos0 as i32;

        // Advance TP step counter before the 90 AllReduces in this forward pass.
        if let Some(ref tp) = self.tp_ep {
            tp.launch_begin_step(&self.kernels, &self.stream)?;
        }

        // 1. Embed tokens -> broadcast to 4 mHC streams [m, 4, D]
        let mut ea = Glm5EmbedArgs {
            tokens: tokens_ptr,
            embed_w: self.weights.embed_tokens.ptr(),
            streams_out: self.ws.streams.ptr(),
            num_tokens: m as i32,
            dim: d as i32,
            vocab_size: self.cfg.vocab_size as i32,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch(
                "glm5_embed_broadcast",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut ea,
            )?;
        }

        // 2. 45 Decoder layers
        let prof = env_flag("GLM5_PROFILE") && self.weights.shard.rank == 0 && !use_pos_ptr;
        let mut t_mhc = 0.0f64;
        let mut t_kda_proj = 0.0f64;
        let mut t_kda_core = 0.0f64;
        let mut t_dsa_proj = 0.0f64;
        let mut t_dsa_core = 0.0f64;
        let mut t_dense = 0.0f64;
        let mut t_moe_sh = 0.0f64;
        let mut t_moe_rt = 0.0f64;
        let mut t_moe_gu = 0.0f64;
        let mut t_moe_dn = 0.0f64;
        let mut t_ar = 0.0f64;
        let mut t_head = 0.0f64;
        let mut mark = || -> std::time::Instant {
            if prof {
                let _ = self.stream.synchronize();
            }
            std::time::Instant::now()
        };
        let mut sync_idx: i32 = 0;
        for (layer, state) in self.weights.layers.iter().zip(self.states.iter()) {
            let t0 = mark();
            // 2a. mHC prep (attn) + input_layernorm
            self.launch_mhc_prep(&layer.hc_attn, &layer.input_layernorm, m)?;
            if prof { let _ = self.stream.synchronize(); t_mhc += t0.elapsed().as_secs_f64(); }

            // 2b. Mixer: KDA or NoPE MLA / DSA
            match (&layer.mixer, state) {
                (Glm5MixerGpu::Kda(kda), LayerStateGpu::Kda(kst)) => {
                    let tp0 = mark();
                    let qkv_loc = kda.n_heads_local * kda.head_dim;
                    self.launch_linear(&kda.q_proj, self.ws.normed.ptr(), self.ws.kda_q_bf16.ptr(), m, 0)?;
                    self.launch_linear(&kda.k_proj, self.ws.normed.ptr(), self.ws.kda_k_bf16.ptr(), m, 0)?;
                    self.launch_linear(&kda.v_proj, self.ws.normed.ptr(), self.ws.kda_v_bf16.ptr(), m, 0)?;
                    if prof { let _ = self.stream.synchronize(); t_kda_proj += tp0.elapsed().as_secs_f64(); }
                    let tc0 = mark();

                    let mut ca = Glm5KdaConvArgs {
                        q_in: self.ws.kda_q_bf16.ptr(),
                        k_in: self.ws.kda_k_bf16.ptr(),
                        v_in: self.ws.kda_v_bf16.ptr(),
                        conv_w: kda.conv_w.ptr(),
                        conv_state: kst.conv_state.ptr(),
                        q_out: self.ws.kda_q_f32.ptr(),
                        k_out: self.ws.kda_k_f32.ptr(),
                        v_out: self.ws.kda_v_f32.ptr(),
                        num_tokens: m as i32,
                        qkv_local: qkv_loc as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_kda_conv_silu",
                            &LaunchConfig::new([((3 * qkv_loc) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                            &mut ca,
                        )?;
                    }

                    // Forget gate + beta
                    self.launch_linear(&kda.f_a_proj, self.ws.normed.ptr(), self.ws.kda_fa.ptr(), m, 0)?;
                    self.launch_linear(&kda.f_b_proj, self.ws.kda_fa.ptr(), self.ws.kda_fb.ptr(), m, 0)?;
                    self.launch_linear(&kda.b_proj, self.ws.normed.ptr(), self.ws.kda_b.ptr(), m, 0)?;
                    let mut fa = Glm5KdaForgetArgs {
                        fb_in: self.ws.kda_fb.ptr(),
                        dt_bias: kda.dt_bias.ptr(),
                        a_log: kda.a_log.ptr(),
                        b_in: self.ws.kda_b.ptr(),
                        g_out: self.ws.kda_g.ptr(),
                        beta_out: self.ws.kda_beta.ptr(),
                        num_tokens: m as i32,
                        n_heads: kda.n_heads_local as i32,
                        head_dim: kda.head_dim as i32,
                        lower_bound: self.cfg.linear_lower_bound,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_kda_forget_gate",
                            &LaunchConfig::new([(m * kda.n_heads_local) as u32, 1, 1], [kda.head_dim as u32, 1, 1], &self.stream),
                            &mut fa,
                        )?;
                    }

                    // KDA recurrence
                    let mut ra = Glm5KdaRecurArgs {
                        q: self.ws.kda_q_f32.ptr(),
                        k: self.ws.kda_k_f32.ptr(),
                        v: self.ws.kda_v_f32.ptr(),
                        g: self.ws.kda_g.ptr(),
                        beta: self.ws.kda_beta.ptr(),
                        state: kst.state.ptr(),
                        out: self.ws.kda_rout.ptr(),
                        num_tokens: m as i32,
                        n_heads: kda.n_heads_local as i32,
                        head_dim: kda.head_dim as i32,
                        _pad: 0,
                    };
                    let kname = if m == 1 { "glm5_kda_step_m1" } else { "glm5_kda_prefill" };
                    unsafe {
                        self.kernels.launch(
                            kname,
                            &LaunchConfig::new([kda.n_heads_local as u32, 1, 1], [kda.head_dim as u32, 1, 1], &self.stream),
                            &mut ra,
                        )?;
                    }
                    if prof { let _ = self.stream.synchronize(); t_kda_core += tc0.elapsed().as_secs_f64(); }
                    let tp1 = mark();

                    // Output gate + RMSNorm(sigmoid) + o_proj
                    self.launch_linear(&kda.g_a_proj, self.ws.normed.ptr(), self.ws.kda_ga.ptr(), m, 0)?;
                    self.launch_linear(&kda.g_b_proj, self.ws.kda_ga.ptr(), self.ws.kda_gb.ptr(), m, 0)?;
                    let mut ona = Glm5KdaOutNormArgs {
                        x: self.ws.kda_rout.ptr(),
                        gate: self.ws.kda_gb.ptr(),
                        norm_w: kda.o_norm_w.ptr(),
                        out: self.ws.kda_gated.ptr(),
                        num_tokens: m as i32,
                        n_heads: kda.n_heads_local as i32,
                        head_dim: kda.head_dim as i32,
                        eps: self.cfg.rms_norm_eps,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_kda_out_norm_gate",
                            &LaunchConfig::new([(m * kda.n_heads_local) as u32, 1, 1], [kda.head_dim as u32, 1, 1], &self.stream),
                            &mut ona,
                        )?;
                    }
                    self.launch_linear(&kda.o_proj, self.ws.kda_gated.ptr(), self.ws.sub_out.ptr(), m, 0)?;
                    if prof { let _ = self.stream.synchronize(); t_kda_proj += tp1.elapsed().as_secs_f64(); }
                }
                (Glm5MixerGpu::Dsa(dsa), LayerStateGpu::Dsa(dst)) => {
                    let td0 = mark();
                    // Q path: q_a -> RMSNorm -> q_b -> absorb W_UK
                    self.launch_linear(&dsa.q_a_proj, self.ws.normed.ptr(), self.ws.dsa_qa.ptr(), m, 0)?;
                    let mut qn = Glm5NormArgs {
                        inp: self.ws.dsa_qa.ptr(),
                        weight: dsa.q_a_norm.ptr(),
                        bias: 0,
                        out: self.ws.dsa_qa_n.ptr(),
                        rows: m as i32,
                        dim: self.cfg.q_lora_rank as i32,
                        eps: self.cfg.rms_norm_eps,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_rmsnorm_bf16",
                            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut qn,
                        )?;
                    }
                    self.launch_linear(&dsa.q_b_proj, self.ws.dsa_qa_n.ptr(), self.ws.dsa_qb.ptr(), m, 0)?;

                    let mut ab = Glm5MlaAbsorbArgs {
                        inp: self.ws.dsa_qb.ptr(),
                        w: dsa.w_uk.ptr(),
                        out: self.ws.dsa_qabs.ptr(),
                        num_tokens: m as i32,
                        n_heads: dsa.n_heads_local as i32,
                        in_dim: self.cfg.qk_nope_head_dim as i32,
                        out_dim: self.cfg.kv_lora_rank as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_mla_absorb_q",
                            &LaunchConfig::new([(m * dsa.n_heads_local * self.cfg.kv_lora_rank) as u32, 1, 1], [32, 1, 1], &self.stream),
                            &mut ab,
                        )?;
                    }

                    // KV latent path: kv_a -> RMSNorm -> write to c_kv cache
                    self.launch_linear(&dsa.kv_a_proj, self.ws.normed.ptr(), self.ws.dsa_kva.ptr(), m, 0)?;
                    let mut kvn = Glm5NormArgs {
                        inp: self.ws.dsa_kva.ptr(),
                        weight: dsa.kv_a_norm.ptr(),
                        bias: 0,
                        out: self.ws.dsa_kva_n.ptr(),
                        rows: m as i32,
                        dim: self.cfg.kv_lora_rank as i32,
                        eps: self.cfg.rms_norm_eps,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_rmsnorm_bf16",
                            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut kvn,
                        )?;
                    }
                    let mut kvw = Glm5KvWriteArgs {
                        src: self.ws.dsa_kva_n.ptr(),
                        cache: dst.c_kv.ptr(),
                        pos_ptr,
                        start_pos,
                        num_tokens: m as i32,
                        kv_rank: self.cfg.kv_lora_rank as i32,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_kv_write_bf16",
                            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut kvw,
                        )?;
                    }

                    // Indexer: q_idx, k_idx -> LayerNorm, kpool_gate -> kpool_compress -> score_topk
                    self.launch_linear(&dsa.idx_wq_b, self.ws.dsa_qa_n.ptr(), self.ws.dsa_qidx.ptr(), m, 0)?;
                    self.launch_linear(&dsa.idx_wk, self.ws.normed.ptr(), self.ws.dsa_kidx.ptr(), m, 0)?;
                    let mut ikn = Glm5NormArgs {
                        inp: self.ws.dsa_kidx.ptr(),
                        weight: dsa.idx_k_norm_w.ptr(),
                        bias: dsa.idx_k_norm_b.ptr(),
                        out: self.ws.dsa_kidx_n.ptr(),
                        rows: m as i32,
                        dim: self.cfg.index_head_dim as i32,
                        eps: 1e-6,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_layernorm_bf16",
                            &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream),
                            &mut ikn,
                        )?;
                    }
                    self.launch_linear(&dsa.idx_kpool_gate, self.ws.normed.ptr(), self.ws.dsa_kgate.ptr(), m, 0)?;
                    let mut kpa = Glm5KpoolCompressArgs {
                        k_in: self.ws.dsa_kidx_n.ptr(),
                        gate_in: self.ws.dsa_kgate.ptr(),
                        ape: dsa.idx_kpool_ape.ptr(),
                        tail_k: dst.tail_k.ptr(),
                        tail_g: dst.tail_g.ptr(),
                        k_pool: dst.k_pool.ptr(),
                        pos_ptr,
                        start_pos,
                        num_tokens: m as i32,
                        head_dim: self.cfg.index_head_dim as i32,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_dsa_kpool_compress",
                            &LaunchConfig::new([1, 1, 1], [self.cfg.index_head_dim as u32, 1, 1], &self.stream),
                            &mut kpa,
                        )?;
                    }
                    self.launch_linear(&dsa.idx_weights_proj, self.ws.normed.ptr(), self.ws.dsa_widx.ptr(), m, 0)?;
                    let mut sta = Glm5DsaScoreTopkArgs {
                        q_idx: self.ws.dsa_qidx.ptr(),
                        weights_in: self.ws.dsa_widx.ptr(),
                        k_pool: dst.k_pool.ptr(),
                        scores_scratch: self.ws.dsa_scores.ptr(),
                        topk_out: self.ws.dsa_topk.ptr(),
                        sel_counts: self.ws.dsa_sel_cnt.ptr(),
                        pos_ptr,
                        start_pos,
                        num_tokens: m as i32,
                        n_heads: self.cfg.index_n_heads as i32,
                        head_dim: self.cfg.index_head_dim as i32,
                        topk_tokens: self.cfg.index_topk as i32,
                        max_groups: self.max_groups as i32,
                        always_select_tail: i32::from(self.cfg.index_kpool_always_select_tail),
                        _pad: 0,
                    };
                    unsafe {
                        let grid_g = (self.max_groups as u32).div_ceil(8).max(1);
                        self.kernels.launch(
                            "glm5_dsa_score_groups",
                            &LaunchConfig::new([grid_g, m as u32, 1], [256, 1, 1], &self.stream),
                            &mut sta,
                        )?;
                        self.kernels.launch(
                            "glm5_dsa_select_topk",
                            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut sta,
                        )?;
                    }

                    // NoPE MLA attention over selected indices -> project_v -> o_proj
                    if m == 1 {
                        let n_splits = 8i32;
                        let mut ska = Glm5MlaSplitkArgs {
                            q_abs: self.ws.dsa_qabs.ptr(),
                            c_kv: dst.c_kv.ptr(),
                            topk_idx: self.ws.dsa_topk.ptr(),
                            sel_counts: self.ws.dsa_sel_cnt.ptr(),
                            part_out: self.ws.dsa_sk_out.ptr(),
                            part_ml: self.ws.dsa_sk_ml.ptr(),
                            out_lat: self.ws.dsa_olat.ptr(),
                            pos_ptr,
                            start_pos,
                            n_heads: dsa.n_heads_local as i32,
                            kv_rank: self.cfg.kv_lora_rank as i32,
                            max_sel: (self.cfg.index_topk + 3) as i32,
                            n_splits,
                            scale: 1.0 / (self.cfg.qk_nope_head_dim as f32).sqrt(),
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_mla_decode_mqa_splitk",
                                &LaunchConfig::new([dsa.n_heads_local as u32, n_splits as u32, 1], [128, 1, 1], &self.stream),
                                &mut ska,
                            )?;
                            self.kernels.launch(
                                "glm5_mla_reduce_splitk",
                                &LaunchConfig::new([dsa.n_heads_local as u32, 1, 1], [128, 1, 1], &self.stream),
                                &mut ska,
                            )?;
                        }
                    } else {
                        let mut ma = Glm5MlaAttnArgs {
                            q_abs: self.ws.dsa_qabs.ptr(),
                            c_kv: dst.c_kv.ptr(),
                            topk_idx: self.ws.dsa_topk.ptr(),
                            sel_counts: self.ws.dsa_sel_cnt.ptr(),
                            out_lat: self.ws.dsa_olat.ptr(),
                            pos_ptr,
                            start_pos,
                            num_tokens: m as i32,
                            n_heads: dsa.n_heads_local as i32,
                            kv_rank: self.cfg.kv_lora_rank as i32,
                            max_sel: (self.cfg.index_topk + 3) as i32,
                            scale: 1.0 / (self.cfg.qk_nope_head_dim as f32).sqrt(),
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_mla_decode_mqa",
                                &LaunchConfig::new([(m * dsa.n_heads_local) as u32, 1, 1], [128, 1, 1], &self.stream),
                                &mut ma,
                            )?;
                        }
                    }
                    let mut pv = Glm5MlaAbsorbArgs {
                        inp: self.ws.dsa_olat.ptr(),
                        w: dsa.w_uv.ptr(),
                        out: self.ws.dsa_ohead.ptr(),
                        num_tokens: m as i32,
                        n_heads: dsa.n_heads_local as i32,
                        in_dim: self.cfg.kv_lora_rank as i32,
                        out_dim: self.cfg.v_head_dim as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_mla_project_v",
                            &LaunchConfig::new([(m * dsa.n_heads_local * self.cfg.v_head_dim) as u32, 1, 1], [32, 1, 1], &self.stream),
                            &mut pv,
                        )?;
                    }
                    self.launch_linear(&dsa.o_proj, self.ws.dsa_ohead.ptr(), self.ws.sub_out.ptr(), m, 0)?;
                    if prof { let _ = self.stream.synchronize(); t_dsa_core += td0.elapsed().as_secs_f64(); }
                }
                _ => unreachable!("mixer/state kind mismatch"),
            }

            // TP AllReduce after mixer o_proj + mHC combine
            let tar0 = mark();
            self.maybe_allreduce_bf16(sync_idx, self.ws.sub_out.ptr(), m, d)?;
            if prof { let _ = self.stream.synchronize(); t_ar += tar0.elapsed().as_secs_f64(); }
            let tm1 = mark();
            sync_idx += 1;
            let mut ca = Glm5MhcCombineArgs {
                streams: self.ws.streams.ptr(),
                sub_out: self.ws.sub_out.ptr(),
                post: self.ws.hc_post.ptr(),
                comb: self.ws.hc_comb.ptr(),
                num_tokens: m as i32,
                dim: d as i32,
            };
            unsafe {
                self.kernels.launch(
                    "glm5_mhc_combine_bf16",
                    &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                    &mut ca,
                )?;
            }

            // 2c. mHC prep (ffn) + post_attention_layernorm
            self.launch_mhc_prep(&layer.hc_ffn, &layer.post_attention_layernorm, m)?;
            if prof { let _ = self.stream.synchronize(); t_mhc += tm1.elapsed().as_secs_f64(); }

            // 2d. FFN: Dense NVFP4 or 288-expert NVFP4 MoE + BF16 shared expert
            match &layer.ffn {
                Glm5FfnGpu::Dense(dense) => {
                    let tdf = mark();
                    let inter_loc = dense.gate_proj.rows;
                    self.launch_linear(&dense.gate_proj, self.ws.normed.ptr(), self.ws.ffn_gate.ptr(), m, 0)?;
                    self.launch_linear(&dense.up_proj, self.ws.normed.ptr(), self.ws.ffn_up.ptr(), m, 0)?;
                    let mut swa = Glm5ClampedSwigluArgs {
                        gate: self.ws.ffn_gate.ptr(),
                        up: self.ws.ffn_up.ptr(),
                        out: self.ws.ffn_mid.ptr(),
                        n_elems: (m * inter_loc) as i32,
                        limit: self.cfg.swiglu_limit,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_clamped_swiglu",
                            &LaunchConfig::new([((m * inter_loc) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                            &mut swa,
                        )?;
                    }
                    self.launch_linear(&dense.down_proj, self.ws.ffn_mid.ptr(), self.ws.sub_out.ptr(), m, 0)?;
                    if prof { let _ = self.stream.synchronize(); t_dense += tdf.elapsed().as_secs_f64(); }
                }
                Glm5FfnGpu::MoE(moe) => {
                    // Shared expert (BF16)
                    let tsh = mark();
                    let sh_inter = moe.shared_gate.rows;
                    self.launch_linear(&moe.shared_gate, self.ws.normed.ptr(), self.ws.moe_shared_g.ptr(), m, 0)?;
                    self.launch_linear(&moe.shared_up, self.ws.normed.ptr(), self.ws.moe_shared_u.ptr(), m, 0)?;
                    let mut sswa = Glm5ClampedSwigluArgs {
                        gate: self.ws.moe_shared_g.ptr(),
                        up: self.ws.moe_shared_u.ptr(),
                        out: self.ws.moe_shared_g.ptr(), // in-place
                        n_elems: (m * sh_inter) as i32,
                        limit: self.cfg.swiglu_limit,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_clamped_swiglu",
                            &LaunchConfig::new([((m * sh_inter) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                            &mut sswa,
                        )?;
                    }
                    self.launch_linear(&moe.shared_down, self.ws.moe_shared_g.ptr(), self.ws.moe_shared_out.ptr(), m, 0)?;
                    if prof { let _ = self.stream.synchronize(); t_moe_sh += tsh.elapsed().as_secs_f64(); }

                    // Router logits (BF16 GEMM -> FP32) + top-k sigmoid routing
                    let trt = mark();
                    self.launch_linear(&moe.router_w, self.ws.normed.ptr(), self.ws.moe_logits.ptr(), m, 1)?;
                    let mut rta = Glm5MoeRouterArgs {
                        logits: self.ws.moe_logits.ptr(),
                        bias: moe.router_bias.ptr(),
                        topk_idx: self.ws.moe_tidx.ptr(),
                        topk_w: self.ws.moe_tw.ptr(),
                        num_tokens: m as i32,
                        n_experts: moe.n_experts as i32,
                        top_k: self.cfg.num_experts_per_tok as i32,
                        norm_topk_prob: i32::from(self.cfg.norm_topk_prob),
                        scaling_factor: self.cfg.routed_scaling_factor,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "glm5_moe_router_topk",
                            &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                            &mut rta,
                        )?;
                    }
                    if prof { let _ = self.stream.synchronize(); t_moe_rt += trt.elapsed().as_secs_f64(); }

                    // Routed experts gate+up+clamped SwiGLU -> down+weighted sum+shared add
                    let tgu = mark();
                    if m > 1 && moe.is_nvfp4 {
                        let total_pairs = m * self.cfg.num_experts_per_tok;
                        let max_tiles = moe.n_experts + total_pairs.div_ceil(8);
                        let mut ta = Glm5MoeTileArgs {
                            topk_idx: self.ws.moe_tidx.ptr(),
                            sorted_pairs: self.ws.moe_sorted_pairs.ptr(),
                            tile_exp: self.ws.moe_tile_exp.ptr(),
                            tile_start: self.ws.moe_tile_start.ptr(),
                            tile_cnt: self.ws.moe_tile_cnt.ptr(),
                            num_tiles_out: self.ws.moe_num_tiles.ptr(),
                            total_pairs: total_pairs as i32,
                            n_experts: moe.n_experts as i32,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_moe_build_tiles",
                                &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream),
                                &mut ta,
                            )?;
                        }
                        let mut ggu = Glm5MoeGroupedGuArgs {
                            x: self.ws.normed.ptr(),
                            sorted_pairs: self.ws.moe_sorted_pairs.ptr(),
                            tile_exp: self.ws.moe_tile_exp.ptr(),
                            tile_start: self.ws.moe_tile_start.ptr(),
                            tile_cnt: self.ws.moe_tile_cnt.ptr(),
                            num_tiles: self.ws.moe_num_tiles.ptr(),
                            gate_codes: moe.gate_codes.ptr(),
                            gate_params: moe.gate_params.as_ref().map_or(0, |b| b.ptr()),
                            gate_scales: moe.gate_scales.ptr(),
                            up_codes: moe.up_codes.ptr(),
                            up_params: moe.up_params.as_ref().map_or(0, |b| b.ptr()),
                            up_scales: moe.up_scales.ptr(),
                            mid_out: self.ws.moe_mid.ptr(),
                            top_k: self.cfg.num_experts_per_tok as i32,
                            dim: d as i32,
                            inter_local: moe.inter_local as i32,
                            limit: self.cfg.swiglu_limit,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_moe_gate_up_grouped",
                                &LaunchConfig::new(
                                    [(moe.inter_local as u32).div_ceil(4), max_tiles as u32, 1],
                                    [128, 1, 1],
                                    &self.stream,
                                ),
                                &mut ggu,
                            )?;
                        }
                        if prof { let _ = self.stream.synchronize(); t_moe_gu += tgu.elapsed().as_secs_f64(); }
                        let tdn = mark();
                        let mut b2f = Glm5CastArgs {
                            src: self.ws.moe_shared_out.ptr(),
                            dst: self.ws.moe_acc_f32.ptr(),
                            n_elems: (m * d) as i32,
                            _pad: 0,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_bf16_to_f32",
                                &LaunchConfig::new([((m * d) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                                &mut b2f,
                            )?;
                        }
                        let mut gdn = Glm5MoeGroupedDnArgs {
                            mid: self.ws.moe_mid.ptr(),
                            topk_w: self.ws.moe_tw.ptr(),
                            sorted_pairs: self.ws.moe_sorted_pairs.ptr(),
                            tile_exp: self.ws.moe_tile_exp.ptr(),
                            tile_start: self.ws.moe_tile_start.ptr(),
                            tile_cnt: self.ws.moe_tile_cnt.ptr(),
                            num_tiles: self.ws.moe_num_tiles.ptr(),
                            down_codes: moe.down_codes.ptr(),
                            down_params: moe.down_params.as_ref().map_or(0, |b| b.ptr()),
                            down_scales: moe.down_scales.ptr(),
                            acc_f32: self.ws.moe_acc_f32.ptr(),
                            top_k: self.cfg.num_experts_per_tok as i32,
                            dim: d as i32,
                            inter_local: moe.inter_local as i32,
                            _pad: 0,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_moe_down_grouped",
                                &LaunchConfig::new(
                                    [(d as u32).div_ceil(4), max_tiles as u32, 1],
                                    [128, 1, 1],
                                    &self.stream,
                                ),
                                &mut gdn,
                            )?;
                        }
                        let mut f2b = Glm5CastArgs {
                            src: self.ws.moe_acc_f32.ptr(),
                            dst: self.ws.sub_out.ptr(),
                            n_elems: (m * d) as i32,
                            _pad: 0,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_f32_to_bf16",
                                &LaunchConfig::new([((m * d) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                                &mut f2b,
                            )?;
                        }
                        if prof { let _ = self.stream.synchronize(); t_moe_dn += tdn.elapsed().as_secs_f64(); }
                    } else {
                        let total_gu = m * self.cfg.num_experts_per_tok * moe.inter_local;
                        let mut gua = Glm5MoeGateUpArgs {
                            x: self.ws.normed.ptr(),
                            topk_idx: self.ws.moe_tidx.ptr(),
                            gate_codes: moe.gate_codes.ptr(),
                            gate_params: moe.gate_params.as_ref().map_or(0, |b| b.ptr()),
                            gate_scales: moe.gate_scales.ptr(),
                            up_codes: moe.up_codes.ptr(),
                            up_params: moe.up_params.as_ref().map_or(0, |b| b.ptr()),
                            up_scales: moe.up_scales.ptr(),
                            mid_out: self.ws.moe_mid.ptr(),
                            num_tokens: m as i32,
                            top_k: self.cfg.num_experts_per_tok as i32,
                            dim: d as i32,
                            inter_local: moe.inter_local as i32,
                            is_nvfp4: i32::from(moe.is_nvfp4),
                            limit: self.cfg.swiglu_limit,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_moe_gate_up_swiglu",
                                &LaunchConfig::new([(total_gu as u32).div_ceil(4), 1, 1], [128, 1, 1], &self.stream),
                                &mut gua,
                            )?;
                        }
                        if prof { let _ = self.stream.synchronize(); t_moe_gu += tgu.elapsed().as_secs_f64(); }
                        let tdn = mark();
                        let mut dna = Glm5MoeDownArgs {
                            mid: self.ws.moe_mid.ptr(),
                            topk_idx: self.ws.moe_tidx.ptr(),
                            topk_w: self.ws.moe_tw.ptr(),
                            down_codes: moe.down_codes.ptr(),
                            down_params: moe.down_params.as_ref().map_or(0, |b| b.ptr()),
                            down_scales: moe.down_scales.ptr(),
                            shared_out: self.ws.moe_shared_out.ptr(),
                            out: self.ws.sub_out.ptr(),
                            num_tokens: m as i32,
                            top_k: self.cfg.num_experts_per_tok as i32,
                            dim: d as i32,
                            inter_local: moe.inter_local as i32,
                            is_nvfp4: i32::from(moe.is_nvfp4),
                            _pad: 0,
                        };
                        unsafe {
                            self.kernels.launch(
                                "glm5_moe_down_add",
                                &LaunchConfig::new([((m * d) as u32).div_ceil(4), 1, 1], [128, 1, 1], &self.stream),
                                &mut dna,
                            )?;
                        }
                        if prof { let _ = self.stream.synchronize(); t_moe_dn += tdn.elapsed().as_secs_f64(); }
                    }
                }
            }

            // TP AllReduce after FFN + mHC combine
            let tar1 = mark();
            self.maybe_allreduce_bf16(sync_idx, self.ws.sub_out.ptr(), m, d)?;
            if prof { let _ = self.stream.synchronize(); t_ar += tar1.elapsed().as_secs_f64(); }
            let tm2 = mark();
            sync_idx += 1;
            let mut cf = Glm5MhcCombineArgs {
                streams: self.ws.streams.ptr(),
                sub_out: self.ws.sub_out.ptr(),
                post: self.ws.hc_post.ptr(),
                comb: self.ws.hc_comb.ptr(),
                num_tokens: m as i32,
                dim: d as i32,
            };
            unsafe {
                self.kernels.launch(
                    "glm5_mhc_combine_bf16",
                    &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                    &mut cf,
                )?;
            }
            if prof { let _ = self.stream.synchronize(); t_mhc += tm2.elapsed().as_secs_f64(); }
        }

        // 3. Final HyperHead mean + RMSNorm + lm_head (last token only)
        if compute_logits {
            let th0 = mark();
            let last_streams = self.ws.streams.ptr() + ((m - 1) * 4 * d * 2) as u64;
            let mut ha = Glm5MhcHeadArgs {
                streams: last_streams,
                norm_w: self.weights.final_norm.ptr(),
                out: self.ws.head_in.ptr(),
                num_tokens: 1,
                dim: d as i32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "glm5_mhc_head_mean_rmsnorm",
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream),
                    &mut ha,
                )?;
            }
            self.launch_linear(&self.weights.lm_head, self.ws.head_in.ptr(), self.ws.logits.ptr(), 1, 1)?;
            let mut am = Glm5ArgmaxArgs {
                logits: self.ws.logits.ptr(),
                out_val: self.ws.d_argmax_val.ptr(),
                out_idx: self.ws.d_argmax_idx.ptr(),
                vocab_local: self.weights.vocab_local as i32,
                vocab_start: self.weights.vocab_start as i32,
            };
            unsafe {
                self.kernels.launch(
                    "glm5_argmax_f32",
                    &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream),
                    &mut am,
                )?;
            }
            if prof { let _ = self.stream.synchronize(); t_head += th0.elapsed().as_secs_f64(); }
        }
        if prof {
            let tot = (t_mhc + t_kda_proj + t_kda_core + t_dsa_proj + t_dsa_core + t_dense + t_moe_sh + t_moe_rt + t_moe_gu + t_moe_dn + t_ar + t_head) * 1e3;
            eprintln!(
                "[glm5 prof] m={m:4} total={tot:7.2}ms | mhc={:6.2} kda_proj={:6.2} kda_core={:6.2} dsa={:6.2} dense={:5.2} moe_sh={:6.2} moe_rt={:5.2} moe_gu={:7.2} moe_dn={:7.2} ar={:6.2} head={:5.2}",
                t_mhc * 1e3, t_kda_proj * 1e3, t_kda_core * 1e3, (t_dsa_proj + t_dsa_core) * 1e3,
                t_dense * 1e3, t_moe_sh * 1e3, t_moe_rt * 1e3, t_moe_gu * 1e3, t_moe_dn * 1e3, t_ar * 1e3, t_head * 1e3
            );
        }
        Ok(())
    }

    fn restore_prefix_if_match(&mut self, ids: &[u32], allow_exact: bool) -> Result<usize> {
        let Some(ref snap) = self.prefix_cache else {
            self.reset()?;
            return Ok(0);
        };
        let n = snap.tokens.len();
        let ok = if allow_exact {
            n > 0 && ids.len() >= n && ids[..n] == snap.tokens[..]
        } else {
            n > 0 && ids.len() > n && ids[..n] == snap.tokens[..]
        };
        if !ok {
            self.reset()?;
            return Ok(0);
        }
        for (st, ps) in self.states.iter().zip(snap.layers.iter()) {
            match (st, ps) {
                (LayerStateGpu::Kda(k), PrefixLayerSnap::Kda { conv_state, state }) => {
                    copy_dtod_async(k.conv_state.ptr(), conv_state.ptr(), conv_state.len(), &self.stream)?;
                    copy_dtod_async(k.state.ptr(), state.ptr(), state.len(), &self.stream)?;
                }
                (LayerStateGpu::Dsa(d), PrefixLayerSnap::Dsa { tail_k, tail_g }) => {
                    copy_dtod_async(d.tail_k.ptr(), tail_k.ptr(), tail_k.len(), &self.stream)?;
                    copy_dtod_async(d.tail_g.ptr(), tail_g.ptr(), tail_g.len(), &self.stream)?;
                }
                _ => unreachable!(),
            }
        }
        self.stream.synchronize()?;
        self.pos = n;
        self.hist = snap.tokens.clone();
        self.last_prefix_hit = n;
        Ok(n)
    }

    fn save_prefix_snapshot(&mut self) -> Result<()> {
        if self.pos == 0 {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(self.states.len());
        for st in &self.states {
            match st {
                LayerStateGpu::Kda(k) => {
                    let cs = DeviceBuffer::alloc(&self.ctx, k.conv_state.len())?;
                    let s = DeviceBuffer::alloc(&self.ctx, k.state.len())?;
                    copy_dtod_async(cs.ptr(), k.conv_state.ptr(), cs.len(), &self.stream)?;
                    copy_dtod_async(s.ptr(), k.state.ptr(), s.len(), &self.stream)?;
                    layers.push(PrefixLayerSnap::Kda { conv_state: cs, state: s });
                }
                LayerStateGpu::Dsa(d) => {
                    let tk = DeviceBuffer::alloc(&self.ctx, d.tail_k.len())?;
                    let tg = DeviceBuffer::alloc(&self.ctx, d.tail_g.len())?;
                    copy_dtod_async(tk.ptr(), d.tail_k.ptr(), tk.len(), &self.stream)?;
                    copy_dtod_async(tg.ptr(), d.tail_g.ptr(), tg.len(), &self.stream)?;
                    layers.push(PrefixLayerSnap::Dsa { tail_k: tk, tail_g: tg });
                }
            }
        }
        self.stream.synchronize()?;
        self.prefix_cache = Some(Glm5PrefixCache {
            tokens: self.hist.clone(),
            layers,
        });
        Ok(())
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        ensure!(prefix.len() <= self.ctx_len, "prefix {} exceeds ctx {}", prefix.len(), self.ctx_len);
        let hit = self.restore_prefix_if_match(prefix, true)?;
        let mut off = hit;
        while off < prefix.len() {
            let m = (prefix.len() - off).min(self.chunk_size);
            let i32s: Vec<i32> = prefix[off..off + m].iter().map(|&t| t as i32).collect();
            self.ws.d_tok_in.write(0, bytemuck::cast_slice(&i32s))?;
            self.forward_chunk_impl(self.ws.d_tok_in.ptr(), m, self.pos, false, false)?;
            self.pos += m;
            self.hist.extend_from_slice(&prefix[off..off + m]);
            off += m;
        }
        self.stream.synchronize()?;
        self.save_prefix_snapshot()?;
        Ok(self.pos)
    }

    pub fn prefill_to_logits_local(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(ids.len() <= self.ctx_len, "prompt {} exceeds ctx {}", ids.len(), self.ctx_len);
        let hit = self.restore_prefix_if_match(ids, false)?;
        let mut off = hit;
        while off < ids.len() {
            let m = (ids.len() - off).min(self.chunk_size);
            let is_last = off + m == ids.len();
            let i32s: Vec<i32> = ids[off..off + m].iter().map(|&t| t as i32).collect();
            self.ws.d_tok_in.write(0, bytemuck::cast_slice(&i32s))?;
            self.forward_chunk_impl(self.ws.d_tok_in.ptr(), m, self.pos, false, is_last)?;
            self.pos += m;
            self.hist.extend_from_slice(&ids[off..off + m]);
            off += m;
        }
        self.stream.synchronize()?;
        let mut out = vec![0.0f32; self.weights.vocab_local];
        self.ws.logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_to_logits_local(ids)
    }

    pub fn read_local_argmax(&self) -> Result<(f32, u32)> {
        let mut val = [0.0f32; 1];
        let mut idx = [0i32; 1];
        self.ws.d_argmax_val.read(0, bytemuck::cast_slice_mut(&mut val))?;
        self.ws.d_argmax_idx.read(0, bytemuck::cast_slice_mut(&mut idx))?;
        Ok((val[0], idx[0] as u32))
    }

    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.weights.vocab_local];
        self.ws.logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn step_decode_local(&mut self, tok: u32) -> Result<(f32, u32)> {
        ensure!(self.pos < self.ctx_len, "context limit {} reached", self.ctx_len);
        let t_i32 = [tok as i32];
        let p_i32 = [self.pos as i32];
        self.ws.d_tok_in.write(0, bytemuck::cast_slice(&t_i32))?;
        self.ws.d_pos.write(0, bytemuck::cast_slice(&p_i32))?;

        if !self.no_graph {
            if self.decode_graph.is_none() {
                let cap = Graph::begin_capture_relaxed(&self.stream)?;
                let cap_res = self.forward_chunk_impl(self.ws.d_tok_in.ptr(), 1, 0, true, true);
                let g = cap.end()?;
                cap_res?;
                self.decode_graph = Some(g.instantiate(0)?);
            }
            self.decode_graph.as_ref().unwrap().launch(&self.stream)?;
        } else {
            self.forward_chunk_impl(self.ws.d_tok_in.ptr(), 1, self.pos, false, true)?;
        }
        self.stream.synchronize()?;
        self.pos += 1;
        self.hist.push(tok);
        self.read_local_argmax()
    }

    pub fn step_decode(&mut self, tok: u32) -> Result<u32> {
        Ok(self.step_decode_local(tok)?.1)
    }

    pub fn generate_stream<F>(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: CudaSampleCfg,
        mut sink: F,
    ) -> Result<CudaSpecStats>
    where
        F: FnMut(u32) -> bool,
    {
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            return Ok(stats);
        }
        let logits = self.prefill_to_logits_local(prompt)?;
        let mut tok = sample_logits_cpu(&logits, &sample, self.pos);
        if !sink(tok) {
            return Ok(stats);
        }
        for _ in 1..max_new {
            if self.pos >= self.ctx_len {
                break;
            }
            let (_, greedy_tok) = self.step_decode_local(tok)?;
            tok = if sample.is_greedy() {
                greedy_tok
            } else {
                let l = self.read_local_logits()?;
                sample_logits_cpu(&l, &sample, self.pos)
            };
            stats.rounds += 1;
            if !sink(tok) {
                break;
            }
        }
        Ok(stats)
    }
}

pub(crate) fn sample_logits_cpu(logits: &[f32], cfg: &CudaSampleCfg, step: usize) -> u32 {
    if cfg.is_greedy() {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }
    let inv_t = 1.0 / cfg.temp.max(1e-6);
    let mut pairs: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v * inv_t)).collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if cfg.top_k > 0 && cfg.top_k < pairs.len() {
        pairs.truncate(cfg.top_k);
    }
    let mx = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs.iter().map(|&(i, v)| (i, (v - mx).exp())).collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
    for p in &mut probs {
        p.1 /= sum;
    }
    if cfg.min_p > 0.0 {
        let cut = probs[0].1 * cfg.min_p;
        probs.retain(|x| x.1 >= cut);
    }
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for p in &probs {
            cum += p.1;
            keep += 1;
            if cum >= cfg.top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
    }
    let renorm: f32 = probs.iter().map(|x| x.1).sum();
    let seed = inkling_sample_seed(0x9e37_79b9_7f4a_7c15, step);
    let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32) * renorm;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if u <= acc {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}

// ============================================================================
// Glm5Engine: TP=1 local, TP=2 local, and TP=2 RoCEv2 RDMA cluster (--peer)
// ============================================================================

#[derive(Clone, Serialize, Deserialize)]
enum Glm5WireCmd {
    Reset,
    PrimePrefix {
        prefix: Vec<u32>,
    },
    EvalLogits {
        ids: Vec<u32>,
    },
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        greedy: bool,
        epoch: u64,
    },
    Shutdown,
}

#[derive(Serialize, Deserialize)]
enum Glm5WireAck {
    Ok,
    PrimePrefix(usize),
    Logits(Vec<f32>),
    Err(String),
}

enum Glm5LocalCmd {
    Reset,
    PrimePrefix(Vec<u32>),
    EvalLogits(Vec<u32>),
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        greedy: bool,
        step_tx: mpsc::Sender<LocalStepMsg>,
        step_rx: mpsc::Receiver<LocalStepReply>,
    },
    Shutdown,
}

enum LocalStepMsg {
    Argmax(f32, u32),
    Logits(Vec<f32>),
}

struct LocalStepReply {
    tok: u32,
    keep_going: bool,
}

enum Glm5LocalAck {
    Ok,
    PrimePrefix(usize),
    Logits(Vec<f32>),
    Err(String),
}

enum Glm5PeerLink {
    Local {
        cmd_tx: mpsc::Sender<Glm5LocalCmd>,
        ack_rx: mpsc::Receiver<Glm5LocalAck>,
        handle: Option<JoinHandle<()>>,
        _comm: Arc<Tp2Comm>,
    },
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        _comm: Arc<Tp2Comm>,
    },
}

pub struct Glm5Tp2 {
    rank0: Glm5Runner,
    peer: Glm5PeerLink,
    is_cluster: bool,
}

impl Glm5Tp2 {
    fn open_local(
        dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        dev0: Device,
        dev1: Device,
    ) -> Result<Self> {
        let cfg = Glm5Config::from_dir(dir)?;
        let eff_chunk = chunk.clamp(1, ctx_len.max(1));
        let syncs_per_step = (2 * cfg.num_hidden_layers) as i32;
        let ctx0 = CudaContext::primary(&dev0)?;
        let ctx1 = CudaContext::primary(&dev1)?;
        let sm0 = Sm::from_cc(dev0.compute_capability()?);
        let sm1 = Sm::from_cc(dev1.compute_capability()?);
        let k0 = Kernels::load_auto(&ctx0, sm0)?;
        let k1 = Kernels::load_auto(&ctx1, sm1)?;

        let comm = if dev0.ordinal() == dev1.ordinal() {
            Arc::new(Tp2Comm::open_host_for_test(
                &ctx0,
                &ctx1,
                eff_chunk,
                cfg.hidden_size,
                syncs_per_step,
                TpBulkMode::DirectPush,
            )?)
        } else {
            Arc::new(Tp2Comm::open_auto(
                &ctx0,
                &ctx1,
                &k0,
                &k1,
                eff_chunk,
                cfg.hidden_size,
                syncs_per_step,
            )?)
        };
        let ep0 = comm.endpoints[0].clone();
        let ep1 = comm.endpoints[1].clone();

        let dir_owned = dir.to_path_buf();
        let (cmd_tx, cmd_rx) = mpsc::channel::<Glm5LocalCmd>();
        let (ack_tx, ack_rx) = mpsc::channel::<Glm5LocalAck>();
        let (init_tx, init_rx) = mpsc::channel::<Result<()>>();

        let handle = std::thread::Builder::new()
            .name("glm5-tp-rank1".into())
            .spawn(move || {
                let runner = Glm5Runner::open_rank(
                    &dir_owned,
                    ctx_len,
                    eff_chunk,
                    opts,
                    dev1,
                    Glm5TpShard { rank: 1, world: 2 },
                    Some(ep1),
                );
                let mut r1 = match runner {
                    Ok(r) => {
                        let _ = init_tx.send(Ok(()));
                        r
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        Glm5LocalCmd::Reset => {
                            let ack = match r1.reset() {
                                Ok(()) => Glm5LocalAck::Ok,
                                Err(e) => Glm5LocalAck::Err(e.to_string()),
                            };
                            let _ = ack_tx.send(ack);
                        }
                        Glm5LocalCmd::PrimePrefix(prefix) => {
                            let ack = match r1.prime_prefix(&prefix) {
                                Ok(n) => Glm5LocalAck::PrimePrefix(n),
                                Err(e) => Glm5LocalAck::Err(e.to_string()),
                            };
                            let _ = ack_tx.send(ack);
                        }
                        Glm5LocalCmd::EvalLogits(ids) => {
                            let ack = match r1.prefill_to_logits_local(&ids) {
                                Ok(v) => Glm5LocalAck::Logits(v),
                                Err(e) => Glm5LocalAck::Err(e.to_string()),
                            };
                            let _ = ack_tx.send(ack);
                        }
                        Glm5LocalCmd::Generate {
                            prompt,
                            max_new,
                            greedy,
                            step_tx,
                            step_rx,
                        } => {
                            let res: Result<()> = (|| {
                                if max_new == 0 {
                                    return Ok(());
                                }
                                let l = r1.prefill_to_logits_local(&prompt)?;
                                if greedy {
                                    let (v, idx) = r1.read_local_argmax()?;
                                    let _ = step_tx.send(LocalStepMsg::Argmax(v, idx));
                                } else {
                                    let _ = step_tx.send(LocalStepMsg::Logits(l));
                                }
                                let Ok(mut rep) = step_rx.recv() else { return Ok(()) };
                                if !rep.keep_going {
                                    return Ok(());
                                }
                                for _ in 1..max_new {
                                    if r1.pos >= r1.ctx_len {
                                        break;
                                    }
                                    let (v, idx) = r1.step_decode_local(rep.tok)?;
                                    if greedy {
                                        let _ = step_tx.send(LocalStepMsg::Argmax(v, idx));
                                    } else {
                                        let _ = step_tx.send(LocalStepMsg::Logits(r1.read_local_logits()?));
                                    }
                                    let Ok(next_rep) = step_rx.recv() else { break };
                                    rep = next_rep;
                                    if !rep.keep_going {
                                        break;
                                    }
                                }
                                Ok(())
                            })();
                            let ack = match res {
                                Ok(()) => Glm5LocalAck::Ok,
                                Err(e) => Glm5LocalAck::Err(e.to_string()),
                            };
                            let _ = ack_tx.send(ack);
                        }
                        Glm5LocalCmd::Shutdown => break,
                    }
                }
            })?;

        let rank0 = Glm5Runner::open_rank(
            dir,
            ctx_len,
            eff_chunk,
            opts,
            dev0,
            Glm5TpShard { rank: 0, world: 2 },
            Some(ep0),
        )?;
        init_rx
            .recv()
            .map_err(|_| anyhow!("Glm5 TP rank 1 init channel closed"))??;

        Ok(Self {
            rank0,
            peer: Glm5PeerLink::Local {
                cmd_tx,
                ack_rx,
                handle: Some(handle),
                _comm: comm,
            },
            is_cluster: false,
        })
    }

    fn open_cluster(
        dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let cfg = Glm5Config::from_dir(dir)?;
        let eff_chunk = chunk.clamp(1, ctx_len.max(1));
        let syncs_per_step = (2 * cfg.num_hidden_layers) as i32;
        let slot_stride_elems = (eff_chunk.max(16) * cfg.hidden_size.max(256)).next_multiple_of(128);
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let abs_dir = resolve_cluster_path(dir)?;

        let hs = ClusterHandshake::new(
            ClusterEngineKind::Glm5,
            abs_dir.to_string_lossy(),
            None,
            None,
            ctx_len,
            eff_chunk,
            0,
            serde_json::json!({
                "slot_stride_elems": slot_stride_elems,
                "syncs_per_step": syncs_per_step,
            })
            .to_string(),
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = CudaContext::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            slot_stride_elems,
            syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm = Arc::new(comm);
        let ep0 = comm.endpoints[0].clone();

        let rank0 = Glm5Runner::open_rank(
            dir,
            ctx_len,
            eff_chunk,
            opts,
            dev0,
            Glm5TpShard { rank: 0, world: 2 },
            Some(ep0),
        )?;

        Ok(Self {
            rank0,
            peer: Glm5PeerLink::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                _comm: comm,
            },
            is_cluster: true,
        })
    }

    fn send_remote(&self, cmd: &Glm5WireCmd) -> Result<()> {
        let Glm5PeerLink::Remote { master, .. } = &self.peer else {
            unreachable!()
        };
        let payload_json = serde_json::to_string(cmd)?;
        let mut m = master.lock().map_err(|_| anyhow!("cluster master lock poisoned"))?;
        m.conn_mut().send_frame(
            &ClusterCmd::Rpc {
                op: "glm5".to_string(),
                payload_json,
            },
            &[],
        )
    }

    fn recv_remote(&self) -> Result<Glm5WireAck> {
        let Glm5PeerLink::Remote { master, .. } = &self.peer else {
            unreachable!()
        };
        let mut m = master.lock().map_err(|_| anyhow!("cluster master lock poisoned"))?;
        let (ack, _) = m.conn_mut().recv_frame::<ClusterAck>()?;
        match ack {
            ClusterAck::Ok { payload_json } => Ok(serde_json::from_str(&payload_json)?),
            ClusterAck::Err { message } => bail!("Glm5 remote rank 1 error: {message}"),
            other => bail!("unexpected Glm5 remote ack: {other:?}"),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match &self.peer {
            Glm5PeerLink::Local { cmd_tx, ack_rx, .. } => {
                cmd_tx.send(Glm5LocalCmd::Reset).map_err(|_| anyhow!("rank 1 closed"))?;
                let r0 = self.rank0.reset();
                let a1 = ack_rx.recv().map_err(|_| anyhow!("rank 1 closed"))?;
                r0?;
                if let Glm5LocalAck::Err(e) = a1 {
                    bail!("rank 1 reset error: {e}");
                }
                Ok(())
            }
            Glm5PeerLink::Remote { .. } => {
                self.send_remote(&Glm5WireCmd::Reset)?;
                let r0 = self.rank0.reset();
                let a1 = self.recv_remote()?;
                r0?;
                if let Glm5WireAck::Err(e) = a1 {
                    bail!("remote rank 1 reset error: {e}");
                }
                Ok(())
            }
        }
    }

    fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        match &self.peer {
            Glm5PeerLink::Local { cmd_tx, ack_rx, .. } => {
                cmd_tx
                    .send(Glm5LocalCmd::PrimePrefix(prefix.to_vec()))
                    .map_err(|_| anyhow!("rank 1 closed"))?;
                let r0 = self.rank0.prime_prefix(prefix);
                let a1 = ack_rx.recv().map_err(|_| anyhow!("rank 1 closed"))?;
                let n = r0?;
                match a1 {
                    Glm5LocalAck::PrimePrefix(_) => Ok(n),
                    Glm5LocalAck::Err(e) => bail!("rank 1 prime_prefix error: {e}"),
                    _ => bail!("unexpected rank 1 ack"),
                }
            }
            Glm5PeerLink::Remote { .. } => {
                self.send_remote(&Glm5WireCmd::PrimePrefix {
                    prefix: prefix.to_vec(),
                })?;
                let r0 = self.rank0.prime_prefix(prefix);
                let a1 = self.recv_remote()?;
                let n = r0?;
                match a1 {
                    Glm5WireAck::PrimePrefix(_) => Ok(n),
                    Glm5WireAck::Err(e) => bail!("remote rank 1 prime_prefix error: {e}"),
                    _ => bail!("unexpected remote ack"),
                }
            }
        }
    }

    fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match &self.peer {
            Glm5PeerLink::Local { cmd_tx, ack_rx, .. } => {
                cmd_tx
                    .send(Glm5LocalCmd::EvalLogits(ids.to_vec()))
                    .map_err(|_| anyhow!("rank 1 closed"))?;
                let mut l0 = self.rank0.prefill_to_logits_local(ids)?;
                let a1 = ack_rx.recv().map_err(|_| anyhow!("rank 1 closed"))?;
                match a1 {
                    Glm5LocalAck::Logits(l1) => {
                        l0.extend_from_slice(&l1);
                        Ok(l0)
                    }
                    Glm5LocalAck::Err(e) => bail!("rank 1 eval_logits error: {e}"),
                    _ => bail!("unexpected rank 1 ack"),
                }
            }
            Glm5PeerLink::Remote { .. } => {
                self.send_remote(&Glm5WireCmd::EvalLogits { ids: ids.to_vec() })?;
                let mut l0 = self.rank0.prefill_to_logits_local(ids)?;
                let a1 = self.recv_remote()?;
                match a1 {
                    Glm5WireAck::Logits(l1) => {
                        l0.extend_from_slice(&l1);
                        Ok(l0)
                    }
                    Glm5WireAck::Err(e) => bail!("remote rank 1 eval_logits error: {e}"),
                    _ => bail!("unexpected remote ack"),
                }
            }
        }
    }

    fn generate_stream<F>(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: CudaSampleCfg,
        mut sink: F,
    ) -> Result<CudaSpecStats>
    where
        F: FnMut(u32) -> bool,
    {
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            return Ok(stats);
        }
        let greedy = sample.is_greedy();

        match &self.peer {
            Glm5PeerLink::Local { cmd_tx, ack_rx, .. } => {
                let (step_tx, step_rx_local) = mpsc::channel::<LocalStepMsg>();
                let (rep_tx_local, step_rx) = mpsc::channel::<LocalStepReply>();
                cmd_tx
                    .send(Glm5LocalCmd::Generate {
                        prompt: prompt.to_vec(),
                        max_new,
                        greedy,
                        step_tx,
                        step_rx,
                    })
                    .map_err(|_| anyhow!("rank 1 closed"))?;

                let mut l0 = self.rank0.prefill_to_logits_local(prompt)?;
                let mut tok = if greedy {
                    let (v0, i0) = self.rank0.read_local_argmax()?;
                    let LocalStepMsg::Argmax(v1, i1) = step_rx_local.recv().map_err(|_| anyhow!("rank 1 closed"))? else {
                        bail!("expected argmax from rank 1");
                    };
                    pick_best_argmax(v0, i0, v1, i1)
                } else {
                    let LocalStepMsg::Logits(l1) = step_rx_local.recv().map_err(|_| anyhow!("rank 1 closed"))? else {
                        bail!("expected logits from rank 1");
                    };
                    l0.extend_from_slice(&l1);
                    sample_logits_cpu(&l0, &sample, self.rank0.pos)
                };
                let mut keep = sink(tok) && max_new > 1 && self.rank0.pos < self.rank0.ctx_len;
                let _ = rep_tx_local.send(LocalStepReply { tok, keep_going: keep });

                let mut emitted = 1usize;
                while keep && emitted < max_new && self.rank0.pos < self.rank0.ctx_len {
                    let (v0, i0) = self.rank0.step_decode_local(tok)?;
                    tok = if greedy {
                        let LocalStepMsg::Argmax(v1, i1) = step_rx_local.recv().map_err(|_| anyhow!("rank 1 closed"))? else {
                            bail!("expected argmax from rank 1");
                        };
                        pick_best_argmax(v0, i0, v1, i1)
                    } else {
                        let mut full = self.rank0.read_local_logits()?;
                        let LocalStepMsg::Logits(l1) = step_rx_local.recv().map_err(|_| anyhow!("rank 1 closed"))? else {
                            bail!("expected logits from rank 1");
                        };
                        full.extend_from_slice(&l1);
                        sample_logits_cpu(&full, &sample, self.rank0.pos)
                    };
                    stats.rounds += 1;
                    emitted += 1;
                    keep = sink(tok) && emitted < max_new && self.rank0.pos < self.rank0.ctx_len;
                    let _ = rep_tx_local.send(LocalStepReply { tok, keep_going: keep });
                }

                let a1 = ack_rx.recv().map_err(|_| anyhow!("rank 1 closed"))?;
                if let Glm5LocalAck::Err(e) = a1 {
                    bail!("rank 1 generate error: {e}");
                }
                Ok(stats)
            }
            Glm5PeerLink::Remote {
                mailbox, next_epoch, ..
            } => {
                let epoch = next_epoch.fetch_add(1, Ordering::AcqRel);
                let mut seq = epoch << 24;
                self.send_remote(&Glm5WireCmd::Generate {
                    prompt: prompt.to_vec(),
                    max_new,
                    greedy,
                    epoch,
                })?;

                let mut l0 = self.rank0.prefill_to_logits_local(prompt)?;
                let mut tok = if greedy {
                    let (v0, i0) = self.rank0.read_local_argmax()?;
                    let raw = mailbox
                        .recv_bytes(seq)
                        .ok_or_else(|| anyhow!("RDMA mailbox closed waiting for rank 1 argmax"))?;
                    seq += 1;
                    let (v1, i1) = unpack_argmax(&raw)?;
                    pick_best_argmax(v0, i0, v1, i1)
                } else {
                    let raw = mailbox
                        .recv_bytes(seq)
                        .ok_or_else(|| anyhow!("RDMA mailbox closed waiting for rank 1 logits"))?;
                    seq += 1;
                    let l1: &[f32] = bytemuck::cast_slice(&raw);
                    l0.extend_from_slice(l1);
                    sample_logits_cpu(&l0, &sample, self.rank0.pos)
                };
                let mut keep = sink(tok) && max_new > 1 && self.rank0.pos < self.rank0.ctx_len;
                mailbox.send_bytes(seq, &pack_step_reply(tok, keep))?;
                seq += 1;

                let mut emitted = 1usize;
                while keep && emitted < max_new && self.rank0.pos < self.rank0.ctx_len {
                    let (v0, i0) = self.rank0.step_decode_local(tok)?;
                    tok = if greedy {
                        let raw = mailbox
                            .recv_bytes(seq)
                            .ok_or_else(|| anyhow!("RDMA mailbox closed during decode"))?;
                        seq += 1;
                        let (v1, i1) = unpack_argmax(&raw)?;
                        pick_best_argmax(v0, i0, v1, i1)
                    } else {
                        let mut full = self.rank0.read_local_logits()?;
                        let raw = mailbox
                            .recv_bytes(seq)
                            .ok_or_else(|| anyhow!("RDMA mailbox closed during decode"))?;
                        seq += 1;
                        full.extend_from_slice(bytemuck::cast_slice(&raw));
                        sample_logits_cpu(&full, &sample, self.rank0.pos)
                    };
                    stats.rounds += 1;
                    emitted += 1;
                    keep = sink(tok) && emitted < max_new && self.rank0.pos < self.rank0.ctx_len;
                    mailbox.send_bytes(seq, &pack_step_reply(tok, keep))?;
                    seq += 1;
                }

                let a1 = self.recv_remote()?;
                if let Glm5WireAck::Err(e) = a1 {
                    bail!("remote rank 1 generate error: {e}");
                }
                Ok(stats)
            }
        }
    }

    fn shutdown(&mut self) {
        match &mut self.peer {
            Glm5PeerLink::Local { cmd_tx, handle, .. } => {
                let _ = cmd_tx.send(Glm5LocalCmd::Shutdown);
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
            Glm5PeerLink::Remote { master, mailbox, .. } => {
                if let Ok(mut m) = master.lock() {
                    if let Ok(payload_json) = serde_json::to_string(&Glm5WireCmd::Shutdown) {
                        let _ = m.conn_mut().send_frame(
                            &ClusterCmd::Rpc {
                                op: "glm5".to_string(),
                                payload_json,
                            },
                            &[],
                        );
                    }
                    mailbox.abort();
                    m.shutdown_sync(std::time::Duration::from_secs(5));
                } else {
                    mailbox.abort();
                }
            }
        }
    }
}

impl Drop for Glm5Tp2 {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn pick_best_argmax(v0: f32, i0: u32, v1: f32, i1: u32) -> u32 {
    if v1 > v0 || (v1 == v0 && i1 < i0) {
        i1
    } else {
        i0
    }
}

fn pack_argmax(v: f32, idx: u32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&v.to_le_bytes());
    b[4..8].copy_from_slice(&idx.to_le_bytes());
    b
}

fn unpack_argmax(raw: &[u8]) -> Result<(f32, u32)> {
    ensure!(raw.len() == 8, "bad argmax payload len {}", raw.len());
    let v = f32::from_le_bytes(raw[..4].try_into().unwrap());
    let idx = u32::from_le_bytes(raw[4..8].try_into().unwrap());
    Ok((v, idx))
}

fn pack_step_reply(tok: u32, keep: bool) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&tok.to_le_bytes());
    b[4..8].copy_from_slice(&(u32::from(keep)).to_le_bytes());
    b
}

fn unpack_step_reply(raw: &[u8]) -> Result<(u32, bool)> {
    ensure!(raw.len() == 8, "bad step reply payload len {}", raw.len());
    let tok = u32::from_le_bytes(raw[..4].try_into().unwrap());
    let keep = u32::from_le_bytes(raw[4..8].try_into().unwrap()) != 0;
    Ok((tok, keep))
}

pub enum Glm5Engine {
    Single(Box<Glm5Runner>),
    Tp2(Box<Glm5Tp2>),
}

impl Glm5Engine {
    pub fn open(
        dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices: Option<&[i32]>,
    ) -> Result<Self> {
        ensure!(
            matches!(tp_size, 1 | 2),
            "Glm5Engine supports TP=1 or TP=2, got --tp {tp_size}"
        );
        if tp_size == 1 {
            let dev0 = match devices {
                Some(ds) if !ds.is_empty() => Device::get(ds[0] as usize)?,
                _ => resolve_tp_devices(1, None)?[0],
            };
            let r = Glm5Runner::open_rank(
                dir,
                ctx_len,
                chunk,
                opts,
                dev0,
                Glm5TpShard::single(),
                None,
            )?;
            Ok(Self::Single(Box::new(r)))
        } else {
            let (d0, d1) = match devices {
                Some(ds) if ds.len() == 2 => {
                    (Device::get(ds[0] as usize)?, Device::get(ds[1] as usize)?)
                }
                _ => {
                    let devs = resolve_tp_devices(2, None)?;
                    (devs[0], devs[1])
                }
            };
            Ok(Self::Tp2(Box::new(Glm5Tp2::open_local(
                dir, ctx_len, chunk, opts, d0, d1,
            )?)))
        }
    }

    pub fn open_cluster(
        dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        Ok(Self::Tp2(Box::new(Glm5Tp2::open_cluster(
            dir, ctx_len, chunk, opts, peer,
        )?)))
    }

    pub fn cfg(&self) -> &Glm5Config {
        match self {
            Self::Single(r) => r.cfg(),
            Self::Tp2(t) => t.rank0.cfg(),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Single(r) => r.reset(),
            Self::Tp2(t) => t.reset(),
        }
    }

    pub fn shutdown_cluster(&mut self) {
        if let Self::Tp2(t) = self {
            t.shutdown();
        }
    }

    pub fn has_draft(&self) -> bool {
        false
    }

    pub fn kv_fp8(&self) -> bool {
        false
    }

    pub fn num_slots(&self) -> usize {
        1
    }

    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::Single(r) => r.ctx_len(),
            Self::Tp2(t) => t.rank0.ctx_len(),
        }
    }

    pub fn backend_summary(&self) -> String {
        match self {
            Self::Single(_) => "cuda (glm5_next TP=1)".to_string(),
            Self::Tp2(t) if t.is_cluster => "cuda (glm5_next TP=2 RDMA)".to_string(),
            Self::Tp2(_) => "cuda (glm5_next TP=2)".to_string(),
        }
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        match self {
            Self::Single(r) => r.prime_prefix(prefix),
            Self::Tp2(t) => t.prime_prefix(prefix),
        }
    }

    pub fn last_prefix_hit(&self) -> usize {
        match self {
            Self::Single(r) => r.last_prefix_hit(),
            Self::Tp2(t) => t.rank0.last_prefix_hit(),
        }
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Single(r) => r.eval_logits(ids),
            Self::Tp2(t) => t.eval_logits(ids),
        }
    }

    pub fn generate_stream<F>(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: CudaSampleCfg,
        sink: F,
    ) -> Result<CudaSpecStats>
    where
        F: FnMut(u32) -> bool,
    {
        match self {
            Self::Single(r) => r.generate_stream(prompt, max_new, sample, sink),
            Self::Tp2(t) => t.generate_stream(prompt, max_new, sample, sink),
        }
    }
}

pub fn run_glm5_worker(
    hs: ClusterHandshake,
    conn: &mut ClusterConn,
    device: usize,
) -> Result<()> {
    let dev = Device::get(device)?;
    let ctx = CudaContext::primary(&dev)?;
    let extra: serde_json::Value = serde_json::from_str(&hs.opts_json)?;
    let slot_stride_elems = extra["slot_stride_elems"].as_u64().unwrap_or(16 * 4096) as usize;
    let syncs_per_step = extra["syncs_per_step"].as_i64().unwrap_or(90) as i32;

    let peer_ip_hint: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });
    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        slot_stride_elems,
        syncs_per_step,
        peer_ip_hint,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let ep1 = comm.endpoints[1].clone();

    let mut r1 = Glm5Runner::open_rank(
        Path::new(&hs.model_path),
        hs.ctx_len,
        hs.chunk,
        CudaOpts::fast(false),
        dev,
        Glm5TpShard { rank: 1, world: 2 },
        Some(ep1),
    )?;

    loop {
        let (cmd, _) = match conn.recv_frame::<ClusterCmd>() {
            Ok(v) => v,
            Err(_) => break,
        };
        let ClusterCmd::Rpc { op, payload_json } = cmd else {
            break;
        };
        if op != "glm5" {
            let _ = conn.send_frame(
                &ClusterAck::Err {
                    message: format!("unknown glm5 op {op}"),
                },
                &[],
            );
            continue;
        }
        let wire: Glm5WireCmd = serde_json::from_str(&payload_json)?;
        let ack = match wire {
            Glm5WireCmd::Reset => match r1.reset() {
                Ok(()) => Glm5WireAck::Ok,
                Err(e) => Glm5WireAck::Err(e.to_string()),
            },
            Glm5WireCmd::PrimePrefix { prefix } => match r1.prime_prefix(&prefix) {
                Ok(n) => Glm5WireAck::PrimePrefix(n),
                Err(e) => Glm5WireAck::Err(e.to_string()),
            },
            Glm5WireCmd::EvalLogits { ids } => match r1.prefill_to_logits_local(&ids) {
                Ok(l) => Glm5WireAck::Logits(l),
                Err(e) => Glm5WireAck::Err(e.to_string()),
            },
            Glm5WireCmd::Generate {
                prompt,
                max_new,
                greedy,
                epoch,
            } => {
                let res: Result<()> = (|| {
                    if max_new == 0 {
                        return Ok(());
                    }
                    let mut seq = epoch << 24;
                    let l = r1.prefill_to_logits_local(&prompt)?;
                    if greedy {
                        let (v, idx) = r1.read_local_argmax()?;
                        mailbox.send_bytes(seq, &pack_argmax(v, idx))?;
                    } else {
                        mailbox.send_bytes(seq, bytemuck::cast_slice(&l))?;
                    }
                    seq += 1;

                    let raw = mailbox
                        .recv_bytes(seq)
                        .ok_or_else(|| anyhow!("RDMA mailbox closed waiting for step reply"))?;
                    seq += 1;
                    let (mut tok, mut keep) = unpack_step_reply(&raw)?;
                    let mut emitted = 1usize;
                    while keep && emitted < max_new && r1.pos < r1.ctx_len {
                        let (v, idx) = r1.step_decode_local(tok)?;
                        if greedy {
                            mailbox.send_bytes(seq, &pack_argmax(v, idx))?;
                        } else {
                            let l = r1.read_local_logits()?;
                            mailbox.send_bytes(seq, bytemuck::cast_slice(&l))?;
                        }
                        seq += 1;
                        let raw = mailbox
                            .recv_bytes(seq)
                            .ok_or_else(|| anyhow!("RDMA mailbox closed during decode"))?;
                        seq += 1;
                        let (nt, nk) = unpack_step_reply(&raw)?;
                        tok = nt;
                        keep = nk;
                        emitted += 1;
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => Glm5WireAck::Ok,
                    Err(e) => Glm5WireAck::Err(e.to_string()),
                }
            }
            Glm5WireCmd::Shutdown => {
                let _ = conn.send_frame(
                    &ClusterAck::Ok {
                        payload_json: serde_json::to_string(&Glm5WireAck::Ok)?,
                    },
                    &[],
                );
                break;
            }
        };
        conn.send_frame(
            &ClusterAck::Ok {
                payload_json: serde_json::to_string(&ack)?,
            },
            &[],
        )?;
    }
    mailbox.abort();
    Ok(())
}
