#![allow(dead_code)]
//! Dynamic Mistral 5 (NemoChonk Nano & Flash) `params.json` configuration parser.

use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct ParamsJson {
    pub dim: u32,
    pub n_layers: u32,
    pub head_dim: u32,
    pub hidden_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub norm_eps: f32,
    pub vocab_size: u32,
    pub max_position_embeddings: Option<u32>,
    pub hybrid_layer_pattern: String,
    pub squared_relu_tanh_clamp_scale: f32,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub gdp: GdpConfig,
    pub residual: ResidualWrapper,
    pub mtp: Option<MtpConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    pub topk: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub norm_eps: Option<f32>,
    pub sharing: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub routed_scale: f32,
    pub expert_hidden_dim: u32,
    pub num_shared_experts: u32,
    pub expert_latent_dim: u32,
    pub router_bias_space: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpDecayConfig {
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: u32,
    pub n_v_heads: u32,
    pub qk_head_dim: u32,
    pub v_head_dim: u32,
    pub conv_kernel_size: u32,
    pub num_householder: u32,
    pub decay: Option<GdpDecayConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualRetention {
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: u32,
    pub retention: WideResidualRetention,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualWrapper {
    pub wide_residual: WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub n_layers: u32,
    pub depth: u32,
    pub is_moe: Option<bool>,
    pub shortcut_moe: Option<bool>,
    pub dsa: Option<DsaConfig>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    Gdp = 0,
    Dsa = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None = 0,
    Dense = 1,
    Moe = 2,
}

#[derive(Debug, Clone)]
pub struct BlockSpec {
    pub block_idx: u32,
    pub mixer_sublayer_idx: u32,
    pub ffn_sublayer_idx: u32,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    pub has_indexer: bool,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub raw: ParamsJson,
    pub blocks: Vec<BlockSpec>,
    pub n_gdp_layers: u32,
    pub n_dsa_layers: u32,
    pub n_moe_layers: u32,
    pub n_dense_layers: u32,
    pub router_bias_on_logits: bool,
    pub gdp_has_decay_lb: bool,
    pub gdp_decay_lb: f32,
    pub mtp_has_shortcut: bool,
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let path = model_dir.join("params.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
        let raw: ParamsJson =
            serde_json::from_str(&text).map_err(|e| format!("Invalid params.json: {e}"))?;

        let pattern = raw.hybrid_layer_pattern.as_bytes();
        if pattern.len() != raw.n_layers as usize {
            return Err(format!(
                "hybrid_layer_pattern len {} != n_layers {}",
                pattern.len(),
                raw.n_layers
            ));
        }

        let sharing_vec: Vec<String> = raw
            .dsa
            .sharing
            .as_deref()
            .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default();

        let mut blocks: Vec<BlockSpec> = Vec::new();
        for (sub_idx, &ch) in pattern.iter().enumerate() {
            match ch {
                b'M' => {
                    blocks.push(BlockSpec {
                        block_idx: blocks.len() as u32,
                        mixer_sublayer_idx: sub_idx as u32,
                        ffn_sublayer_idx: sub_idx as u32,
                        mixer: MixerKind::Gdp,
                        ffn: FfnKind::None,
                        has_indexer: false,
                    });
                }
                b'*' => {
                    let has_idx = if sub_idx < sharing_vec.len() {
                        sharing_vec[sub_idx] == "full"
                    } else {
                        true
                    };
                    blocks.push(BlockSpec {
                        block_idx: blocks.len() as u32,
                        mixer_sublayer_idx: sub_idx as u32,
                        ffn_sublayer_idx: sub_idx as u32,
                        mixer: MixerKind::Dsa,
                        ffn: FfnKind::None,
                        has_indexer: has_idx,
                    });
                }
                b'-' => {
                    let last = blocks.last_mut().ok_or("FFN before mixer")?;
                    last.ffn = FfnKind::Dense;
                    last.ffn_sublayer_idx = sub_idx as u32;
                }
                b'E' => {
                    let last = blocks.last_mut().ok_or("MoE before mixer")?;
                    last.ffn = FfnKind::Moe;
                    // In consolidated Mistral 5 safetensors, MoE weights live under the mixer sublayer index!
                    last.ffn_sublayer_idx = last.mixer_sublayer_idx;
                }
                other => return Err(format!("Unknown hybrid_layer_pattern char '{}'", other as char)),
            }
        }

        let n_gdp_layers = blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count() as u32;
        let n_dsa_layers = blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count() as u32;
        let n_moe_layers = blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count() as u32;
        let n_dense_layers = blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count() as u32;

        let router_bias_on_logits = raw
            .moe
            .router_bias_space
            .as_deref()
            .unwrap_or("logit")
            == "logit";

        let decay_lb = raw.gdp.decay.as_ref().and_then(|d| d.lower_bound);
        let mtp_has_shortcut = raw
            .mtp
            .as_ref()
            .and_then(|m| m.shortcut_moe)
            .unwrap_or(false);

        Ok(Self {
            raw,
            blocks,
            n_gdp_layers,
            n_dsa_layers,
            n_moe_layers,
            n_dense_layers,
            router_bias_on_logits,
            gdp_has_decay_lb: decay_lb.is_some(),
            gdp_decay_lb: decay_lb.unwrap_or(-1e9),
            mtp_has_shortcut,
        })
    }

    pub fn inferred_name(&self) -> &'static str {
        if self.raw.dim <= 3500 {
            "Mistral-5-Nano-95B-A7B"
        } else {
            "Mistral-5-Flash-422B-A24B"
        }
    }
}
