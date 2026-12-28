//! Deterministic application state for Aperture HUD, Bistable Workbench, and Live Probe Interferometer.

use serde::Deserialize;
use std::collections::{BTreeMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Client {
    Pi,
    Codex,
    OpenCode,
    Freehand,
    Hermes,
    Cline,
    Aider,
    Goose,
    Pdxh,
    #[serde(rename = "openai-sdk")]
    OpenAiSdk,
    #[serde(other)]
    #[default]
    Http,
}

impl Client {
    pub const HARNESSES: [Self; 9] = [
        Self::Pdxh, Self::Pi, Self::Codex, Self::OpenCode, Self::Freehand, Self::Hermes, Self::Cline, Self::Aider, Self::Goose,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Pi => "Pi",
            Self::Codex => "Codex CLI",
            Self::OpenCode => "OpenCode",
            Self::Freehand => "Freehand",
            Self::Hermes => "Hermes",
            Self::Cline => "Cline CLI",
            Self::Aider => "Aider",
            Self::Goose => "Goose",
            Self::Pdxh => "PDXH",
            Self::OpenAiSdk => "OpenAI SDK",
            Self::Http => "HTTP",
        }
    }

    fn command(self, id: &str) -> Option<String> {
        // Nothing here is executed. Copy only a single validated route argument.
        if !crate::tap::safe_route(id) {
            return None;
        }
        let api = "http://127.0.0.1:18080/v1";
        Some(match self {
            Self::Pi => format!("pi --model llama-local/{id}"),
            Self::Codex => format!("codex -c model_provider='\"paradox\"' -m {id}"),
            Self::OpenCode => format!("opencode -m paradox/{id}"),
            Self::Freehand => format!(
                "PARADOX_API_KEY=local-pdx freehand --provider openai-chat --api-base {api} --api-key-env PARADOX_API_KEY --model {id}"
            ),
            Self::Hermes => format!("hermes --model {id}"),
            Self::Cline => format!("cline --provider openai --model {id}"),
            Self::Aider => format!("aider --model openai/{id} --openai-api-base {api} --openai-api-key local-pdx"),
            Self::Goose => format!(
                "OPENAI_API_KEY=local-pdx OPENAI_HOST=http://127.0.0.1:18080 GOOSE_PROVIDER=openai GOOSE_MODEL={id} goose session"
            ),
            Self::Pdxh => format!("PDXH_ENGINE_PORT=18080 pdxh chat {id}"),
            Self::OpenAiSdk | Self::Http => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireSurface {
    Responses,
    Embeddings,
    #[serde(other)]
    #[default]
    ChatCompletions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default)]
pub struct TurnSource {
    pub client_tag: Client,
    pub wire_surface: WireSurface,
    pub queued_requests: u32,
}

impl TurnSource {
    pub fn label(self) -> String {
        let endpoint = match self.wire_surface {
            WireSurface::ChatCompletions => "Chat",
            WireSurface::Responses => "Responses",
            WireSurface::Embeddings => "Embeddings",
        };
        format!("{} · {endpoint}", self.client_tag.label())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Effort off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::XHigh => "Extra high",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct BeaconInfo {
    pub schema_version: u32,
    #[serde(default)]
    pub topology: String,
    pub pid: u32,
    pub listen_addr: String,
    pub backend: String,
    pub arch: String,
    pub device_bdf: String,
    pub device_pseudonym: String,
    pub model_id: String,
    #[serde(default)]
    pub engram_mode: String,
    pub arena_bytes: u64,
    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub vram_total_bytes: u64,
    #[serde(default)]
    pub engram_bytes: u64,
    #[serde(default)]
    pub vision_enabled: bool,
    #[serde(default)]
    pub vision_local_arena: bool,
    #[serde(default)]
    pub vision_offload: bool,
    #[serde(default)]
    pub vision_operator: String,
    #[serde(default)]
    pub vision_device_bdf: String,
    #[serde(default)]
    pub vision_arena_bytes: u64,
    #[serde(default)]
    pub spec_mode: String,
    #[serde(default)]
    pub chat_family: String,
    pub max_ctx: u32,
    pub spec_k: u32,
}

#[derive(Debug, Clone, Copy, Deserialize, Default, PartialEq)]
#[serde(default)]
pub struct TurnMedia {
    pub visual_token_budget: u32,
    pub audio_frames: u32,
    pub audio_ms: f64,
    pub audio_embed_ms: f64,
}

impl TurnMedia {
    fn from_event(v: &serde_json::Value) -> Self {
        Self::deserialize(v).unwrap_or_default()
    }

    pub fn summary(&self, visual_tokens: u32) -> Option<String> {
        let vision = self.visual_token_budget;
        let frames = self.audio_frames;
        let ms = self.audio_ms;
        match (vision > 0, frames > 0) {
            (true, true) => Some(format!("Vision {visual_tokens}/{vision}  ·  Audio {frames} fr  {ms:.1} ms")),
            (true, false) => Some(format!("Vision {visual_tokens}/{vision} tokens")),
            (false, true) => Some(format!("Audio {frames} frames  ·  {ms:.1} ms")),
            (false, false) => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct TurnReceipt {
    pub turn_id: u64,
    #[serde(flatten)]
    pub source: TurnSource,
    #[serde(default)]
    pub batch: u32,
    #[serde(default)]
    pub dim: u32,
    #[serde(default)]
    pub ms: f64,
    #[serde(default)]
    pub p95_ms: f64,
    #[serde(default)]
    pub vectors_s: f64,
    #[serde(default)]
    pub j_per_vec: f64,
    #[serde(default)]
    pub metered: bool,

    #[serde(default)]
    pub start_seq: u64,
    #[serde(default)]
    pub end_seq: u64,
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub steps: u32,
    #[serde(default)]
    pub spec_k: u32,
    #[serde(default)]
    pub ring_pos: u32,
    #[serde(default)]
    pub pp_tok_s: f64,
    #[serde(default)]
    pub tg_tok_s: f64,
    #[serde(default)]
    pub total_joules: f64,
    #[serde(default)]
    pub j_per_tok: f64,
    #[serde(default)]
    pub prefix_reuse_pct: f64,
    #[serde(default)]
    pub pdxe_h2d_bytes: u64,
    #[serde(default)]
    pub visual_tokens: u32,
    #[serde(flatten)]
    pub media: TurnMedia,
    #[serde(default)]
    pub images_encoded: u32,
    #[serde(default)]
    pub images_cached: u32,
    #[serde(default)]
    pub vit_ms: f64,
    #[serde(default)]
    pub j_per_image: f64,
    #[serde(default)]
    pub reasoning_effort: String,
    #[serde(default)]
    pub atem_to_self: bool,
    #[serde(default)]
    pub tool_calls_count: u32,
    #[serde(default)]
    pub last_tool_name: String,
    #[serde(default)]
    pub aborted: bool,
    #[serde(default)]
    pub detached: bool,
    #[serde(default)]
    pub finish_reason: String,
    #[serde(default)]
    pub k_hist: Vec<u32>,
    #[serde(default)]
    pub user_preview: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning: String,
    #[serde(skip)]
    pub inverted: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ParadoxStateSnapshot {
    pub pid: u32,
    pub listen_addr: String,
    pub backend: String,
    pub arch: String,
    pub device_bdf: String,
    pub device_pseudonym: String,
    pub model_id: String,
    #[serde(default)]
    pub engram_mode: String,
    pub arena_bytes: u64,
    pub weight_bytes: u64,
    pub state_bytes: u64,
    pub scratch_bytes: u64,
    pub vram_total_bytes: u64,
    #[serde(default)]
    pub engram_bytes: u64,
    #[serde(default)]
    pub vision_enabled: bool,
    #[serde(default)]
    pub vision_local_arena: bool,
    #[serde(default)]
    pub vision_offload: bool,
    #[serde(default)]
    pub vision_operator: String,
    #[serde(default)]
    pub vision_device_bdf: String,
    #[serde(default)]
    pub vision_arena_bytes: u64,
    #[serde(default)]
    pub spec_mode: String,
    #[serde(default)]
    pub chat_family: String,
    pub max_ctx: u32,
    pub spec_k: u32,
    pub busy: bool,
    #[serde(default)]
    pub active_turn_id: u64,
    #[serde(default)]
    pub active_turn_start_seq: u64,
    #[serde(default)]
    pub latest_seq: u64,
    #[serde(default)]
    pub ring_pos: u32,
    #[serde(default)]
    pub cached_prefix: u32,
    #[serde(default)]
    pub power_w: f64,
    #[serde(default)]
    pub pstate: i32,
    #[serde(default)]
    pub turns: Vec<TurnReceipt>,
}

#[derive(Debug, Clone, Default)]
pub struct ActiveTurn {
    pub turn_id: u64,
    pub source: TurnSource,
    pub cached_tokens: Option<u32>,
    pub start_seq: u64,
    pub user_preview: String,
    pub prompt_tokens: u32,
    pub prefill_pos: u32,
    pub prefill_total: u32,
    pub in_prefill: bool,
    pub thinking: bool,
    pub committed_content: String,
    pub committed_reasoning: String,
    pub drafted_afterimage: String,
    pub accepted_last: u32,
    pub steps: u32,
    pub committed_tokens: u32,
    pub k_hist: Vec<u32>,
    pub pdxe_h2d_total: u64,
    pub spec_k: u32,
    pub visual_tokens: u32,
    pub media: TurnMedia,
    pub reasoning_effort: String,
}

#[derive(Debug, Clone)]
pub struct InstanceState {
    pub beacon: BeaconInfo,
    pub active_dim: u32,
    pub busy: bool,
    pub ring_pos: u32,
    pub cached_prefix: u32,
    pub power_w: f64,
    pub pstate: i32,
    pub inst_tok_s: f64,
    pub inst_j_per_tok: f64,
    pub pdxe_pulse_bytes: u64,
    pub last_seq: u64,
    pub active_turn: Option<ActiveTurn>,
    pub turns: Vec<TurnReceipt>,
    /// Logical pixels from the top of this engine's history. None follows the latest turn.
    pub scroll_y: Option<f32>,
    pub input_text: String,
    pub reasoning_effort: ReasoningEffort,
    pub status: String,
    pub gpu_label: String,
    /// Only decode_step carries the chronological order. Never synthesize it from k_hist.
    pub recent_drafts: VecDeque<u8>,
}

impl InstanceState {
    pub fn encoder(&self) -> bool {
        self.beacon.topology == "ENCODER"
    }

    pub fn from_beacon(beacon: BeaconInfo) -> Self {
        Self {
            gpu_label: beacon.backend.to_ascii_uppercase(),
            beacon,
            active_dim: 0,
            busy: false,
            ring_pos: 0,
            cached_prefix: 0,
            power_w: 0.0,
            pstate: -1,
            inst_tok_s: 0.0,
            inst_j_per_tok: 0.0,
            pdxe_pulse_bytes: 0,
            last_seq: 0,
            active_turn: None,
            turns: Vec::new(),
            scroll_y: None,
            input_text: String::new(),
            reasoning_effort: ReasoningEffort::Off,
            status: String::new(),
            recent_drafts: VecDeque::with_capacity(24),
        }
    }

    pub fn apply_snapshot(&mut self, snap: ParadoxStateSnapshot) {
        self.busy = snap.busy;
        self.ring_pos = snap.ring_pos;
        self.cached_prefix = snap.cached_prefix;
        self.power_w = snap.power_w;
        self.pstate = snap.pstate;
        self.beacon.engram_mode = snap.engram_mode;
        self.beacon.engram_bytes = snap.engram_bytes;
        self.beacon.spec_k = snap.spec_k;
        // Preserve per-turn inversion flags across snapshots
        let old_inv: BTreeMap<u64, bool> = self.turns.iter().map(|t| (t.turn_id, t.inverted)).collect();
        self.turns = snap
            .turns
            .into_iter()
            .map(|mut t| {
                if let Some(&inv) = old_inv.get(&t.turn_id) {
                    t.inverted = inv;
                }
                t
            })
            .collect();
        if self.encoder() {
            self.pstate = -1;
            self.last_seq = snap.latest_seq;
            if let Some(last) = self.turns.last() {
                self.active_dim = last.dim;
                self.ring_pos = last.prompt_tokens;
            }
        }
        if snap.busy && snap.active_turn_id > 0 && self.active_turn.is_none() {
            // Rewind last_seq to active_turn_start_seq - 1 so event stream replays seamlessly
            self.last_seq = snap.active_turn_start_seq.saturating_sub(1);
        } else if !snap.busy {
            self.active_turn = None;
            if self.last_seq == 0 {
                self.last_seq = snap.latest_seq;
            }
        }
    }

    pub fn apply_event_json(&mut self, line: &str) -> bool {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            return false;
        };
        if let Some(seq) = v.get("seq").and_then(|x| x.as_u64()) {
            if seq <= self.last_seq {
                return false;
            }
            self.last_seq = seq;
        }
        let kind = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match kind {
            "batch_start" | "batch" if self.encoder() => {
                let started = kind == "batch_start";
                let Ok(mut t) = serde_json::from_value::<TurnReceipt>(v) else { return false };
                self.active_dim = t.dim;
                self.ring_pos = t.prompt_tokens;
                self.busy = started;
                if !started {
                    t.end_seq = self.last_seq;
                    self.turns.push(t);
                    if self.turns.len() > 32 {
                        self.turns.remove(0);
                    }
                }
                true
            }
            "turn_start" => {
                self.recent_drafts.clear();
                self.inst_tok_s = 0.0;
                self.inst_j_per_tok = 0.0;
                self.status.clear();
                let tid = v.get("turn_id").and_then(|x| x.as_u64()).unwrap_or(0);
                let pt = v.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let sk = v.get("spec_k").and_then(|x| x.as_u64()).unwrap_or(self.beacon.spec_k as u64) as u32;
                let thinking = v.get("thinking").and_then(|x| x.as_bool()).unwrap_or(false);
                let user_preview = v.get("user_preview").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.busy = true;
                self.pdxe_pulse_bytes = 0;
                self.active_turn = Some(ActiveTurn {
                    turn_id: tid,
                    source: TurnSource::deserialize(&v).unwrap_or_default(),
                    start_seq: self.last_seq,
                    user_preview,
                    prompt_tokens: pt,
                    prefill_pos: 0,
                    prefill_total: pt,
                    in_prefill: true,
                    thinking,
                    spec_k: sk,
                    visual_tokens: v.get("visual_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    media: TurnMedia::from_event(&v),
                    ..ActiveTurn::default()
                });
                true
            }
            "turn_cache" => {
                let Some(at) = self.active_turn.as_mut() else { return false };
                if v["turn_id"].as_u64() != Some(at.turn_id) {
                    return false;
                }
                at.cached_tokens = v["cached_tokens"].as_u64().and_then(|n| n.try_into().ok());
                true
            }
            "prefill_chunk" => {
                let pos = v.get("pos").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let total = v.get("total").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let pw = v.get("power_w").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let ps = v.get("pstate").and_then(|x| x.as_i64()).unwrap_or(-1) as i32;
                self.ring_pos = pos;
                if pw > 0.0 {
                    self.power_w = pw;
                }
                if ps >= 0 {
                    self.pstate = ps;
                }
                if let Some(at) = self.active_turn.as_mut() {
                    at.in_prefill = true;
                    at.prefill_pos = pos;
                    at.prefill_total = total;
                }
                true
            }
            "decode_step" => {
                let pos = v.get("pos").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let acc = v.get("accepted_count").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let comm_n = v.get("committed_count").and_then(|x| x.as_u64()).unwrap_or(1) as u32;
                let thinking = v.get("thinking").and_then(|x| x.as_bool()).unwrap_or(false);
                let comm_txt = v.get("committed_text").and_then(|x| x.as_str()).unwrap_or("");
                let draft_txt = v.get("drafted_text").and_then(|x| x.as_str()).unwrap_or("");
                let tps = v.get("inst_tok_s").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let jpt = v.get("inst_j_per_tok").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let pw = v.get("power_w").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let ps = v.get("pstate").and_then(|x| x.as_i64()).unwrap_or(-1) as i32;
                let h2d = v.get("pdxe_h2d_bytes").and_then(|x| x.as_u64()).unwrap_or(0);

                self.busy = true;
                self.ring_pos = pos;
                self.inst_tok_s = tps;
                self.inst_j_per_tok = jpt;
                self.pdxe_pulse_bytes = h2d;
                if self.recent_drafts.len() == 24 {
                    self.recent_drafts.pop_front();
                }
                self.recent_drafts.push_back(acc.min(15) as u8);
                if pw > 0.0 {
                    self.power_w = pw;
                }
                if ps >= 0 {
                    self.pstate = ps;
                }
                let at = self.active_turn.get_or_insert_with(ActiveTurn::default);
                at.in_prefill = false;
                at.thinking = thinking;
                at.accepted_last = acc;
                at.steps += 1;
                at.committed_tokens += comm_n;
                at.pdxe_h2d_total += h2d;
                let idx = acc as usize;
                if idx < 16 {
                    if at.k_hist.len() <= idx {
                        at.k_hist.resize(idx + 1, 0);
                    }
                    at.k_hist[idx] += 1;
                }
                if thinking {
                    at.committed_reasoning.push_str(comm_txt);
                } else {
                    at.committed_content.push_str(comm_txt);
                }
                // Show remaining unaccepted draft tail as amber afterimage
                at.drafted_afterimage.clear();
                if !draft_txt.is_empty() {
                    if let Some(tail) = draft_txt.strip_prefix(comm_txt) {
                        at.drafted_afterimage.push_str(tail);
                    } else if draft_txt != comm_txt {
                        at.drafted_afterimage.push_str(draft_txt);
                    }
                }
                true
            }
            "turn_receipt" => {
                let mut tr = TurnReceipt {
                    turn_id: v.get("turn_id").and_then(|x| x.as_u64()).unwrap_or(0),
                    source: TurnSource::deserialize(&v).unwrap_or_default(),
                    prompt_tokens: v.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    cached_tokens: v.get("cached_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    completion_tokens: v.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    steps: v.get("steps").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    spec_k: v.get("spec_k").and_then(|x| x.as_u64()).unwrap_or(self.beacon.spec_k as u64) as u32,
                    ring_pos: v.get("ring_pos").and_then(|x| x.as_u64()).unwrap_or(self.ring_pos as u64) as u32,
                    pp_tok_s: v.get("pp_tok_s").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    tg_tok_s: v.get("tg_tok_s").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    total_joules: v.get("total_joules").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    j_per_tok: v.get("j_per_tok").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    prefix_reuse_pct: v.get("prefix_reuse_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    pdxe_h2d_bytes: v.get("pdxe_h2d_bytes").and_then(|x| x.as_u64()).unwrap_or(0),
                    visual_tokens: v.get("visual_tokens").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    media: TurnMedia::from_event(&v),
                    images_encoded: v.get("images_encoded").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    images_cached: v.get("images_cached").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    vit_ms: v.get("vit_ms").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    j_per_image: v.get("j_per_image").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    reasoning_effort: v.get("reasoning_effort").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    atem_to_self: v.get("atem_to_self").and_then(|x| x.as_bool()).unwrap_or(false),
                    tool_calls_count: v.get("tool_calls_count").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    last_tool_name: v.get("last_tool_name").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    aborted: v.get("aborted").and_then(|x| x.as_bool()).unwrap_or(false),
                    finish_reason: v.get("finish_reason").and_then(|x| x.as_str()).unwrap_or("stop").to_string(),
                    ..TurnReceipt::default()
                };
                if let Some(arr) = v.get("k_hist").and_then(|x| x.as_array()) {
                    tr.k_hist = arr.iter().take(16).map(|item| item.as_u64().unwrap_or(0) as u32).collect();
                }
                if let Some(at) = self.active_turn.take() {
                    tr.user_preview = at.user_preview;
                    tr.content = at.committed_content;
                    tr.reasoning = at.committed_reasoning;
                    tr.start_seq = at.start_seq;
                }
                tr.end_seq = self.last_seq;
                self.cached_prefix = tr.cached_tokens;
                self.ring_pos = tr.ring_pos;
                if let Some(existing) = self.turns.iter_mut().find(|t| t.turn_id == tr.turn_id) {
                    let inv = existing.inverted;
                    *existing = tr;
                    existing.inverted = inv;
                } else {
                    self.turns.push(tr);
                    if self.turns.len() > 32 {
                        self.turns.remove(0);
                    }
                }
                self.busy = false;
                self.pdxe_pulse_bytes = 0;
                true
            }
            "idle_state" => {
                let new_busy = v.get("busy").and_then(|x| x.as_bool()).unwrap_or(false);
                if self.busy != new_busy {
                    self.busy = new_busy;
                    if !new_busy {
                        self.active_turn = None;
                        self.pdxe_pulse_bytes = 0;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    pub fn mean_accept_ratio(&self) -> f64 {
        if let Some(at) = &self.active_turn {
            if at.steps > 0 {
                return at.committed_tokens as f64 / at.steps as f64;
            }
        }
        if let Some(last) = self.turns.last() {
            if last.steps > 0 {
                return last.completion_tokens as f64 / last.steps as f64;
            }
        }
        0.0
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProbeState {
    pub run_id: String,
    pub suite: String,
    pub backend: String,
    pub arch: String,
    pub device_pseudonym: String,
    pub status: String,
    pub active: bool,
    pub stages: BTreeMap<String, String>,
    pub subtests: Vec<(String, String)>,
    pub microbench_points: Vec<(u64, f64)>,
}

impl ProbeState {
    pub fn apply_line(&mut self, line: &str) -> bool {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            return false;
        };
        let kind = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
        match kind {
            "probe_start" => {
                self.run_id = v.get("run_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.suite = v.get("suite").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.backend = v.get("backend").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.arch = v.get("arch").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.device_pseudonym = v.get("device_pseudonym").and_then(|x| x.as_str()).unwrap_or("").to_string();
                self.status = "RUNNING".to_string();
                self.active = true;
                self.stages.clear();
                self.subtests.clear();
                self.microbench_points.clear();
                if let Some(arr) = v.get("stages").and_then(|x| x.as_array()) {
                    for s in arr {
                        if let Some(sn) = s.as_str() {
                            self.stages.insert(sn.to_string(), "PENDING".to_string());
                        }
                    }
                }
                true
            }
            "stage_start" => {
                if let Some(sn) = v.get("stage").and_then(|x| x.as_str()) {
                    self.stages.insert(sn.to_string(), "RUNNING".to_string());
                    self.active = true;
                    return true;
                }
                false
            }
            "subtest" => {
                let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let st = v.get("status").and_then(|x| x.as_str()).unwrap_or("").to_string();
                if !name.is_empty() {
                    self.subtests.push((name, st));
                    return true;
                }
                false
            }
            "microbench_point" => {
                let sz = v.get("size_bytes").and_then(|x| x.as_u64()).unwrap_or(0);
                let gbps = v.get("gbps").and_then(|x| x.as_f64()).unwrap_or(0.0);
                if sz > 0 && gbps > 0.0 {
                    self.microbench_points.push((sz, gbps));
                    return true;
                }
                false
            }
            "stage_result" => {
                if let Some(sn) = v.get("stage").and_then(|x| x.as_str()) {
                    let st = v.get("status").and_then(|x| x.as_str()).unwrap_or("DONE").to_string();
                    self.stages.insert(sn.to_string(), st);
                    return true;
                }
                false
            }
            "probe_complete" => {
                self.status = v.get("status").and_then(|x| x.as_str()).unwrap_or("PASS").to_string();
                self.active = false;
                true
            }
            _ => false,
        }
    }
}

#[derive(Debug)]
pub struct AppState {
    pub instances: Vec<InstanceState>,
    pub selected_idx: usize,
    pub probe: Option<ProbeState>,
    pub probe_panel_open: bool,
    pub hud_visible: bool,
    pub client_visible: bool,
    pub global_invert: bool,
    pub think_expanded: bool,
    pub diagnostics: bool,
    pub pi_models: Vec<String>,
    pub harness_index: usize,
    pub harness_picker: bool,
    pub pi_index: usize,
    pub pi_picker: bool,
    pub effort_picker: Option<u32>,
    pub copy_status: &'static str,
    pub runtime_dir_display: String,
    pub hud_mode_label: String,
    pub dirty_hud: bool,
    pub dirty_client: bool,
    pub quit_requested: bool,
}

impl AppState {
    pub fn new(hud_visible: bool, client_visible: bool) -> Self {
        Self {
            instances: Vec::new(),
            selected_idx: 0,
            probe: None,
            probe_panel_open: false,
            hud_visible,
            client_visible,
            global_invert: false,
            think_expanded: false,
            diagnostics: false,
            pi_models: Vec::new(),
            harness_index: 0,
            harness_picker: false,
            pi_index: 0,
            pi_picker: false,
            effort_picker: None,
            copy_status: "Copy",
            runtime_dir_display: String::new(),
            hud_mode_label: String::new(),
            dirty_hud: hud_visible,
            dirty_client: client_visible,
            quit_requested: false,
        }
    }

    pub fn mark_dirty(&mut self) {
        if self.hud_visible {
            self.dirty_hud = true;
        }
        if self.client_visible {
            self.dirty_client = true;
        }
    }

    pub fn launch_command(&self) -> Option<String> {
        Client::HARNESSES.get(self.harness_index)?.command(self.pi_models.get(self.pi_index)?)
    }

    pub fn select_pid(&mut self, pid: u32) -> bool {
        let Some(index) = self.instances.iter().position(|i| i.beacon.pid == pid) else { return false };
        self.selected_idx = index;
        self.dirty_client = true;
        true
    }

    pub fn selected_instance(&self) -> Option<&InstanceState> {
        self.instances.get(self.selected_idx).or_else(|| self.instances.first())
    }

    pub fn selected_instance_mut(&mut self) -> Option<&mut InstanceState> {
        let idx = self.selected_idx;
        if idx < self.instances.len() {
            Some(&mut self.instances[idx])
        } else {
            self.instances.first_mut()
        }
    }

    pub fn toggle_global_invert(&mut self) {
        self.global_invert = !self.global_invert;
        let inv = self.global_invert;
        for inst in &mut self.instances {
            for t in &mut inst.turns {
                t.inverted = inv;
            }
        }
        self.mark_dirty();
    }

    pub fn toggle_turn_invert(&mut self, turn_idx: usize) {
        if let Some(inst) = self.selected_instance_mut() {
            if let Some(t) = inst.turns.get_mut(turn_idx) {
                t.inverted = !t.inverted;
                self.dirty_client = true;
            }
        }
    }
}
