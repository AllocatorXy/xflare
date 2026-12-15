//! Process-wide lockstep GPU hot-slot swap coordinator for `TP=2` dual-rank serving.
//!
//! Ensures every `TP` rank observes identical inter-step GPU hot-slot evictions and promotions
//! regardless of asynchronous thread scheduling, asymmetric layer execution timings, or
//! per-rank NUMA memory pressure.

use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::io;
use std::sync::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};

/// Keep a lockstep participant's lifetime tied to every peer and to server startup.
/// A failed or exiting rank must release peers before its CUDA resources are dropped.
pub(crate) struct WorkerGuard<'a> {
    stop: &'a AtomicBool,
    coordinator: Option<&'a LockstepSwapCoordinator>,
}

impl<'a> WorkerGuard<'a> {
    pub(crate) fn new(stop: &'a AtomicBool, coordinator: Option<&'a LockstepSwapCoordinator>) -> Self {
        Self { stop, coordinator }
    }

    fn cancel(&self) {
        if let Some(coordinator) = self.coordinator {
            self.stop.store(true, Ordering::Release);
            coordinator.cancel();
        }
    }

    pub(crate) fn publish_cuda_ready(
        &self,
        swap_initialized: bool,
        ready: Option<&AtomicBool>,
    ) -> io::Result<()> {
        if self.coordinator.is_some() && !swap_initialized {
            self.cancel();
            return Err(io::Error::other("required lockstep swap driver initialization failed"));
        }
        if self.stop.load(Ordering::Acquire)
            || self.coordinator.is_some_and(|c| c.mu.lock().unwrap().cancelled)
        {
            self.cancel();
            return Err(io::Error::new(io::ErrorKind::Interrupted, "CPU worker startup cancelled"));
        }
        if let Some(ready) = ready {
            ready.store(true, Ordering::Release);
        }
        Ok(())
    }
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Configuration for [`LockstepSwapCoordinator`].
#[derive(Clone, Debug)]
pub struct LockstepSwapConfig {
    pub tp_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hot_slots_per_layer: Vec<usize>,
    pub max_swaps_per_step: usize,
    pub max_per_layer: usize,
    pub ema_decay: f32,
    pub swap_ratio: f32,
    pub swap_bias: f32,
    pub swap_cooldown: u32,
    pub min_strikes: u32,
    pub use_doorkeeper: bool,
    pub gpu_guard_us: f32,
    pub burst_max_swaps: usize,
    pub burst_per_layer: usize,
    pub burst_hit_drop: f32,
    pub burst_max_steps: u32,
    pub burst_cooldown_steps: u32,
    pub burst_ema_decay: f32,
    pub burst_ratio: f32,
    pub burst_bias: f32,
    pub burst_max_tokens: usize,
}

impl LockstepSwapConfig {
    /// Constructs a uniform-slot configuration matching Stage 1 hot-swap defaults.
    pub fn with_uniform_hot_slots(
        tp_size: usize,
        num_layers: usize,
        num_experts: usize,
        hot_slots: usize,
        max_swaps_per_step: usize,
    ) -> Self {
        Self {
            tp_size,
            num_layers,
            num_experts,
            hot_slots_per_layer: vec![hot_slots; num_layers],
            max_swaps_per_step,
            max_per_layer: 3,
            ema_decay: 0.945,
            swap_ratio: 1.25,
            swap_bias: 0.90,
            swap_cooldown: 6,
            min_strikes: 1,
            use_doorkeeper: true,
            gpu_guard_us: 170.0,
            burst_max_swaps: 0,
            burst_per_layer: 4,
            burst_hit_drop: 0.055,
            burst_max_steps: 32,
            burst_cooldown_steps: 24,
            burst_ema_decay: 0.90,
            burst_ratio: 1.15,
            burst_bias: 0.45,
            burst_max_tokens: 12,
        }
    }

    fn validate(&self, initial_slot_maps: &[Vec<u16>]) -> io::Result<()> {
        if self.tp_size == 0 || self.num_layers == 0 || self.num_experts == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tp_size, num_layers, and num_experts must all be > 0",
            ));
        }
        if self.hot_slots_per_layer.len() != self.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "hot_slots_per_layer len {} != num_layers {}",
                    self.hot_slots_per_layer.len(),
                    self.num_layers
                ),
            ));
        }
        if initial_slot_maps.len() != self.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "initial_slot_maps len {} != num_layers {}",
                    initial_slot_maps.len(),
                    self.num_layers
                ),
            ));
        }
        for (l, slots) in initial_slot_maps.iter().enumerate() {
            let expected = self.hot_slots_per_layer[l];
            if slots.len() != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("layer {l} slot map len {} != hot_slots {}", slots.len(), expected),
                ));
            }
            if expected > self.num_experts {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("layer {l} hot_slots {expected} > num_experts {}", self.num_experts),
                ));
            }
            let mut seen = HashSet::with_capacity(slots.len());
            for &eid in slots {
                if (eid as usize) >= self.num_experts {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("layer {l} initial eid {eid} >= num_experts {}", self.num_experts),
                    ));
                }
                if !seen.insert(eid) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("layer {l} duplicate initial eid {eid}"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Per-layer routing & residency observation reported by one rank after a decode step.
#[derive(Clone, Debug)]
pub struct LayerObservation {
    pub layer: usize,
    pub hot_hit_eids: Vec<u16>,
    pub miss_eids: Vec<u16>,
    pub cpu_us: f32,
    pub ram_resident_mask: Option<Vec<bool>>,
}

/// One concrete slot replacement command executed simultaneously on every TP rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockstepSwapCmd {
    pub layer: usize,
    pub slot: usize,
    pub old_eid: u16,
    pub new_eid: u16,
}

/// Deterministic swap schedule shared by all TP ranks for a given step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepStepPlan {
    pub step: u64,
    pub commands: Vec<LockstepSwapCmd>,
}

#[derive(Clone, Debug)]
struct NormalizedLayerObs {
    hot_hit_eids: Vec<u16>,
    miss_eids: Vec<u16>,
    cpu_us: f32,
    ram_resident_mask: Option<Vec<bool>>,
}

impl Default for NormalizedLayerObs {
    fn default() -> Self {
        Self {
            hot_hit_eids: Vec::new(),
            miss_eids: Vec::new(),
            cpu_us: 0.0,
            ram_resident_mask: None,
        }
    }
}

struct RankProposal {
    layers: Vec<NormalizedLayerObs>,
    ready_to_swap: bool,
    layer_capacities: Vec<usize>,
    step_tokens: usize,
    step_hot_hits: u64,
}

struct BurstState {
    recent_hit_ema: f32,
    settled_hit_ema: f32,
    zipf_floor: f32,
    active: bool,
    steps_run: u32,
    cooldown_rem: u32,
    total_steps_obs: u64,
    total_burst_steps: u64,
    total_burst_episodes: u64,
}

impl BurstState {
    fn new(cfg: &LockstepSwapConfig) -> Self {
        let s_first = cfg.hot_slots_per_layer.iter().copied().find(|&s| s > 0).unwrap_or(0);
        let zipf_floor = if s_first > 0 && cfg.num_experts > 0 {
            let hr = (s_first as f32 / cfg.num_experts as f32).clamp(0.01, 0.99);
            hr.powf(0.22).clamp(0.25, 0.95)
        } else {
            0.0
        };
        Self {
            recent_hit_ema: -1.0,
            settled_hit_ema: -1.0,
            zipf_floor,
            active: false,
            steps_run: 0,
            cooldown_rem: 0,
            total_steps_obs: 0,
            total_burst_steps: 0,
            total_burst_episodes: 0,
        }
    }

    fn update(
        &mut self,
        cfg: &LockstepSwapConfig,
        step_hot_hits: u64,
        step_cold_misses: u64,
        step_tokens: usize,
    ) {
        let tot = step_hot_hits + step_cold_misses;
        if tot == 0 {
            return;
        }
        let step_hit = (step_hot_hits as f32) / (tot as f32);
        self.total_steps_obs = self.total_steps_obs.saturating_add(1);

        // Multi-session wide batches naturally mix distinct domains; pause burst and hold steady swaps.
        if cfg.burst_max_tokens > 0 && step_tokens > cfg.burst_max_tokens {
            self.active = false;
            self.steps_run = 0;
            return;
        }

        if self.recent_hit_ema < 0.0 {
            self.recent_hit_ema = step_hit;
        } else {
            self.recent_hit_ema = self.recent_hit_ema * 0.85 + step_hit * 0.15;
        }
        if self.settled_hit_ema < 0.0 {
            self.settled_hit_ema = self.zipf_floor.max(step_hit);
        }

        if cfg.burst_max_swaps <= cfg.max_swaps_per_step {
            self.active = false;
            return;
        }

        let target_low = (self.settled_hit_ema - cfg.burst_hit_drop).max(0.10);
        let sharp_drop = (self.settled_hit_ema - (cfg.burst_hit_drop * 1.8).max(0.09)).max(0.05);
        let target_high = (self.settled_hit_ema - 0.012).min(0.96);

        if self.active {
            self.steps_run = self.steps_run.saturating_add(1);
            self.total_burst_steps += 1;
            if self.recent_hit_ema >= target_high {
                self.active = false;
                self.steps_run = 0;
                self.cooldown_rem = 0;
                self.settled_hit_ema = self.settled_hit_ema.max(self.recent_hit_ema);
            } else if self.steps_run >= cfg.burst_max_steps {
                self.active = false;
                self.steps_run = 0;
                self.cooldown_rem = cfg.burst_cooldown_steps;
                self.settled_hit_ema = self.recent_hit_ema;
            }
        } else {
            if self.recent_hit_ema > self.settled_hit_ema {
                self.settled_hit_ema = self.settled_hit_ema * 0.94 + self.recent_hit_ema * 0.06;
            } else {
                self.settled_hit_ema = self.settled_hit_ema * 0.995 + self.recent_hit_ema * 0.005;
            }
            if self.cooldown_rem > 0 {
                self.cooldown_rem -= 1;
                if self.recent_hit_ema < sharp_drop {
                    self.active = true;
                    self.steps_run = 0;
                    self.cooldown_rem = 0;
                    self.total_burst_episodes += 1;
                }
            } else if self.recent_hit_ema < target_low {
                self.active = true;
                self.steps_run = 0;
                self.total_burst_episodes += 1;
            }
        }
    }
}

struct LayerSwapState {
    hot_slots: usize,
    slot_to_eid: Vec<i32>,
    eid_to_slot: Vec<i32>,
    ema: Vec<f32>,
    doorkeeper: Vec<u64>,
    lfu_sketch: Vec<u8>,
    lfu_age_steps: u64,
    cold_recent_steps: Vec<u16>,
    slot_cooldown: Vec<u32>,
    cpu_us_ema: f32,
    has_cpu_ema: bool,
}

impl LayerSwapState {
    fn new(num_experts: usize, initial_slots: &[u16]) -> Self {
        let hot_slots = initial_slots.len();
        let mut slot_to_eid = vec![-1i32; hot_slots];
        let mut eid_to_slot = vec![-1i32; num_experts];
        let mut ema = vec![0.0f32; num_experts];
        for (slot, &eid) in initial_slots.iter().enumerate() {
            let eu = eid as usize;
            slot_to_eid[slot] = eid as i32;
            eid_to_slot[eu] = slot as i32;
            ema[eu] = 1.6;
        }
        Self {
            hot_slots,
            slot_to_eid,
            eid_to_slot,
            ema,
            doorkeeper: vec![0u64; num_experts.div_ceil(64)],
            lfu_sketch: vec![0u8; num_experts],
            lfu_age_steps: 0,
            cold_recent_steps: vec![0u16; num_experts],
            slot_cooldown: vec![0u32; hot_slots],
            cpu_us_ema: 0.0,
            has_cpu_ema: false,
        }
    }
}

struct DoneBarrierState {
    step: u64,
    arrived: Vec<bool>,
    expected_step: Vec<u64>,
    released: bool,
    readers_left: usize,
}

impl DoneBarrierState {
    fn new(tp_size: usize) -> Self {
        Self {
            step: 0,
            arrived: vec![false; tp_size],
            expected_step: vec![0; tp_size],
            released: false,
            readers_left: 0,
        }
    }
}

struct ProposeState {
    step: u64,
    proposals: Vec<Option<RankProposal>>,
    expected_step: Vec<u64>,
    ready_plan: Option<LockstepStepPlan>,
    readers_left: usize,
}

impl ProposeState {
    fn new(tp_size: usize) -> Self {
        Self {
            step: 0,
            proposals: (0..tp_size).map(|_| None).collect(),
            expected_step: vec![0; tp_size],
            ready_plan: None,
            readers_left: 0,
        }
    }
}

struct CoordinatorInner {
    cancelled: bool,
    propose: ProposeState,
    done: DoneBarrierState,
    layers: Vec<LayerSwapState>,
    burst: BurstState,
}

/// Process-local lockstep GPU hot-slot coordinator shared across `TP` rank worker threads.
pub struct LockstepSwapCoordinator {
    cfg: LockstepSwapConfig,
    mu: Mutex<CoordinatorInner>,
    cv: Condvar,
}

impl std::fmt::Debug for LockstepSwapCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockstepSwapCoordinator")
            .field("tp_size", &self.cfg.tp_size)
            .field("num_layers", &self.cfg.num_layers)
            .field("num_experts", &self.cfg.num_experts)
            .finish()
    }
}

impl LockstepSwapCoordinator {
    /// Creates a new lockstep coordinator seeded with each layer's initial `[hot_slots]` expert IDs.
    pub fn new(cfg: LockstepSwapConfig, initial_slot_maps: Vec<Vec<u16>>) -> io::Result<Self> {
        cfg.validate(&initial_slot_maps)?;
        let layers = initial_slot_maps
            .iter()
            .map(|slots| LayerSwapState::new(cfg.num_experts, slots))
            .collect();
        let burst = BurstState::new(&cfg);
        Ok(Self {
            mu: Mutex::new(CoordinatorInner {
                cancelled: false,
                propose: ProposeState::new(cfg.tp_size),
                done: DoneBarrierState::new(cfg.tp_size),
                layers,
                burst,
            }),
            cfg,
            cv: Condvar::new(),
        })
    }

    fn normalize_observations(&self, observations: &[LayerObservation]) -> io::Result<Vec<NormalizedLayerObs>> {
        let mut out = vec![NormalizedLayerObs::default(); self.cfg.num_layers];
        let mut seen = vec![false; self.cfg.num_layers];
        for obs in observations {
            if obs.layer >= self.cfg.num_layers {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("observation layer {} >= num_layers {}", obs.layer, self.cfg.num_layers),
                ));
            }
            if seen[obs.layer] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("duplicate observation for layer {}", obs.layer),
                ));
            }
            if let Some(ref mask) = obs.ram_resident_mask {
                if mask.len() != self.cfg.num_experts {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "layer {} ram_resident_mask len {} != num_experts {}",
                            obs.layer,
                            mask.len(),
                            self.cfg.num_experts
                        ),
                    ));
                }
            }
            seen[obs.layer] = true;
            out[obs.layer] = NormalizedLayerObs {
                hot_hit_eids: obs.hot_hit_eids.clone(),
                miss_eids: obs.miss_eids.clone(),
                cpu_us: obs.cpu_us,
                ram_resident_mask: obs.ram_resident_mask.clone(),
            };
        }
        Ok(out)
    }

    /// Submits one rank's step observations and blocks until all `tp_size` ranks converge on an
    /// identical [`LockstepStepPlan`].
    pub fn propose_and_wait_step(
        &self,
        rank: usize,
        step: u64,
        observations: &[LayerObservation],
        ready_to_swap: bool,
    ) -> io::Result<LockstepStepPlan> {
        self.propose_and_wait_step_with_capacity(
            rank, step, observations, ready_to_swap,
            &vec![self.cfg.max_per_layer; self.cfg.num_layers],
        )
    }

    /// Bound a common plan by every rank's currently available per-layer swap resources.
    pub fn propose_and_wait_step_with_capacity(
        &self,
        rank: usize,
        step: u64,
        observations: &[LayerObservation],
        ready_to_swap: bool,
        layer_capacities: &[usize],
    ) -> io::Result<LockstepStepPlan> {
        let step_hot_hits: u64 = observations.iter().map(|o| o.hot_hit_eids.len() as u64).sum();
        self.propose_and_wait_step_with_metrics(
            rank,
            step,
            observations,
            ready_to_swap,
            layer_capacities,
            0,
            step_hot_hits,
        )
    }

    /// Submit one rank's step observations together with step token count and exact hot-hit count.
    pub fn propose_and_wait_step_with_metrics(
        &self,
        rank: usize,
        step: u64,
        observations: &[LayerObservation],
        ready_to_swap: bool,
        layer_capacities: &[usize],
        step_tokens: usize,
        step_hot_hits: u64,
    ) -> io::Result<LockstepStepPlan> {
        if layer_capacities.len() != self.cfg.num_layers {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "lockstep capacity count does not match layers"));
        }
        if rank >= self.cfg.tp_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rank {rank} >= tp_size {}", self.cfg.tp_size),
            ));
        }
        let norm_obs = self.normalize_observations(observations)?;

        let mut g = self.mu.lock().unwrap();
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if step != g.propose.expected_step[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "rank {rank} expected step {}, got {step}",
                    g.propose.expected_step[rank]
                ),
            ));
        }

        // Wait if a faster rank reached step+1 before a slower rank consumed step's ready_plan.
        while !g.cancelled && g.propose.step != step {
            g = self.cv.wait(g).unwrap();
        }
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if g.propose.proposals[rank].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("duplicate proposal for rank {rank} at step {step}"),
            ));
        }

        g.propose.proposals[rank] = Some(RankProposal {
            layers: norm_obs,
            ready_to_swap,
            layer_capacities: layer_capacities.to_vec(),
            step_tokens,
            step_hot_hits,
        });

        let all_arrived = g.propose.proposals.iter().all(|p| p.is_some());
        if all_arrived {
            let plan = {
                let inner = &mut *g;
                compute_step_plan(
                    &self.cfg,
                    step,
                    &inner.propose.proposals,
                    &mut inner.layers,
                    &mut inner.burst,
                )
            };
            g.propose.ready_plan = Some(plan);
            g.propose.readers_left = self.cfg.tp_size;
            self.cv.notify_all();
        } else {
            while !g.cancelled && g.propose.ready_plan.is_none() {
                g = self.cv.wait(g).unwrap();
            }
            if g.cancelled {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
            }
        }

        let plan = g.propose.ready_plan.as_ref().unwrap().clone();
        g.propose.expected_step[rank] = step + 1;
        g.propose.readers_left -= 1;
        if g.propose.readers_left == 0 {
            for slot in &mut g.propose.proposals {
                *slot = None;
            }
            g.propose.ready_plan = None;
            g.propose.step = step + 1;
            self.cv.notify_all();
        }
        Ok(plan)
    }

    /// Blocks until all `tp_size` ranks finish applying their step swap DMAs.
    pub fn barrier_step_done(&self, rank: usize, step: u64) -> io::Result<()> {
        if rank >= self.cfg.tp_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rank {rank} >= tp_size {}", self.cfg.tp_size),
            ));
        }
        let mut g = self.mu.lock().unwrap();
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if step != g.done.expected_step[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "rank {rank} barrier expected step {}, got {step}",
                    g.done.expected_step[rank]
                ),
            ));
        }

        while !g.cancelled && g.done.step != step {
            g = self.cv.wait(g).unwrap();
        }
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if g.done.arrived[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("duplicate barrier_step_done for rank {rank} at step {step}"),
            ));
        }

        g.done.arrived[rank] = true;
        if g.done.arrived.iter().all(|&b| b) {
            g.done.released = true;
            g.done.readers_left = self.cfg.tp_size;
            self.cv.notify_all();
        } else {
            while !g.cancelled && !g.done.released {
                g = self.cv.wait(g).unwrap();
            }
            if g.cancelled {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
            }
        }

        g.done.expected_step[rank] = step + 1;
        g.done.readers_left -= 1;
        if g.done.readers_left == 0 {
            g.done.arrived.fill(false);
            g.done.released = false;
            g.done.step = step + 1;
            self.cv.notify_all();
        }
        Ok(())
    }

    /// Cancels all current and future waits so shutting-down workers unblock immediately.
    pub fn cancel(&self) {
        let mut g = self.mu.lock().unwrap();
        g.cancelled = true;
        self.cv.notify_all();
    }

    /// Returns `(total_burst_steps, total_burst_episodes)` observed by the coordinator.
    pub fn burst_stats(&self) -> (u64, u64) {
        let g = self.mu.lock().unwrap();
        (g.burst.total_burst_steps, g.burst.total_burst_episodes)
    }

    /// Returns a snapshot of the canonical `[hot_slots]` expert IDs for `layer`.
    pub fn snapshot_slot_map(&self, layer: usize) -> Vec<u16> {
        let g = self.mu.lock().unwrap();
        g.layers[layer]
            .slot_to_eid
            .iter()
            .map(|&eid| eid as u16)
            .collect()
    }
}

fn compute_step_plan(
    cfg: &LockstepSwapConfig,
    step: u64,
    proposals: &[Option<RankProposal>],
    layers: &mut [LayerSwapState],
    burst: &mut BurstState,
) -> LockstepStepPlan {
    let all_ready = proposals
        .iter()
        .all(|p| p.as_ref().is_some_and(|rp| rp.ready_to_swap));

    let p0 = proposals[0].as_ref().unwrap();
    let step_hot_hits = p0.step_hot_hits;
    let step_cold_misses: u64 = p0.layers.iter().map(|l| l.miss_eids.len() as u64).sum();
    burst.update(cfg, step_hot_hits, step_cold_misses, p0.step_tokens);

    let eff_decay = if burst.active {
        cfg.ema_decay.min(cfg.burst_ema_decay)
    } else {
        cfg.ema_decay
    };
    let eff_max_swaps = if burst.active {
        cfg.burst_max_swaps.max(cfg.max_swaps_per_step)
    } else {
        cfg.max_swaps_per_step
    };
    let eff_per_layer = if burst.active {
        cfg.burst_per_layer.max(cfg.max_per_layer)
    } else {
        cfg.max_per_layer
    };
    let eff_ratio = if burst.active { cfg.burst_ratio } else { cfg.swap_ratio };
    let eff_bias = if burst.active { cfg.burst_bias } else { cfg.swap_bias };

    // Order-independent reduction of per-layer route histograms, timings, and cross-rank RAM intersection.
    let mut cands: Vec<(f32, usize, usize, u16, u16)> = Vec::new();
    let mut cold_top: Vec<(f32, usize)> = Vec::with_capacity(8);
    let mut hot_bot: Vec<(f32, usize, usize)> = Vec::with_capacity(8);

    for (l, st) in layers.iter_mut().enumerate() {
        let max_cpu_us = proposals
            .iter()
            .filter_map(|p| p.as_ref().map(|rp| rp.layers[l].cpu_us))
            .fold(0.0f32, f32::max);
        st.cpu_us_ema = if st.has_cpu_ema {
            st.cpu_us_ema * 0.85 + max_cpu_us * 0.15
        } else {
            st.has_cpu_ema = true;
            max_cpu_us
        };

        for v in st.ema.iter_mut() {
            *v *= eff_decay;
        }
        for mask in st.cold_recent_steps.iter_mut() {
            *mask <<= 1;
        }
        for cd in st.slot_cooldown.iter_mut() {
            if *cd > 0 {
                *cd -= 1;
            }
        }
        if cfg.use_doorkeeper {
            st.lfu_age_steps = st.lfu_age_steps.wrapping_add(1);
            if (st.lfu_age_steps & 63) == 0 {
                for (ei, cnt) in st.lfu_sketch.iter_mut().enumerate() {
                    *cnt >>= 1;
                    if *cnt == 0 {
                        st.doorkeeper[ei >> 6] &= !(1u64 << (ei & 63));
                    }
                }
            }
        }

        // Rank 0 supplies the canonical routed hits & misses (all TP ranks share the router output).
        let canonical = &proposals[0].as_ref().unwrap().layers[l];
        for &e in &canonical.hot_hit_eids {
            let eu = e as usize;
            if eu < cfg.num_experts {
                st.ema[eu] += 1.0;
                if cfg.use_doorkeeper {
                    st.doorkeeper[eu >> 6] |= 1u64 << (eu & 63);
                    st.lfu_sketch[eu] = st.lfu_sketch[eu].saturating_add(1).min(7);
                }
            }
        }
        if cfg.use_doorkeeper {
            let mut seen_step = vec![0u64; cfg.num_experts.div_ceil(64)];
            for &e in &canonical.miss_eids {
                let ei = e as usize;
                if ei < cfg.num_experts {
                    let w = ei >> 6;
                    let bit = 1u64 << (ei & 63);
                    if (seen_step[w] & bit) == 0 {
                        seen_step[w] |= bit;
                        if (st.doorkeeper[w] & bit) == 0 {
                            st.doorkeeper[w] |= bit;
                        } else {
                            st.lfu_sketch[ei] = st.lfu_sketch[ei].saturating_add(1).min(7);
                        }
                    }
                }
            }
        }
        for &e in &canonical.miss_eids {
            let ei = e as usize;
            if ei < cfg.num_experts {
                st.ema[ei] += 1.0;
                st.cold_recent_steps[ei] |= 1;
            }
        }

        if !all_ready || st.hot_slots == 0 || eff_per_layer == 0 || eff_max_swaps == 0 {
            continue;
        }

        let available = proposals.iter()
            .filter_map(|proposal| proposal.as_ref().map(|rank| rank.layer_capacities[l]))
            .min().unwrap_or(0);
        let cap = eff_per_layer.min(st.hot_slots).min(available);
        if cap == 0 {
            continue;
        }
        cold_top.clear();
        hot_bot.clear();
        for e in 0..cfg.num_experts {
            let slot = st.eid_to_slot[e];
            let sc = st.ema[e];
            if slot < 0 {
                let strikes_ok =
                    cfg.min_strikes <= 1 || st.cold_recent_steps[e].count_ones() >= cfg.min_strikes;
                let dk_ok = if !cfg.use_doorkeeper {
                    true
                } else if burst.active {
                    st.lfu_sketch[e] >= 1
                        || ((st.doorkeeper[e >> 6] & (1u64 << (e & 63))) != 0 && sc > eff_bias)
                } else {
                    st.lfu_sketch[e] >= 1
                };
                let ram_ok = proposals.iter().all(|p| {
                    p.as_ref().is_some_and(|rp| {
                        rp.layers[l]
                            .ram_resident_mask
                            .as_ref()
                            .is_none_or(|m| m[e])
                    })
                });
                if strikes_ok && dk_ok && ram_ok && sc > eff_bias {
                    cold_top.push((sc, e));
                }
            } else {
                let su = slot as usize;
                if su < st.hot_slots && st.slot_cooldown[su] == 0 {
                    hot_bot.push((sc, su, e));
                }
            }
        }
        // Deterministic ordering: highest cold EMA (tie-break eid asc), lowest hot EMA (tie-break slot asc, eid asc).
        cold_top.sort_by(|a, b| match b.0.total_cmp(&a.0) {
            CmpOrdering::Equal => a.1.cmp(&b.1),
            other => other,
        });
        cold_top.truncate(cap);
        hot_bot.sort_by(|a, b| match a.0.total_cmp(&b.0) {
            CmpOrdering::Equal => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)),
            other => other,
        });
        hot_bot.truncate(cap);

        let layer_prio = if cfg.gpu_guard_us > 0.0 && st.cpu_us_ema < cfg.gpu_guard_us {
            0.10f32
        } else {
            (st.cpu_us_ema / 250.0).clamp(0.5, 3.0)
        };
        let pairs = cold_top.len().min(hot_bot.len());
        for k in 0..pairs {
            let (c_sc, c_eid) = cold_top[k];
            let (h_sc, h_slot, h_eid) = hot_bot[k];
            let lfu_ok = !cfg.use_doorkeeper
                || burst.active
                || (st.lfu_sketch[c_eid] + 1 >= st.lfu_sketch[h_eid])
                || (c_sc > h_sc * 1.8 + 1.5);
            if lfu_ok && c_sc > h_sc * eff_ratio + eff_bias {
                let gain = (c_sc - h_sc) * layer_prio;
                cands.push((gain, l, h_slot, h_eid as u16, c_eid as u16));
            } else if !cfg.use_doorkeeper || burst.active {
                break;
            }
        }
    }

    if all_ready && burst.active && burst.steps_run >= 12 && cands.len() <= cfg.max_swaps_per_step {
        burst.active = false;
        burst.steps_run = 0;
        burst.cooldown_rem = cfg.burst_cooldown_steps / 2;
        if burst.recent_hit_ema > 0.0 {
            burst.settled_hit_ema = burst.recent_hit_ema;
        }
    }

    if !all_ready || cands.is_empty() {
        return LockstepStepPlan { step, commands: Vec::new() };
    }

    cands.sort_by(|a, b| match b.0.total_cmp(&a.0) {
        CmpOrdering::Equal => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.4.cmp(&b.4)),
        other => other,
    });
    cands.truncate(eff_max_swaps);

    let mut commands = Vec::with_capacity(cands.len());
    for (_gain, l, slot, old_eid, new_eid) in cands {
        let st = &mut layers[l];
        st.slot_to_eid[slot] = new_eid as i32;
        st.eid_to_slot[old_eid as usize] = -1;
        st.eid_to_slot[new_eid as usize] = slot as i32;
        st.slot_cooldown[slot] = cfg.swap_cooldown;
        st.ema[new_eid as usize] = st.ema[new_eid as usize].max(1.6);
        commands.push(LockstepSwapCmd {
            layer: l,
            slot,
            old_eid,
            new_eid,
        });
    }

    LockstepStepPlan { step, commands }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn apply_plan_local(slot_maps: &mut [Vec<u16>], plan: &LockstepStepPlan) {
        for cmd in &plan.commands {
            assert_eq!(
                slot_maps[cmd.layer][cmd.slot], cmd.old_eid,
                "rank local map drifted at layer={} slot={} step={}",
                cmd.layer, cmd.slot, plan.step
            );
            slot_maps[cmd.layer][cmd.slot] = cmd.new_eid;
        }
    }

    #[test]
    fn test_rank_capacity_intersection_limits_plan_before_map_updates() {
        let initial: Vec<u16> = (0..65).collect();
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 384, 65, 4);
        cfg.use_doorkeeper = false;
        cfg.swap_bias = 0.05;
        cfg.swap_ratio = 1.05;
        let coordinator = LockstepSwapCoordinator::new(cfg, vec![initial.clone()]).unwrap();
        let observations = [LayerObservation {
            layer: 0, hot_hit_eids: vec![],
            miss_eids: vec![65; 8], cpu_us: 250.0, ram_resident_mask: None,
        }];
        thread::scope(|scope| {
            let peer = scope.spawn(|| coordinator.propose_and_wait_step_with_capacity(0, 0, &observations, true, &[3]).unwrap());
            let plan = coordinator.propose_and_wait_step_with_capacity(1, 0, &observations, true, &[0]).unwrap();
            assert!(plan.commands.is_empty());
            assert_eq!(peer.join().unwrap(), plan);
        });
        assert_eq!(coordinator.snapshot_slot_map(0), initial);
    }

    #[test]
    fn test_failed_rank_registration_cancels_healthy_peer() {
        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 8, 2, 1);
        let coordinator = Arc::new(LockstepSwapCoordinator::new(cfg, vec![vec![0, 1]]).unwrap());
        let stop = AtomicBool::new(false);
        let ready = AtomicBool::new(false);
        let peer = Arc::clone(&coordinator);
        let waiter = thread::spawn(move || peer.propose_and_wait_step(0, 0, &[], true));
        let worker = WorkerGuard::new(&stop, Some(&coordinator));
        assert!(worker.publish_cuda_ready(false, Some(&ready)).is_err());
        assert!(!ready.load(Ordering::Acquire));
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(waiter.join().unwrap().unwrap_err().kind(), io::ErrorKind::Interrupted);
    }

    #[test]
    fn test_worker_exit_and_cancelled_startup_never_publish_ready() {
        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 8, 2, 1);
        let coordinator = LockstepSwapCoordinator::new(cfg, vec![vec![0, 1]]).unwrap();
        let stop = AtomicBool::new(false);
        {
            let _worker = WorkerGuard::new(&stop, Some(&coordinator));
        }
        let ready = AtomicBool::new(false);
        let worker = WorkerGuard::new(&stop, Some(&coordinator));
        assert_eq!(worker.publish_cuda_ready(true, Some(&ready)).unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(!ready.load(Ordering::Acquire));
        assert_eq!(coordinator.propose_and_wait_step(1, 0, &[], true).unwrap_err().kind(), io::ErrorKind::Interrupted);
    }

    #[test]
    fn test_tp1_or_disabled_swaps_allow_optional_driver_failure() {
        let stop = AtomicBool::new(false);
        let ready = AtomicBool::new(false);
        {
            let worker = WorkerGuard::new(&stop, None);
            worker.publish_cuda_ready(false, Some(&ready)).unwrap();
        }
        assert!(ready.load(Ordering::Acquire));
        assert!(!stop.load(Ordering::Acquire));
    }

    #[test]
    fn test_validation_rejects_invalid_configs_and_slot_maps() {
        let cfg_zero_tp = LockstepSwapConfig::with_uniform_hot_slots(0, 2, 16, 4, 2);
        assert!(LockstepSwapCoordinator::new(cfg_zero_tp, vec![vec![0, 1, 2, 3]; 2]).is_err());

        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 2, 16, 4, 2);
        assert!(LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 2, 3]]).is_err());
        assert!(
            LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 2, 16], vec![0, 1, 2, 3]])
                .is_err()
        );
        assert!(
            LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 1, 3], vec![0, 1, 2, 3]])
                .is_err()
        );

        let coord = LockstepSwapCoordinator::new(cfg, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert_eq!(
            coord.propose_and_wait_step(2, 0, &[], true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            coord.propose_and_wait_step(0, 1, &[], true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn test_dual_rank_lockstep_300_steps_asymmetric_timing_identical_plans_and_maps() {
        let num_layers = 4usize;
        let num_experts = 32usize;
        let hot_slots = 6usize;
        let initial: Vec<Vec<u16>> = (0..num_layers)
            .map(|l| (0..hot_slots).map(|s| ((l * 3 + s) % num_experts) as u16).collect())
            .collect();
        let mut cfg =
            LockstepSwapConfig::with_uniform_hot_slots(2, num_layers, num_experts, hot_slots, 3);
        cfg.use_doorkeeper = false;
        cfg.swap_cooldown = 2;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial.clone()).unwrap());

        let total_steps = 300u64;
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let c = Arc::clone(&coord);
            let mut local_map = initial.clone();
            handles.push(thread::spawn(move || {
                let mut plans = Vec::with_capacity(total_steps as usize);
                for step in 0..total_steps {
                    if (step as usize + rank) % 3 == 0 {
                        thread::sleep(Duration::from_micros(60));
                    }
                    let obs: Vec<LayerObservation> = (0..num_layers)
                        .map(|l| {
                            let phase = (step / 40) as usize;
                            let base = (phase * 7 + l * 5) % num_experts;
                            let mut hits = Vec::new();
                            let mut misses = Vec::new();
                            for k in 0..6usize {
                                let eid = ((base + k) % num_experts) as u16;
                                if local_map[l].contains(&eid) {
                                    hits.push(eid);
                                } else {
                                    misses.push(eid);
                                }
                            }
                            let cpu_us = if rank == 0 { 260.0 + (l as f32) * 15.0 } else { 95.0 };
                            LayerObservation {
                                layer: l,
                                hot_hit_eids: hits,
                                miss_eids: misses,
                                cpu_us,
                                ram_resident_mask: None,
                            }
                        })
                        .collect();
                    let plan = c.propose_and_wait_step(rank, step, &obs, true).unwrap();
                    apply_plan_local(&mut local_map, &plan);
                    c.barrier_step_done(rank, step).unwrap();
                    plans.push(plan);
                }
                (plans, local_map)
            }));
        }

        let (plans0, map0) = handles.remove(0).join().unwrap();
        let (plans1, map1) = handles.remove(0).join().unwrap();
        assert_eq!(plans0, plans1, "rank0 and rank1 received different lockstep plans");
        assert_eq!(map0, map1, "rank0 and rank1 diverged in final hot-slot maps");
        for l in 0..num_layers {
            assert_eq!(map0[l], coord.snapshot_slot_map(l));
        }
        let total_swaps: usize = plans0.iter().map(|p| p.commands.len()).sum();
        assert!(total_swaps > 0, "expected dynamic swaps to occur over 300 shifted steps");
        assert_ne!(map0, initial, "expected slot map to adapt away from initial placement");
    }

    #[test]
    fn test_ready_to_swap_veto_emits_empty_plan_without_mutation() {
        let initial = vec![vec![0u16, 1, 2, 3]];
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 2);
        cfg.use_doorkeeper = false;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial.clone()).unwrap());

        let c0 = Arc::clone(&coord);
        let c1 = Arc::clone(&coord);
        let h0 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![],
                miss_eids: vec![8, 8, 8, 9, 9, 9],
                cpu_us: 400.0,
                ram_resident_mask: None,
            }];
            c0.propose_and_wait_step(0, 0, &obs, true).unwrap()
        });
        let h1 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![],
                miss_eids: vec![8, 8, 8, 9, 9, 9],
                cpu_us: 400.0,
                ram_resident_mask: None,
            }];
            c1.propose_and_wait_step(1, 0, &obs, false).unwrap()
        });
        let p0 = h0.join().unwrap();
        let p1 = h1.join().unwrap();
        assert!(p0.commands.is_empty());
        assert!(p1.commands.is_empty());
        assert_eq!(coord.snapshot_slot_map(0), initial[0]);
    }

    #[test]
    fn test_cross_rank_ram_residency_intersection_gates_promotion() {
        let initial = vec![vec![0u16, 1, 2, 3]];
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 1);
        cfg.use_doorkeeper = false;
        cfg.swap_bias = 0.5;
        cfg.swap_ratio = 1.05;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial).unwrap());

        let m0 = vec![true; 16];
        let mut m1 = vec![true; 16];
        m1[10] = false;

        let run_step = |step: u64, mask0: Vec<bool>, mask1: Vec<bool>| {
            let c0 = Arc::clone(&coord);
            let c1 = Arc::clone(&coord);
            let t0 = thread::spawn(move || {
                let obs = vec![LayerObservation {
                    layer: 0,
                    hot_hit_eids: vec![],
                    miss_eids: vec![10, 10, 10, 10, 10],
                    cpu_us: 400.0,
                    ram_resident_mask: Some(mask0),
                }];
                c0.propose_and_wait_step(0, step, &obs, true).unwrap()
            });
            let t1 = thread::spawn(move || {
                let obs = vec![LayerObservation {
                    layer: 0,
                    hot_hit_eids: vec![],
                    miss_eids: vec![10, 10, 10, 10, 10],
                    cpu_us: 400.0,
                    ram_resident_mask: Some(mask1),
                }];
                c1.propose_and_wait_step(1, step, &obs, true).unwrap()
            });
            (t0.join().unwrap(), t1.join().unwrap())
        };

        let (p0, p1) = run_step(0, m0.clone(), m1);
        assert!(p0.commands.is_empty(), "expert 10 must not swap while rank1 lacks RAM residency");
        assert_eq!(p0, p1);

        let (p0_ok, p1_ok) = run_step(1, m0, vec![true; 16]);
        assert_eq!(p0_ok, p1_ok);
        assert_eq!(p0_ok.commands.len(), 1);
        assert_eq!(p0_ok.commands[0].new_eid, 10);
    }

    #[test]
    fn test_active_cancel_releases_done_barrier_after_agreement() {
        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 8, 2, 1);
        let coordinator = Arc::new(LockstepSwapCoordinator::new(cfg, vec![vec![0, 1]]).unwrap());
        thread::scope(|scope| {
            let peer = scope.spawn(|| coordinator.propose_and_wait_step(0, 0, &[], false).unwrap());
            coordinator.propose_and_wait_step(1, 0, &[], false).unwrap();
            peer.join().unwrap();
        });
        let peer = Arc::clone(&coordinator);
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = thread::spawn(move || {
            tx.send(peer.barrier_step_done(0, 0)).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !coordinator.mu.lock().unwrap().done.arrived[0] {
            if Instant::now() >= deadline {
                coordinator.cancel();
                panic!("peer never entered done barrier");
            }
            thread::yield_now();
        }
        coordinator.cancel();
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap().unwrap_err().kind(), io::ErrorKind::Interrupted);
        waiter.join().unwrap();
        assert_eq!(coordinator.barrier_step_done(1, 0).unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert_eq!(coordinator.propose_and_wait_step(0, 1, &[], true).unwrap_err().kind(), io::ErrorKind::Interrupted);
    }

    #[test]
    fn test_cancel_unblocks_waiter_under_100ms() {
        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 1);
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, vec![vec![0, 1, 2, 3]]).unwrap());
        let c0 = Arc::clone(&coord);
        let t0 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![0],
                miss_eids: vec![],
                cpu_us: 200.0,
                ram_resident_mask: None,
            }];
            c0.propose_and_wait_step(0, 0, &obs, true)
        });
        thread::sleep(Duration::from_millis(15));
        let t_cancel = Instant::now();
        coord.cancel();
        let res = t0.join().unwrap();
        assert!(res.is_err());
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(t_cancel.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn test_lockstep_burst_hysteresis_enter_wide_batch_pause_and_safety_valve() {
        const LAYERS: usize = 4;
        const EXPERTS: usize = 64;
        const HOT: usize = 16;
        let initial: Vec<Vec<u16>> = (0..LAYERS).map(|_| (0..HOT as u16).collect()).collect();
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, LAYERS, EXPERTS, HOT, 4);
        cfg.max_per_layer = 2;
        cfg.burst_max_swaps = 12;
        cfg.burst_per_layer = 4;
        cfg.burst_hit_drop = 0.055;
        cfg.burst_max_steps = 12;
        cfg.burst_cooldown_steps = 6;
        cfg.swap_cooldown = 0;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial.clone()).unwrap());

        let run_step = |step: u64,
                        maps: &mut [Vec<Vec<u16>>; 2],
                        tokens: usize,
                        hot_hits: u64,
                        miss_pool: &[u16],
                        caps: &[usize; LAYERS]| {
            let mut res = Vec::with_capacity(2);
            thread::scope(|scope| {
                let mut h = Vec::new();
                for (rank, map) in maps.iter().enumerate() {
                    let c = Arc::clone(&coord);
                    let obs: Vec<LayerObservation> = (0..LAYERS)
                        .map(|l| {
                            let hot_hit_eids = map[l][..8].to_vec();
                            let miss_eids: Vec<u16> = miss_pool
                                .iter()
                                .copied()
                                .filter(|e| !map[l].contains(e))
                                .flat_map(|e| std::iter::repeat_n(e, 4))
                                .collect();
                            LayerObservation {
                                layer: l,
                                hot_hit_eids,
                                miss_eids,
                                cpu_us: 280.0,
                                ram_resident_mask: None,
                            }
                        })
                        .collect();
                    h.push(scope.spawn(move || {
                        c.propose_and_wait_step_with_metrics(
                            rank,
                            step,
                            &obs,
                            true,
                            caps,
                            tokens,
                            hot_hits,
                        )
                        .unwrap()
                    }));
                }
                for th in h {
                    res.push(th.join().unwrap());
                }
            });
            assert_eq!(res[0], res[1], "ranks diverged at step {step}");
            for (rank, map) in maps.iter_mut().enumerate() {
                apply_plan_local(map, &res[rank]);
            }
            res[0].clone()
        };

        let mut maps = [initial.clone(), initial];
        let mut step = 0u64;
        let mut max_burst_cmds = 0usize;
        // 1. Low hit rate triggers burst and scales per-step commands above max_swaps_per_step (4) up to 12.
        for s in 0..6u64 {
            let cold_batch = if s % 2 == 1 {
                [20u16, 21, 22, 23]
            } else {
                [16u16, 17, 18, 19]
            };
            let plan = run_step(step, &mut maps, 1, 24, &cold_batch, &[4, 4, 4, 4]);
            max_burst_cmds = max_burst_cmds.max(plan.commands.len());
            step += 1;
        }
        assert!(max_burst_cmds > 4 && max_burst_cmds <= 12, "expected burst >4..=12, got {max_burst_cmds}");
        assert_eq!(coord.burst_stats().1, 1);

        // 2. Wide multi-session batch (tokens > burst_max_tokens=12) pauses burst back to <= 4 swaps/step.
        let wide_plan = run_step(step, &mut maps, 16, 20, &[24, 25, 26, 27], &[4, 4, 4, 4]);
        assert!(wide_plan.commands.len() <= 4, "wide batch must clamp swaps <= 4, got {}", wide_plan.commands.len());
        step += 1;

        // 3. High hit-rate recovery exits burst cleanly so burst step counter stops advancing.
        for _ in 0..30 {
            let _ = run_step(step, &mut maps, 1, 180, &[28], &[4, 4, 4, 4]);
            step += 1;
        }
        let (bs_recovered, ep_recovered) = coord.burst_stats();
        for _ in 0..3 {
            let _ = run_step(step, &mut maps, 1, 180, &[28], &[4, 4, 4, 4]);
            step += 1;
        }
        assert_eq!(coord.burst_stats(), (bs_recovered, ep_recovered), "burst should stay inactive after recovery");

        // 4. Domain shift re-enters burst within ~3-5 steps and permanently flatter hit rate trips burst_max_steps safety valve.
        for _ in 0..15 {
            let _ = run_step(step, &mut maps, 1, 35, &[29, 30, 31, 32], &[4, 4, 4, 4]);
            step += 1;
            if coord.burst_stats().1 > ep_recovered {
                break;
            }
        }
        let ep_shifted = coord.burst_stats().1;
        assert!(ep_shifted > ep_recovered, "expected new burst episode on domain shift");

        for _ in 0..15 {
            let _ = run_step(step, &mut maps, 1, 56, &[33, 34, 35], &[4, 4, 4, 4]);
            step += 1;
        }
        let (bs_valved, ep_valved) = coord.burst_stats();
        for _ in 0..3 {
            let _ = run_step(step, &mut maps, 1, 56, &[33, 34, 35], &[4, 4, 4, 4]);
            step += 1;
        }
        assert_eq!(
            coord.burst_stats(),
            (bs_valved, ep_valved),
            "safety valve must stop burst after burst_max_steps"
        );
    }
}
