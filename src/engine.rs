use crate::gpu::Device;
use crate::loader::{self, Weights};
use crate::plan::Settings;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, sys,
};
use std::collections::{BTreeMap, HashMap};

pub const VOCABULARY: usize = 248320;
pub struct Configuration {
    load: Settings,
    capacity: usize,
    chunk: usize,
}

impl Configuration {
    pub fn parse(options: &[String]) -> Result<Self> {
        let mut loader = Vec::new();
        let mut capacity = 131072;
        let mut chunk = 256;
        for option in options {
            if let Some(value) = option.strip_prefix("--context=") {
                capacity = value.parse()?;
            } else if let Some(value) = option.strip_prefix("--chunk=") {
                chunk = value.parse()?;
            } else {
                loader.push(option.clone());
            }
        }
        ensure!(
            matches!(capacity, 131072 | 262144 | 524288 | 1048576),
            "unsupported context length"
        );
        ensure!(matches!(chunk, 256 | 512 | 1024), "unsupported chunk size");
        Ok(Self {
            load: Settings::parse(&loader)?,
            capacity,
            chunk,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Run {
    model: u64,
    rows: u64,
    history: u64,
    cache: u64,
    tokens: u64,
    logits: u64,
    importance: u64,
    start: u32,
    count: u32,
    capacity: u32,
    layer: u32,
    stage: u32,
    outputs: u32,
    predictions: u64,
    expanded: u64,
}

const _: () = assert!(size_of::<Run>() == 96);
unsafe impl DeviceRepr for Run {}

#[derive(Default)]
pub struct Profile {
    events: Vec<(&'static str, CudaEvent, CudaEvent)>,
    pub milliseconds: BTreeMap<&'static str, f32>,
}

impl Profile {
    fn collect(&mut self) -> Result<()> {
        for (kernel, start, end) in self.events.drain(..) {
            *self.milliseconds.entry(kernel).or_default() += start.elapsed_ms(&end)?;
        }
        Ok(())
    }
}

pub struct Engine {
    device: Device,
    weights: Weights,
    expanded: CudaSlice<u8>,
    rows: CudaSlice<u8>,
    history: CudaSlice<u8>,
    cache: CudaSlice<u8>,
    tokens: CudaSlice<u32>,
    logits: CudaSlice<f32>,
    predictions: CudaSlice<u32>,
    importance: CudaSlice<f32>,
    kernels: HashMap<&'static str, CudaFunction>,
    pub profile: Option<Profile>,
    count: usize,
}

fn workspace(device: &Device) -> Result<[usize; 4]> {
    let kernel = device.module.load_function("workspace_sizes")?;
    let mut sizes = device.stream.alloc_zeros::<u64>(4)?;
    let config = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        device
            .stream
            .launch_builder(&kernel)
            .arg(&mut sizes)
            .launch(config)?
    };
    let numbers = device.stream.clone_dtoh(&sizes)?;
    device.stream.synchronize()?;
    ensure!(
        numbers.iter().all(|size| *size > 0 && *size < 1 << 30),
        "invalid device workspace"
    );
    Ok([
        numbers[0] as usize,
        numbers[1] as usize,
        numbers[2] as usize,
        numbers[3] as usize,
    ])
}

fn expand_weights(device: &Device, weights: &Weights, layer_size: usize) -> Result<CudaSlice<u8>> {
    let kernel = device.module.load_function("prepare_projections")?;
    let mut expanded = unsafe { device.stream.alloc::<u8>(40 * layer_size)? };
    ensure!(
        layer_size.is_multiple_of(4096),
        "unaligned projection tiles"
    );
    let config = LaunchConfig {
        grid_dim: ((layer_size / 4096) as u32, 40, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        device
            .stream
            .launch_builder(&kernel)
            .arg(&weights.pointers)
            .arg(&mut expanded)
            .launch(config)?;
    }
    let verify = device.module.load_function("verify_projections")?;
    let mut invalid = device.stream.alloc_zeros::<i32>(1)?;
    let config = LaunchConfig {
        grid_dim: (12352 + 2048 + 2 * 512 + 2048 + 2 * 272, 40, 1),
        ..config
    };
    unsafe {
        device
            .stream
            .launch_builder(&verify)
            .arg(&weights.pointers)
            .arg(&expanded)
            .arg(&mut invalid)
            .launch(config)?;
    }
    let error = device.stream.clone_dtoh(&invalid)?;
    device.stream.synchronize()?;
    ensure!(
        error[0] == 0,
        "invalid expanded projection in layer {}",
        error[0] - 1
    );
    Ok(expanded)
}

impl Engine {
    pub fn new(config: Configuration) -> Result<Self> {
        let Configuration {
            load,
            capacity,
            chunk,
        } = config;
        let (device, weights) = loader::load(load)?;
        let [row_size, history_size, entry_size, layer_size] = workspace(&device)?;
        let start = std::time::Instant::now();
        let expanded = expand_weights(&device, &weights, layer_size)?;
        eprintln!(
            "expanded_bytes={} expansion={:.5} prepared_at={:.6}",
            expanded.len(),
            start.elapsed().as_secs_f64(),
            crate::PROCESS_START.elapsed().as_secs_f64()
        );
        let stream = &device.stream;
        let rows = stream.alloc_zeros(chunk * row_size)?;
        let history = stream.alloc_zeros(history_size)?;
        let cache = stream.alloc_zeros(capacity * 10 * entry_size)?;
        let tokens = stream.alloc_zeros(capacity)?;
        let logits = stream.alloc_zeros(VOCABULARY)?;
        let predictions = stream.alloc_zeros(chunk)?;
        let importance = stream.alloc_zeros(chunk * (capacity / 4))?;
        stream.synchronize()?;
        let (free, total) = device.context.mem_get_info()?;
        eprintln!(
            "capacity={capacity} chunk={chunk} history_bytes={history_size} cache_bytes={} used_bytes={}",
            cache.len(),
            total - free
        );
        Ok(Self {
            device,
            weights,
            expanded,
            rows,
            history,
            cache,
            tokens,
            logits,
            predictions,
            importance,
            kernels: HashMap::new(),
            profile: None,
            count: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.tokens.len()
    }

    pub fn chunk(&self) -> usize {
        self.predictions.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.device.stream.memset_zeros(&mut self.history)?;
        self.count = 0;
        Ok(())
    }

    fn launch(&mut self, name: &'static str, run: Run, blocks: u32, threads: u32) -> Result<()> {
        if !self.kernels.contains_key(name) {
            self.kernels
                .insert(name, self.device.module.load_function(name).context(name)?);
        }
        let tokens = match name {
            "recurrence" | "recurrent_history" | "phrase_history" | "group_experts" => 1,
            "vocabulary" => run.outputs.div_ceil(8),
            "index_scores" => run.count.div_ceil(16),
            "choose_token" => run.outputs,
            "mix_down" => run.count.div_ceil(8 * (threads / 32)),
            "mix_up" | "route_logits" | "phrase_project" | "project_input" | "project_output"
            | "shared_up" | "shared_down" => run.count.div_ceil(8),
            "expert_up" | "expert_down" => (8 * run.count).min(run.count + 224),
            _ => run.count,
        };
        let config = LaunchConfig {
            grid_dim: (blocks, tokens, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let event = || {
            self.device
                .stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
        };
        let start = self.profile.as_ref().map(|_| event()).transpose()?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels[name])
                .arg(&run)
                .launch(config)
                .context(name)?
        };
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.events.push((name, start, event()?));
        }
        Ok(())
    }

    fn mix(&mut self, run: Run) -> Result<()> {
        self.launch("normalize", run, 4, 256)?;
        self.launch("mix_down", run, 17, 128)?;
        self.launch("mix_up", run, 32, 128)
    }

    fn forward(&mut self, count: usize, outputs: usize) -> Result<()> {
        assert!(outputs <= count && outputs * VOCABULARY <= self.logits.len());
        let stream = &self.device.stream;
        let mut run = Run {
            model: self.weights.pointers.device_ptr(stream).0,
            rows: self.rows.device_ptr(stream).0,
            history: self.history.device_ptr(stream).0,
            cache: self.cache.device_ptr(stream).0,
            tokens: self.tokens.device_ptr(stream).0,
            logits: self.logits.device_ptr(stream).0,
            importance: self.importance.device_ptr(stream).0,
            start: self.count as u32,
            count: count as u32,
            capacity: self.tokens.len() as u32,
            layer: 0,
            stage: 0,
            outputs: outputs as u32,
            predictions: self.predictions.device_ptr(stream).0,
            expanded: self.expanded.device_ptr(stream).0,
        };
        self.launch("embed", run, 32, 256)?;
        for layer in 0..40 {
            run.layer = layer;
            run.stage = 0;
            if layer == 1 {
                self.launch("phrase_lookup", run, 16, 128)?;
                self.launch("phrase_project", run, 160, 128)?;
                self.launch("phrase_gate", run, 4, 256)?;
                self.launch("phrase_filter", run, 32, 256)?;
                self.launch("phrase_history", run, 32, 256)?;
            }
            self.mix(run)?;
            if layer % 4 == 3 {
                self.launch("project_input", run, 154, 128)?;
                self.launch("attention_cache", run, 18, 256)?;
                self.launch("index_keys", run, 5, 128)?;
                let groups = (run.start + run.count) / 4;
                if groups > 512 {
                    self.launch("index_scores", run, groups.div_ceil(64), 256)?;
                    self.launch("select_groups", run, 1, 256)?;
                }
                if count <= 8 {
                    self.launch("attention_scores", run, 16, 256)?;
                } else {
                    self.launch("attention_prompt", run, 4, 256)?;
                }
                self.launch("attention_values", run, 2, 512)?;
            } else {
                self.launch("project_input", run, 193, 128)?;
                self.launch("recurrent_filter", run, 64, 128)?;
                self.launch("recurrent_history", run, 32, 256)?;
                self.launch("recurrence", run, 256, 256)?;
                self.launch("recurrent_gate", run, 32, 128)?;
            }
            self.launch("project_output", run, 32, 128)?;
            self.launch("inject", run, 32, 256)?;
            run.stage = 1;
            self.mix(run)?;
            self.launch("route_logits", run, 17, 32)?;
            self.launch("route", run, 1, 256)?;
            if count > 1 {
                self.launch("group_experts", run, 1, 256)?;
            }
            self.launch("pack_gate_input", run, 4, 256)?;
            self.launch("expert_up", run, 8, 128)?;
            self.launch("shared_up", run, 8, 128)?;
            self.launch("pack_down_input", run, 8, 256)?;
            self.launch("expert_down", run, 32, 128)?;
            self.launch("shared_down", run, 32, 128)?;
            self.launch("combine", run, 8, 256)?;
            self.launch("inject", run, 32, 256)?;
        }
        if outputs > 0 {
            run.stage = 2;
            self.mix(run)?;
            self.launch("vocabulary", run, VOCABULARY as u32 / 64, 128)?;
            self.launch("choose_token", run, 1, 512)?;
        }
        self.device.stream.synchronize()?;
        if let Some(profile) = &mut self.profile {
            profile.collect()?;
        }
        self.count += count;
        Ok(())
    }

    fn upload(&mut self, tokens: &[u32]) -> Result<usize> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.tokens.len() - self.count,
            "context capacity exceeded or empty input"
        );
        ensure!(
            tokens.iter().all(|&id| id < VOCABULARY as u32),
            "invalid token"
        );
        let end = self.count + tokens.len();
        self.device
            .stream
            .memcpy_htod(tokens, &mut self.tokens.slice_mut(self.count..end))?;
        Ok(end)
    }

    pub fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<()> {
        ensure!(tokens.len() <= self.chunk(), "chunk exceeds workspace");
        self.upload(tokens)?;
        self.forward(tokens.len(), 0)
    }

    fn predictions(&self, length: usize) -> Result<Vec<u32>> {
        let ids = self
            .device
            .stream
            .clone_dtoh(&self.predictions.slice(..length))?;
        self.device.stream.synchronize()?;
        ensure!(
            ids.iter().all(|&id| id < VOCABULARY as u32),
            "nonfinite logits"
        );
        Ok(ids)
    }

    pub fn teacher(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        let max_rows = tokens.len().min(self.chunk());
        if self.logits.len() < max_rows * VOCABULARY {
            self.logits = self.device.stream.alloc_zeros(max_rows * VOCABULARY)?;
        }
        let end = self.upload(tokens)?;
        let mut predictions = Vec::with_capacity(tokens.len());
        while self.count < end {
            let rows = (end - self.count).min(self.chunk());
            self.forward(rows, rows)?;
            predictions.extend(self.predictions(rows)?);
        }
        Ok(predictions)
    }

    pub fn append(&mut self, tokens: &[u32], chunk: usize) -> Result<u32> {
        ensure!((1..=self.chunk()).contains(&chunk), "invalid chunk size");
        let end = self.upload(tokens)?;
        while self.count < end {
            let length = (end - self.count).min(chunk);
            self.forward(length, usize::from(self.count + length == end))?;
        }
        Ok(self.predictions(1)?[0])
    }

    pub fn scores(&self) -> Result<Vec<f32>> {
        let scores = self
            .device
            .stream
            .clone_dtoh(&self.logits.slice(..VOCABULARY))?;
        self.device.stream.synchronize()?;
        ensure!(
            scores.iter().all(|value| value.is_finite()),
            "nonfinite logits"
        );
        Ok(scores)
    }
}

pub fn greedy(scores: &[f32]) -> u32 {
    let mut best = 0;
    for index in 1..scores.len() {
        if scores[index] > scores[best] {
            best = index;
        }
    }
    best as u32
}

pub fn stop(token: u32) -> bool {
    matches!(token, 248044 | 248046)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_and_prompt_chunks_stay_within_kernel_limits() {
        let default = Configuration::parse(&[]).unwrap();
        assert_eq!((default.capacity, default.chunk), (131072, 256));
        for capacity in [131072, 262144, 524288, 1048576] {
            for chunk in [256, 512, 1024] {
                let options = [
                    format!("--context={capacity}"),
                    format!("--chunk={chunk}"),
                    "--file".into(),
                ];
                let settings = Configuration::parse(&options).unwrap();
                assert_eq!((settings.capacity, settings.chunk), (capacity, chunk));
                assert_eq!(settings.load.storage, crate::plan::Storage::File);
            }
        }
        for option in [
            "--context=0",
            "--context=1048577",
            "--chunk=0",
            "--chunk=2048",
        ] {
            assert!(Configuration::parse(&[option.to_owned()]).is_err());
        }
    }

    #[test]
    fn greedy_prefers_the_first_maximum_and_preserves_special_tokens() {
        assert_eq!(greedy(&[-3., -1., -1., -4.]), 1);
        assert!(stop(248044) && stop(248046));
        assert!(!stop(248058) && !stop(248059));
    }
}
