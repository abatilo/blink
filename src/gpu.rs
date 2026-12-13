use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

pub struct Device {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
}

fn e2m1(code: u8) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

fn matrix(rows: usize, mut seed: u32) -> (Vec<u8>, Vec<[f32; 128]>) {
    let mut encoded = vec![0u8; rows * 72];
    let mut dense = vec![[0.; 128]; rows];
    for (row, values) in dense.iter_mut().enumerate() {
        for (column, value) in values.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let code = (seed >> 28) as u8;
            let scale = ((row * 3 + column / 16) % 8) as u8;
            encoded[64 * row + column / 2] |= code << ((column % 2) * 4);
            encoded[64 * rows + row * 8 + column / 16] = 0x38 + scale;
            *value = e2m1(code) * (1. + f32::from(scale) / 8.);
        }
    }
    (encoded, dense)
}

impl Device {
    pub fn open() -> Result<Self> {
        ensure!(
            unsafe { sys::is_culib_present() },
            "CUDA driver unavailable"
        );
        let context = CudaContext::new(0).context("initialize CUDA device 0")?;
        let capability = context.compute_capability()?;
        ensure!(
            capability == (12, 0),
            "expected SM120, found {capability:?}"
        );
        let stream = context.default_stream();
        let module = context.load_module(Ptx::from_file("/blink.cubin"))?;
        Ok(Self {
            context,
            stream,
            module,
        })
    }

    pub fn check_matrix(&self) -> Result<()> {
        let kernel = self.module.load_function("check_matrix")?;
        let (left, weights) = matrix(16, 108);
        let (right, inputs) = matrix(8, 754);
        let device_weights = self.stream.clone_htod(&left)?;
        let device_inputs = self.stream.clone_htod(&right)?;
        let mut product = self.stream.alloc_zeros::<f32>(128)?;
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(&device_weights)
                .arg(&device_inputs)
                .arg(&mut product)
                .launch(config)?;
        }
        let values = self.stream.clone_dtoh(&product)?;
        self.stream.synchronize()?;
        for (row, weight) in weights.iter().enumerate() {
            for (column, input) in inputs.iter().enumerate() {
                let expected: f32 = weight
                    .iter()
                    .zip(input)
                    .map(|(left, right)| left * right)
                    .sum();
                let actual = values[row * 8 + column];
                ensure!(
                    actual == expected,
                    "FP4 matrix mismatch at {row},{column}: {actual} instead of {expected}"
                );
            }
        }
        Ok(())
    }

    pub fn check(&self) -> Result<()> {
        self.check_matrix()?;
        let kernel = self.module.load_function("check_formats")?;
        let mut output = self.stream.alloc_zeros::<f32>(112)?;
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&kernel)
                .arg(&mut output)
                .launch(config)?
        };
        let values = self.stream.clone_dtoh(&output)?;
        self.stream.synchronize()?;
        for index in 0..16 {
            ensure!(
                values[index] == e2m1(index as u8) * 0.5,
                "NVFP4 mismatch at {index}"
            );
            let base = if index < 8 { 0.5 } else { 1.0 };
            ensure!(
                values[index + 16] == base * (1.0 + (index % 8) as f32 / 8.0),
                "MXFP8 mismatch at {index}"
            );
            let expected = 0.5 / (1.0 + (8.0 - index as f32).exp());
            ensure!(
                (values[index + 32] - expected).abs() < 1e-6,
                "recurrent sigmoid mismatch at {index}"
            );
        }
        let quantized = [
            0., 0., 0.5, 1., 1., 1., 1.5, 2., 2., 2., 3., 4., 4., 4., 6., -6.,
        ];
        for (block, factor) in [1., -0.5, 0., 0.].iter().enumerate() {
            for (index, value) in quantized.iter().enumerate() {
                ensure!(
                    values[48 + 16 * block + index] == factor * value,
                    "NVFP4 activation mismatch at {block}:{index}"
                );
            }
        }
        let (free, total) = self.context.mem_get_info()?;
        println!(
            "{} sm_120 free_bytes={free} total_bytes={total} nvfp4=ok mxfp8=ok recurrent_gate=ok activations=ok matrix=ok",
            self.context.name()?
        );
        Ok(())
    }
}
