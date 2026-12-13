use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

pub struct Device {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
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

    pub fn check(&self) -> Result<()> {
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
            let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][index % 8];
            let sign = if index < 8 { 1.0 } else { -1.0 };
            ensure!(
                values[index] == sign * magnitude * 0.5,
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
            "{} sm_120 free_bytes={free} total_bytes={total} nvfp4=ok mxfp8=ok recurrent_gate=ok activations=ok",
            self.context.name()?
        );
        Ok(())
    }
}
