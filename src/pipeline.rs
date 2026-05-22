use cudarc::driver::{CudaDevice, CudaSlice, LaunchAsync, LaunchConfig};
use std::sync::Arc;
use anyhow::Result;

/// Basic CUDA pipeline: Init → H2D → Launch → D2H
pub struct CudaPipeline {
    device: Arc<CudaDevice>,
}

impl CudaPipeline {
    /// Stage 1: Initialize device
    pub fn new() -> Result<Self> {
        Ok(Self { device: CudaDevice::new(0)? })
    }

    /// Stage 2: Host to Device
    pub fn h2d<T: cudarc::driver::DeviceRepr>(&self, data: &[T]) -> Result<CudaSlice<T>> {
        Ok(self.device.htod_sync_copy(data)?)
    }

    /// Stage 3: Launch kernel
    pub fn launch(
        &self,
        ptx: &str,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut dyn LaunchAsync,
    ) -> Result<()> {
        let module = self.device.load_ptx(ptx.into(), name, &[name])?;
        let func = module.get_func(name)?;
        let cfg = LaunchConfig { grid_dim: grid, block_dim: block, shared_mem_bytes: 0 };
        unsafe { func.launch(cfg, args)? };
        Ok(())
    }

    /// Stage 4: Device to Host
    pub fn d2h<T: cudarc::driver::DeviceRepr>(&self, data: &CudaSlice<T>) -> Result<Vec<T>> {
        Ok(self.device.dtoh_sync_copy(data)?)
    }

    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }
}
