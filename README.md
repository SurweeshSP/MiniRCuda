# MiniRCUDA - Basic CUDA Pipeline in Rust

A minimal, educational CUDA execution pipeline demonstrating GPU computing fundamentals through Rust and the cudarc library.

## Project Overview

MiniRCUDA implements the complete CUDA execution flow in ~100 lines of core code, making GPU programming concepts accessible and understandable. This project serves as a learning foundation for understanding how CPU and GPU communicate to perform parallel computations.

## Architecture

### Four-Stage Execution Pipeline

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  Stage 1    │ -> │   Stage 2    │ -> │   Stage 3   │ -> │   Stage 4    │
│  Initialize │    │  H2D Transfer│    │   Launch    │    │  D2H Transfer│
│   Device    │    │  (PCIe Copy) │    │   Kernel    │    │  (Readback)  │
└─────────────┘    └──────────────┘    └─────────────┘    └──────────────┘
     CPU                 PCIe                GPU                 PCIe
```

1. **Initialize** - Create CUDA device context via `CudaDevice::new(0)`
2. **H2D Transfer** - Copy host (CPU) data to device (GPU) memory via PCIe
3. **Launch Kernel** - Execute PTX assembly code on GPU with grid/block configuration
4. **D2H Transfer** - Copy results back from device to host memory

### Thread Hierarchy

CUDA organizes parallel execution in a three-level hierarchy:

```
Grid (blockIdx.x, blockIdx.y, blockIdx.z)
  └─ Block (threadIdx.x, threadIdx.y, threadIdx.z)
       └─ Warp (32 threads executing in lockstep)
            └─ Thread (individual execution unit)
```

**Global Thread Index Calculation:**
```c
idx = blockIdx.x * blockDim.x + threadIdx.x
```

This formula maps each thread to a unique array element in parallel operations.

### Memory Hierarchy

| Memory Type | Latency | Scope | Usage |
|-------------|---------|-------|-------|
| Registers | ~1 cycle | Per-thread | Local variables |
| Shared Memory | ~25 cycles | Per-block | Block-local cache |
| L2 Cache | ~200 cycles | Per-device | Automatic caching |
| Global Memory | ~600 cycles | Per-device | Main GPU RAM |
| CPU RAM (PCIe) | ~100K cycles | Host | Data transfers |

## Project Structure

```
mini-rcuda/
├── src/
│   ├── lib.rs          # Public API exports
│   ├── pipeline.rs     # Core 4-stage pipeline implementation
│   └── main.rs         # Vector addition example with PTX kernel
├── Cargo.toml          # Dependencies (cudarc, anyhow)
├── README.md           # This file
└── current-state.md    # Development log and learning notes
```

##  Quick Start

### Prerequisites

- NVIDIA GPU with compute capability 5.2+ (Maxwell architecture or newer)
- CUDA Toolkit 11.8 or later
- Rust 1.70+

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd mini-rcuda

# Build the project
cargo build --release

# Run the vector addition example
cargo run --release
```

### Expected Output

```
=== Basic CUDA Pipeline ===

Stage 1: Initialize device
Stage 2: Host → Device transfer
Stage 3: Launch kernel
Stage 4: Device → Host transfer

Verification:
a[0] = 0, b[0] = 0, c[0] = 0
a[10] = 10, b[10] = 20, c[10] = 30
```

## Usage Example

```rust
use mini_rcuda::CudaPipeline;

fn main() -> anyhow::Result<()> {
    // Stage 1: Initialize
    let pipeline = CudaPipeline::new()?;
    
    // Prepare input data
    let a: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let b: Vec<f32> = vec![5.0, 6.0, 7.0, 8.0];
    
    // Stage 2: Transfer to GPU
    let mut d_a = pipeline.h2d(&a)?;
    let mut d_b = pipeline.h2d(&b)?;
    let mut d_c = pipeline.device().alloc_zeros::<f32>(4)?;
    
    // Stage 3: Launch kernel
    let blocks = 1;
    let threads = 256;
    pipeline.launch(
        PTX_SOURCE,
        "vector_add",
        (blocks, 1, 1),    // Grid dimensions
        (threads, 1, 1),   // Block dimensions
        &mut (&mut d_a, &mut d_b, &mut d_c, 4u32),
    )?;
    
    // Stage 4: Transfer back to CPU
    let result = pipeline.d2h(&d_c)?;
    
    println!("Result: {:?}", result); // [6.0, 8.0, 10.0, 12.0]
    Ok(())
}
```

##  Understanding the PTX Kernel

The vector addition kernel is written in PTX (Parallel Thread Execution) assembly:

```ptx
.visible .entry vector_add(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 c_ptr,
    .param .u32 n
) {
    // Calculate global thread index
    mov.u32 %tid, %tid.x;           // threadIdx.x
    mov.u32 %ntid, %ntid.x;         // blockDim.x
    mov.u32 %ctaid, %ctaid.x;       // blockIdx.x
    mad.lo.u32 %idx, %ctaid, %ntid, %tid;  // idx = blockIdx * blockDim + threadIdx
    
    // Bounds check
    ld.param.u32 %n, [n];
    setp.ge.u32 p, %idx, %n;
    @p bra done;                    // Exit if idx >= n
    
    // Load addresses and compute offset
    ld.param.u64 %a_addr, [a_ptr];
    mul.wide.u32 %offset, %idx, 4;  // 4 bytes per f32
    add.u64 %a_addr, %a_addr, %offset;
    
    // Load values, add, and store
    ld.global.f32 %a_val, [%a_addr];
    ld.global.f32 %b_val, [%b_addr];
    add.f32 %c_val, %a_val, %b_val;
    st.global.f32 [%c_addr], %c_val;
    
done:
    ret;
}
```

##  Key Concepts

### Grid and Block Configuration

For an array of size N with 256 threads per block:

```rust
let threads_per_block = 256;
let blocks = (N + threads_per_block - 1) / threads_per_block;  // Ceiling division
```

Example: N = 1024 → blocks = 4, each processing 256 elements

### Memory Transfer Overhead

- **PCIe Bandwidth**: ~16 GB/s (PCIe 3.0 x16)
- **GPU Memory Bandwidth**: ~900 GB/s (GDDR6)
- **Transfer Latency**: ~10-20 μs per transfer
- **Kernel Launch Overhead**: ~5-10 μs

**Breakeven Point**: GPU becomes faster than CPU around 10K-100K elements due to overhead.

### Type Safety with cudarc

The `CudaSlice<T>` type provides compile-time guarantees:
- Type-safe device memory pointers
- Automatic memory management (RAII)
- Prevents host/device pointer confusion

##  API Reference

### `CudaPipeline`

```rust
impl CudaPipeline {
    // Initialize CUDA device (GPU 0)
    pub fn new() -> Result<Self>
    
    // Host to Device transfer
    pub fn h2d<T>(&self, data: &[T]) -> Result<CudaSlice<T>>
    
    // Launch PTX kernel
    pub fn launch(
        &self,
        ptx: &str,              // PTX source code
        name: &str,             // Kernel function name
        grid: (u32, u32, u32),  // Grid dimensions (blocks)
        block: (u32, u32, u32), // Block dimensions (threads)
        args: &mut dyn LaunchAsync,  // Kernel arguments
    ) -> Result<()>
    
    // Device to Host transfer
    pub fn d2h<T>(&self, data: &CudaSlice<T>) -> Result<Vec<T>>
    
    // Access underlying device
    pub fn device(&self) -> &Arc<CudaDevice>
}
```

##  Troubleshooting

### "CUDA driver not found"
- Install NVIDIA CUDA Toolkit from [nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)
- Ensure `nvcc --version` works in terminal

### "No CUDA-capable device detected"
- Verify GPU with `nvidia-smi`
- Check compute capability: `nvidia-smi --query-gpu=compute_cap --format=csv`

### "PTX compilation failed"
- Verify PTX syntax matches CUDA version
- Check `.version` and `.target` directives in PTX

##  Learning Resources

- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [PTX ISA Reference](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [cudarc Documentation](https://docs.rs/cudarc/)
- [GPU Architecture Basics](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)

##  Roadmap

- [ ] Add matrix multiplication kernel (2D grid)
- [ ] Implement shared memory optimization
- [ ] Add ReLU activation function
- [ ] Benchmarking suite with CPU comparison
- [ ] Multi-GPU support
- [ ] CUDA streams for async execution

##  License

MIT License - See LICENSE file for details

##  Contributing

Contributions welcome! This is an educational project focused on clarity and simplicity.

---

**Note**: This project prioritizes educational value over performance. Production GPU code should use optimized libraries like cuBLAS, cuDNN, or Thrust.
