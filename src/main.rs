use mini_rcuda::CudaPipeline;
use anyhow::Result;

const VECTOR_ADD_PTX: &str = r#"
.version 7.0
.target sm_52
.address_size 64

.visible .entry vector_add(
    .param .u64 a_ptr,
    .param .u64 b_ptr,
    .param .u64 c_ptr,
    .param .u32 n
) {
    .reg .pred p;
    .reg .u32 %tid, %ntid, %ctaid, %idx, %n;
    .reg .u64 %a_addr, %b_addr, %c_addr, %offset;
    .reg .f32 %a_val, %b_val, %c_val;

    mov.u32 %tid, %tid.x;
    mov.u32 %ntid, %ntid.x;
    mov.u32 %ctaid, %ctaid.x;
    mad.lo.u32 %idx, %ctaid, %ntid, %tid;

    ld.param.u32 %n, [n];
    setp.ge.u32 p, %idx, %n;
    @p bra done;

    ld.param.u64 %a_addr, [a_ptr];
    ld.param.u64 %b_addr, [b_ptr];
    ld.param.u64 %c_addr, [c_ptr];

    mul.wide.u32 %offset, %idx, 4;
    add.u64 %a_addr, %a_addr, %offset;
    add.u64 %b_addr, %b_addr, %offset;
    add.u64 %c_addr, %c_addr, %offset;

    ld.global.f32 %a_val, [%a_addr];
    ld.global.f32 %b_val, [%b_addr];
    add.f32 %c_val, %a_val, %b_val;
    st.global.f32 [%c_addr], %c_val;

done:
    ret;
}
"#;

fn main() -> Result<()> {
    println!("=== Basic CUDA Pipeline ===\n");

    // Stage 1: Initialize
    println!("Stage 1: Initialize device");
    let pipeline = CudaPipeline::new()?;

    // Prepare data
    let n = 1024;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i * 2) as f32).collect();

    // Stage 2: H2D transfer
    println!("Stage 2: Host → Device transfer");
    let mut d_a = pipeline.h2d(&a)?;
    let mut d_b = pipeline.h2d(&b)?;
    let mut d_c = pipeline.device().alloc_zeros::<f32>(n)?;

    // Stage 3: Launch kernel
    println!("Stage 3: Launch kernel");
    let threads = 256;
    let blocks = (n as u32 + threads - 1) / threads;
    pipeline.launch(
        VECTOR_ADD_PTX,
        "vector_add",
        (blocks, 1, 1),
        (threads, 1, 1),
        &mut (&mut d_a, &mut d_b, &mut d_c, n as u32),
    )?;

    // Stage 4: D2H transfer
    println!("Stage 4: Device → Host transfer");
    let result = pipeline.d2h(&d_c)?;

    // Verify
    println!("\nVerification:");
    println!("a[0] = {}, b[0] = {}, c[0] = {}", a[0], b[0], result[0]);
    println!("a[10] = {}, b[10] = {}, c[10] = {}", a[10], b[10], result[10]);

    Ok(())
}
