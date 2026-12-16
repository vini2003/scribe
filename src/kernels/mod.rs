pub mod gemm_bf16;
pub mod gemm_f32;
pub mod gemm_vnni;
pub mod ops;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Epilogue {
    None,
    Bias,
    ResidualScale(u32), // bitcast f32 scale
    Swish,
}
