//! 64-byte (cache-line / ZMM) aligned buffers and zero-allocation inference scratchpads.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// Heap buffer whose base pointer is guaranteed 64-byte aligned (one Zen 5 cache line / ZMM register).
pub struct AlignedBuf<T: Copy + Default> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

unsafe impl<T: Copy + Default + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Default + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy + Default> AlignedBuf<T> {
    pub fn zeroed(len: usize) -> Self {
        let cap = len.max(1);
        let elem_bytes = std::mem::size_of::<T>();
        let total_bytes = cap
            .checked_mul(elem_bytes)
            .expect("AlignedBuf size overflow");
        let align = 64.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(total_bytes, align).expect("invalid layout");
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw as *mut T).expect("allocation failed");
        Self { ptr, len, layout }
    }

    pub fn ensure_len(&mut self, needed: usize) {
        if needed > self.len {
            *self = Self::zeroed(needed);
        }
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy + Default> Deref for AlignedBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default> DerefMut for AlignedBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Default> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr() as *mut u8, self.layout) };
    }
}

/// Pre-allocated scratch buffers reused across every Conformer layer and request.
pub struct InferenceArena {
    /// Residual stream A & B: `[max_t, 1024]`
    pub x: AlignedBuf<f32>,
    pub y: AlignedBuf<f32>,
    /// LayerNorm output: `[max_t, 1024]`
    pub norm: AlignedBuf<f32>,
    /// Intermediate FFN / Conv hidden: `[max_t, 4096]`
    pub ff_hidden: AlignedBuf<f32>,
    pub ff_out: AlignedBuf<f32>,
    /// Q, K, V, Attention out: `[max_t, 1024]`
    pub q: AlignedBuf<f32>,
    pub k: AlignedBuf<f32>,
    pub v: AlignedBuf<f32>,
    pub attn_out: AlignedBuf<f32>,
    /// Quantized INT8 activations for VNNI GEMMs: `[max_t, 4096]`
    pub a_i8: AlignedBuf<i8>,
    pub a_scale: AlignedBuf<f32>,
    pub a_row_sum: AlignedBuf<f32>,
    /// Packed BF16 activations for `vdpbf16ps` GEMMs: `[max_t, 4096]`
    pub a_bf16: AlignedBuf<u16>,
    /// Subsampling scratch buffers (up to max_mel_frames).
    pub sub_a: AlignedBuf<f32>,
    pub sub_b: AlignedBuf<f32>,
    pub sub_col: AlignedBuf<f32>,
    pub sub_i8: AlignedBuf<i8>,
    pub sub_scale: AlignedBuf<f32>,
    pub sub_row_sum: AlignedBuf<f32>,
    /// Per-head scratch buffer for BF16 relative-position self-attention.
    pub attn_scratch: AlignedBuf<f32>,
    pub max_t: usize,
    pub max_mel_frames: usize,
}

impl InferenceArena {
    /// Allocates buffers sized for up to `max_mel_frames` (~60s = 6001 mel frames -> ~751 encoder frames).
    pub fn new(max_mel_frames: usize) -> Self {
        let max_t = ((max_mel_frames.saturating_sub(1)) / 8) + 2;
        let t_sub1 = max_mel_frames.div_ceil(2);
        let t_sub2_max = t_sub1 / 2 + 2;
        let sub_a_len = 256 * t_sub1 * 64;
        let sub_b_len = 256 * t_sub2_max * 32;
        let sub_conv_rows = t_sub2_max * 32;

        let max_t_pad16 = (max_t + 15) & !15;
        let max_scores_stride = max_t_pad16.max(64);
        let max_pos_stride = max_scores_stride + 32;
        let attn_per_head =
            max_t_pad16 * 64 + max_t * 128 + 6 * max_scores_stride + 6 * max_pos_stride;

        Self {
            x: AlignedBuf::zeroed(max_t * 1024),
            y: AlignedBuf::zeroed(max_t * 1024),
            norm: AlignedBuf::zeroed(max_t * 1024),
            ff_hidden: AlignedBuf::zeroed(max_t * 4096),
            ff_out: AlignedBuf::zeroed(max_t * 1024),
            q: AlignedBuf::zeroed(max_t * 1024),
            k: AlignedBuf::zeroed(max_t * 1024),
            v: AlignedBuf::zeroed(max_t * 1024),
            attn_out: AlignedBuf::zeroed(max_t * 1024),
            a_i8: AlignedBuf::zeroed(max_t * 4096),
            a_scale: AlignedBuf::zeroed(max_t + 64),
            a_row_sum: AlignedBuf::zeroed(max_t + 64),
            a_bf16: AlignedBuf::zeroed(max_t * 4096),
            sub_a: AlignedBuf::zeroed(sub_a_len),
            sub_b: AlignedBuf::zeroed(sub_b_len),
            sub_col: AlignedBuf::zeroed(max_t * 4096),
            sub_i8: AlignedBuf::zeroed(sub_conv_rows * 256),
            sub_scale: AlignedBuf::zeroed(sub_conv_rows + 64),
            sub_row_sum: AlignedBuf::zeroed(sub_conv_rows + 64),
            attn_scratch: AlignedBuf::zeroed(8 * attn_per_head),
            max_t,
            max_mel_frames,
        }
    }

    pub fn ensure_capacity(&mut self, mel_frames: usize) {
        if mel_frames > self.max_mel_frames {
            *self = Self::new(mel_frames + 512);
        }
    }
}
