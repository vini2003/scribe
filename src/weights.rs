//! Zero-copy `mmap` reader for `ZENPKT01` pre-packed model weights.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    Bf16,
    Int8Vnni,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HyperParams {
    pub feat_in: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub preemph: f32,
    pub log_eps: f32,
    pub norm_eps: f32,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub n_layers: usize,
    pub conv_kernel: usize,
    pub max_rel: usize,
    pub pred_hidden: usize,
    pub joint_hidden: usize,
    pub vocab_size: usize,
    pub blank_id: usize,
    pub durations: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct ZenHeader {
    version: u32,
    precision: String,
    hyperparams: HyperParams,
    vocab: Vec<String>,
    tensors: Vec<TensorMeta>,
}

pub struct ZenWeights {
    _mmap: Mmap,
    base_ptr: *const u8,
    pub precision: Precision,
    pub hp: HyperParams,
    pub vocab: Vec<String>,
    tensors: HashMap<String, TensorMeta>,
}

unsafe impl Send for ZenWeights {}
unsafe impl Sync for ZenWeights {}

impl ZenWeights {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("failed to open model file {}", path_ref.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 16 || &mmap[0..8] != b"ZENPKT01" {
            bail!("invalid ZENPKT01 header in {}", path_ref.display());
        }
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        if 16 + hdr_len > mmap.len() {
            bail!("corrupt header length in {}", path_ref.display());
        }
        let hdr: ZenHeader = serde_json::from_slice(&mmap[16..16 + hdr_len])?;
        if hdr.version != 1 {
            bail!("unsupported ZENPKT01 version {}", hdr.version);
        }
        let precision = match hdr.precision.as_str() {
            "f32" => Precision::F32,
            "bf16" => Precision::Bf16,
            "int8" => Precision::Int8Vnni,
            other => bail!("unsupported precision {other}"),
        };
        let mut tensors = HashMap::with_capacity(hdr.tensors.len());
        for t in hdr.tensors {
            if t.offset + t.byte_len > mmap.len() {
                bail!("tensor {} out of bounds", t.name);
            }
            tensors.insert(t.name.clone(), t);
        }
        let base_ptr = mmap.as_ptr();
        Ok(Self {
            _mmap: mmap,
            base_ptr,
            precision,
            hp: hdr.hyperparams,
            vocab: hdr.vocab,
            tensors,
        })
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("missing tensor '{name}'"))
    }

    pub fn slice_f32(&self, name: &str) -> Result<&[f32]> {
        let m = self.meta(name)?;
        if m.dtype != "f32" && m.dtype != "f32_nr64" {
            bail!("tensor {name} has dtype {}, expected f32", m.dtype);
        }
        let ptr = unsafe { self.base_ptr.add(m.offset) };
        if !(ptr as usize).is_multiple_of(4) {
            bail!("tensor {name} is not 4-byte aligned");
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, m.byte_len / 4) })
    }

    pub fn slice_u16(&self, name: &str) -> Result<&[u16]> {
        let m = self.meta(name)?;
        if m.dtype != "bf16_k2" {
            bail!("tensor {name} has dtype {}, expected bf16_k2", m.dtype);
        }
        let ptr = unsafe { self.base_ptr.add(m.offset) };
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u16, m.byte_len / 2) })
    }

    pub fn slice_u8(&self, name: &str) -> Result<&[u8]> {
        let m = self.meta(name)?;
        if m.dtype != "u8_vnni_k4" {
            bail!("tensor {name} has dtype {}, expected u8_vnni_k4", m.dtype);
        }
        let ptr = unsafe { self.base_ptr.add(m.offset) };
        Ok(unsafe { std::slice::from_raw_parts(ptr, m.byte_len) })
    }

    /// Touches mapped pages sequentially to warm OS page cache at startup.
    pub fn prefault(&self) {
        let slice = &self._mmap[..];
        let mut acc = 0u64;
        for i in (0..slice.len()).step_by(4096) {
            acc = acc.wrapping_add(slice[i] as u64);
        }
        std::hint::black_box(acc);
    }
}
