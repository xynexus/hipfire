// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Weights that stay in the model file until something needs them.

use super::*;
use std::sync::OnceLock;

/// A linear or convolution weight of a native (UNet / CLIP / VAE) model.
///
/// The GPU paths upload it from the file at 16 bits ([`RocmWeightCache`]) and
/// never expand it on the host. Everything else — the CPU reference, the odd
/// host-side op — sees a [`CpuTensor`] through `Deref`, which decodes to f32 on
/// first use and keeps the result. On a UMA part that f32 copy comes out of
/// the same pool as GPU memory: 13.9 GB for a 6.9 GB SDXL checkpoint.
#[derive(Debug, Clone)]
pub struct LazyWeight {
    /// Shadows `CpuTensor::shape`, so shape checks do not trigger a decode.
    pub shape: Vec<usize>,
    source: Option<ResidentWeight>,
    decoded: OnceLock<CpuTensor>,
}

impl LazyWeight {
    pub(crate) fn from_hfq(hfq: &HfqFile, name: &str) -> DiffusionResult<Self> {
        // Calibration keys its observations on the decoded buffer's address.
        if quant_calib::calib_active() {
            return cpu_tensor_from_hfq(hfq, name).map(Into::into);
        }
        let source = ResidentWeight::from_hfq(hfq, name)?;
        // A bad payload must fail the load, not the first image. The 16-bit
        // formats have nothing to get wrong but their length; decode the rest
        // once and drop the result.
        let elements: usize = source.shape().iter().product();
        let half = matches!(
            source.quant_type(),
            QT_DIFFUSION_TENSOR_F16 | QT_DIFFUSION_TENSOR_BF16
        );
        if !half || source.byte_len() != elements * 2 {
            source.decode()?;
        }
        Ok(Self::from_source(source))
    }

    pub(crate) fn from_source(source: ResidentWeight) -> Self {
        Self {
            shape: source.shape().to_vec(),
            source: Some(source),
            decoded: OnceLock::new(),
        }
    }

    /// The file range to upload from, unless the host copy already exists.
    pub(crate) fn source(&self) -> Option<&ResidentWeight> {
        self.source
            .as_ref()
            .filter(|_| self.decoded.get().is_none())
    }

    /// View an `[out, in]` matrix as a 1x1 convolution `[out, in, 1, 1]`.
    pub(crate) fn into_pointwise(mut self) -> Self {
        if self.shape.len() == 2 {
            self.shape.extend([1, 1]);
            if let Some(tensor) = self.decoded.get_mut() {
                tensor.shape = self.shape.clone();
            }
        }
        self
    }

    /// Cache key: the tensor name, or the buffer's address for weights that
    /// never came from a file.
    pub(crate) fn key(&self) -> String {
        match &self.source {
            Some(source) => source.name().to_string(),
            None => format!("{:p}", self.data.as_ptr()),
        }
    }

    pub(crate) fn rows_cols(&self) -> DiffusionResult<(usize, usize)> {
        match self.shape.as_slice() {
            [rows, cols] => Ok((*rows, *cols)),
            other => Err(DiffusionError::InvalidMetadata(format!(
                "expected a 2D weight, got shape {other:?}"
            ))),
        }
    }

    /// Every element as f16 bits, without keeping an f32 copy.
    pub(crate) fn f16_bits(&self) -> DiffusionResult<Vec<u16>> {
        use rayon::prelude::*;
        let Some(source) = self.source() else {
            return Ok(self.data.par_iter().map(|&v| f32_to_f16_bits(v)).collect());
        };
        if source.quant_type() != QT_DIFFUSION_TENSOR_F16 {
            let tensor = source.decode()?;
            return Ok(tensor
                .data
                .par_iter()
                .map(|&v| f32_to_f16_bits(v))
                .collect());
        }
        let bytes = source.read_bytes()?;
        let mut bits = vec![0u16; bytes.len() / 2];
        bits.par_chunks_mut(1 << 16)
            .zip(bytes.par_chunks(2 << 16))
            .for_each(|(out, inp)| {
                for (o, b) in out.iter_mut().zip(inp.chunks_exact(2)) {
                    *o = u16::from_le_bytes([b[0], b[1]]);
                }
            });
        Ok(bits)
    }
}

impl From<CpuTensor> for LazyWeight {
    fn from(tensor: CpuTensor) -> Self {
        Self {
            shape: tensor.shape.clone(),
            source: None,
            decoded: OnceLock::from(tensor),
        }
    }
}

impl std::ops::Deref for LazyWeight {
    type Target = CpuTensor;

    fn deref(&self) -> &CpuTensor {
        self.decoded.get_or_init(|| {
            let source = self.source.as_ref().expect("a weight has a source or data");
            // `Deref` cannot return an error. The file was readable when the
            // model loaded, so this is the disk failing underneath us.
            let mut tensor = source
                .decode()
                .unwrap_or_else(|error| panic!("weight {:?}: {error}", source.name()));
            tensor.shape = self.shape.clone();
            tensor
        })
    }
}

impl PartialEq for LazyWeight {
    fn eq(&self, other: &Self) -> bool {
        match (&self.source, &other.source) {
            (Some(a), Some(b)) => a == b && self.shape == other.shape,
            _ => **self == **other,
        }
    }
}
