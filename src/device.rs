//! The [`Device`] enum is the entire public face of the backend layer. There is
//! no public backend trait; backend implementations remain crate-internal.

use crate::error::Result;

/// Where a tensor's storage lives and where its kernels run.
///
/// CPU is the reference implementation: every other backend is validated
/// against it by the table-driven conformance suite, and a missing kernel
/// on another device is a loud [`Unsupported`](crate::Error::Unsupported)
/// error — never a silent host round-trip.
///
/// # Examples
///
/// ```
/// use rstorch::{DType, Device, Tensor};
///
/// let device = Device::Cpu;
/// let x = Tensor::zeros([2, 2], DType::F32, &device)?;
/// assert_eq!(x.device(), device);
/// # Ok::<(), rstorch::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Device {
    /// The CPU reference backend. Always available.
    Cpu,
    /// Apple Metal GPU, identified by device ordinal.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal(usize),
    /// NVIDIA CUDA GPU, identified by device ordinal.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    Cuda(usize),
    /// Portable WebGPU adapter, identified by an ordinal in the current
    /// process's sorted adapter set; it is not a stable device identity.
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    Wgpu(usize),
}

impl Device {
    /// The best device available at runtime.
    ///
    /// Returns the first device that can initialize in this order: Metal
    /// ordinal 0 on macOS when the `metal` feature is enabled, CUDA on Linux
    /// or Windows when the `cuda` feature is enabled, the highest-ranked
    /// eligible WGPU adapter when the `wgpu` feature is enabled, and finally
    /// [`Device::Cpu`]. Metal availability includes runtime shader
    /// compilation and command-queue creation; a Metal ordinal that fails
    /// either of those steps is skipped. WGPU adapter
    /// type and backend are driver-reported; automatic selection excludes
    /// adapters reported as `Cpu`, while other software classification is
    /// backend-dependent. WGPU ranking prefers a discrete GPU over an
    /// integrated one, then virtual, then other; ties break by backend,
    /// preferring DX12 or Metal over Vulkan over GL.
    ///
    /// Availability and performance are runtime properties; selecting a GPU
    /// does not promise that it is faster than CPU.
    pub fn best_available() -> Device {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::backend::metal::is_available(0) {
            return Device::Metal(0);
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if crate::backend::cuda::is_available(0) {
            return Device::Cuda(0);
        }
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(ordinal) = crate::backend::wgpu::best_adapter_ordinal() {
            return Device::Wgpu(ordinal);
        }
        Device::Cpu
    }

    /// Block until every operation already submitted on this device has
    /// completed.
    ///
    /// Kernel results are **device-ordered, not synchronous**: an op returns as
    /// soon as its work is queued, and a backend otherwise synchronizes only at
    /// a host boundary ([`Tensor::to_vec`](crate::Tensor::to_vec),
    /// [`to_scalar`](crate::Tensor::to_scalar), [`item`](crate::Tensor::item)).
    /// The exceptions are a call that finds no memory left, which waits for work
    /// in flight to free some, one that is too far ahead of the device (on CUDA and
    /// WGPU by 256 index checks that have not been read back, on Metal by as many
    /// command buffers as its queue holds or the bookkeeping for them), and a
    /// derivative that is on another device than the value it is of.
    /// A GPU backend can therefore be many dispatches behind the calls that
    /// appear to have produced its tensors — Metal and WGPU accumulate encoded
    /// work in one command buffer and submit it in batches. This is the explicit
    /// flush for the cases where the waiting *is* the point rather than a side
    /// effect of reading values back: timing a kernel, or forcing a deferred
    /// error to surface now.
    ///
    /// Per backend:
    ///
    /// - [`Cpu`](Device::Cpu): a **documented no-op** returning `Ok(())`. A CPU
    ///   kernel has finished by the time it returns, so nothing is ever queued.
    /// - Metal: commits the open command buffer and waits for every submitted
    ///   one.
    /// - CUDA: synchronizes the stream.
    /// - WGPU: submits the open batch and waits until the queue has drained.
    ///
    /// A device-wide synchronize does not discover pending lazy tensors because
    /// those expressions are owned by their tensor handles; call
    /// [`Tensor::realize`](crate::Tensor::realize) on each root when lazy
    /// execution is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Backend`](crate::Error::Backend) if the device cannot
    /// be reached or could not run the drained work, and
    /// [`Error::IndexOutOfBounds`](crate::Error::IndexOutOfBounds) for an index
    /// out of range that it came across, as explained below. Either is the first
    /// failure that no call has returned yet, wherever on the device it
    /// happened and whether or not its result still exists. It is returned here
    /// once, and any others found by then are regarded as reported with it. A
    /// lost device fails every call.
    ///
    /// Up to 1024 failures are kept for this, in order. If there were more, the
    /// next one reported after those is an [`Error::Backend`](crate::Error::Backend)
    /// that says so, even if each of their tensors has been read in the meantime.
    ///
    /// # Deferred failures
    ///
    /// The accelerators find an index out of range in an `index_select`,
    /// `gather`, embedding or `cross_entropy` while they run, so the call
    /// succeeds and the failure belongs to its result, on every one of them
    /// alike:
    ///
    /// - Every read of that tensor, and of any tensor computed from it, returns
    ///   the same error, as often as it is read: `to_vec`, `to_scalar`, `item`,
    ///   [`Tensor::realize`](crate::Tensor::realize), a `to_device` that moves
    ///   it, or saving it, which fails before the file is touched. A `to_device`
    ///   to where it already is reads nothing, and returns a tensor with the
    ///   same failure.
    /// - No other tensor on the device becomes invalid.
    ///
    /// On Metal and CUDA, a read that finds nothing wrong with its own tensor
    /// does what this method does as well: it returns the first failure on the
    /// device that no call has returned yet, once. The tensor is fine, and the
    /// next read of it says so. Any host read is therefore a fence for all the
    /// work before it, also for that of other threads. On WGPU only this method
    /// is.
    ///
    /// What is reported for the device is reported to whoever asks first. That
    /// can be another thread, or on Metal and CUDA even a `format!` of a healthy
    /// tensor, and leaves `Ok` for this method to return. Read or
    /// [realize](crate::Tensor::realize) a result to find out about that result.
    ///
    /// The CPU looks at the indices first and fails the call itself.
    ///
    /// # Training
    ///
    /// Before it changes anything, an optimizer step refuses a gradient, a
    /// parameter or a moment that is *known* to be invalid when it looks. It does
    /// not wait to find out, so a step on a bad batch usually comes too early and
    /// goes through, and a later one is refused. How much later depends on when
    /// the host learns of it. On Metal that is as the work completes, so it
    /// depends on how far ahead of the device the loop is. CUDA and WGPU keep it
    /// until something reads from the device, or until 256 index checks are
    /// waiting: a loop that reads nothing back and goes on to use indices is
    /// stopped after that many, and one that does neither is not stopped at all.
    ///
    /// Realizing the loss before the step keeps the step from happening, on every
    /// device, at the price of waiting for it. It does not undo what the forward
    /// pass did: the running statistics of a `BatchNorm2d` in training mode have
    /// been updated from the bad batch by then.
    ///
    /// To recover, restore the model with its buffers, and after a step that went
    /// through the optimizer as well (`load_state`, or a new one): momentum and
    /// Adam's moments came from the same gradient, and would pass the failure back
    /// to a restored model.
    ///
    /// # Examples
    ///
    /// ```
    /// use rstorch::{DType, Device, Tensor};
    ///
    /// let device = Device::best_available();
    /// let x = Tensor::zeros([256, 256], DType::F32, &device)?;
    /// let y = x.add(&x)?;
    /// // `y`'s kernel may still be queued; after this it has run.
    /// device.synchronize()?;
    /// assert_eq!(y.dims(), &[256, 256]);
    /// # Ok::<(), rstorch::Error>(())
    /// ```
    pub fn synchronize(&self) -> Result<()> {
        crate::backend::dispatch::backend(*self).synchronize()
    }

    /// Whether this is the CPU device.
    pub fn is_cpu(&self) -> bool {
        matches!(self, Device::Cpu)
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => f.write_str("cpu"),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Device::Metal(idx) => write!(f, "metal:{idx}"),
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            Device::Cuda(idx) => write!(f, "cuda:{idx}"),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Device::Wgpu(idx) => write!(f, "wgpu:{idx}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_available_exists() {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if crate::backend::metal::is_available(0) {
            assert_eq!(Device::best_available(), Device::Metal(0));
            return;
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        if crate::backend::cuda::is_available(0) {
            assert_eq!(Device::best_available(), Device::Cuda(0));
            return;
        }
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        if let Some(ordinal) = crate::backend::wgpu::best_adapter_ordinal() {
            assert_eq!(Device::best_available(), Device::Wgpu(ordinal));
            return;
        }
        assert_eq!(Device::best_available(), Device::Cpu);
    }

    #[test]
    fn display() {
        assert_eq!(Device::Cpu.to_string(), "cpu");
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        assert_eq!(Device::Cuda(3).to_string(), "cuda:3");
        #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
        assert_eq!(Device::Wgpu(3).to_string(), "wgpu:3");
    }
}
