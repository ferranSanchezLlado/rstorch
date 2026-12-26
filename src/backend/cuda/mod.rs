//! NVIDIA CUDA backend, backed by the precompiled kernels in `kernels.ptx`.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DeviceRepr, DriverError,
    LaunchArgs, LaunchConfig, PushKernelArg, sys,
};
use cudarc::nvrtc::Ptx;

#[cfg(test)]
use crate::backend::faults::Fault;
use crate::backend::{
    ArgReduceOp, BackendOps, BinaryOp, CmpOp, Conv2dParams, ConvOp, FusedOp, ReduceOp, UnaryOp,
    View,
    conv_geometry::Conv2dGeometry,
    conv_product::ConvProduct,
    deferred::{Deferred, Publishing},
    validation::{self, MAX_PENDING_VALIDATIONS, merge_validations},
};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::{CpuStorage, Storage};

const PTX: &str = include_str!("kernels.ptx");
const THREADS: u32 = 256;
/// From this many elements on, several threads share a row of softmax or `LayerNorm`.
const PARALLEL_WIDTH: usize = 32;
/// Most steps of an in-order loop one launch runs for one output element. They wait
/// for each other on a single thread, or a single block, so this many take 0.05 to
/// 0.17 seconds on a GTX 1080. Windows resets a display driver that is busy for two.
/// A multiple of every block a matmul works on.
const LINE_SEGMENT: usize = 1 << 20;
/// Most steps of such loops one launch runs for all output elements together, unless
/// each takes only a few. They take a few hundredths of a second on a GTX 1080, and
/// up to 0.13 where every step misses the cache.
const LOOP_WORK: usize = 1 << 27;
/// The same for the `gemm` kernel, which shares what it reads: at most 0.06 seconds.
const GEMM_WORK: usize = 1 << 33;
/// Most steps over an image for one element of a convolution's weight gradient or of a
/// pooling. These take up to ten times as long as those of the other loops: at most 0.1
/// seconds together.
const WINDOW_SEGMENT: usize = 1 << 17;
/// Blocks a weight gradient is spread over. The weight alone may be a single block,
/// whose sum over every output position would then run on one GPU core, so the depth is
/// cut into partial products until there are about this many. It also bounds the
/// memory they take to 5 MiB.
const PARTIAL_BLOCKS: usize = 160;
/// Least depth of a partial product.
const PARTIAL_DEPTH: usize = 256;

type ContextResult = std::result::Result<Arc<Context>, String>;

struct Context {
    ordinal: usize,
    raw: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    functions: Mutex<HashMap<String, CudaFunction>>,
    ledger: Ledger,
    /// The block that the next bounds check reports to, and its slot there.
    statuses: Mutex<Option<(Arc<CudaSlice<u64>>, usize)>>,
    idle: Arc<Mutex<Idle>>,
    /// Shapes and strides that are on the device already.
    metadata: Mutex<HashMap<Vec<u64>, Metadata>>,
    /// Allocating memory.
    #[cfg(test)]
    allocation_fault: Fault,
    /// Kernels launched so far.
    #[cfg(test)]
    launches: AtomicUsize,
}

/// Memory of a tensor. Dropped, it goes to the [`Idle`] ones.
struct Buffer {
    /// Until it is dropped.
    slice: Option<CudaSlice<u8>>,
    idle: Arc<Mutex<Idle>>,
}

impl Deref for Buffer {
    type Target = CudaSlice<u8>;

    fn deref(&self) -> &CudaSlice<u8> {
        self.slice.as_ref().expect("only `drop` takes it")
    }
}

impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut CudaSlice<u8> {
        self.slice.as_mut().expect("only `drop` takes it")
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if let Some(slice) = self.slice.take() {
            lock_cache(&self.idle).put(slice);
        }
    }
}

// SAFETY: what the kernel gets is the slice.
unsafe impl<'a, 'b: 'a> PushKernelArg<&'b Buffer> for LaunchArgs<'a> {
    fn arg(&mut self, arg: &'b Buffer) -> &mut Self {
        self.arg(&**arg)
    }
}

// SAFETY: as above.
unsafe impl<'a, 'b: 'a> PushKernelArg<&'b mut Buffer> for LaunchArgs<'a> {
    fn arg(&mut self, arg: &'b mut Buffer) -> &mut Self {
        self.arg(&mut **arg)
    }
}

/// Buffers without an owner, by size. A program goes through the same sizes again
/// and again, and the driver takes half as long to allocate and free one as to launch
/// a kernel.
///
/// Work that was launched may still use them. That is no reason to wait: whatever the
/// next owner launches comes after it on the only stream of the device.
struct Idle {
    by_size: HashMap<usize, Vec<CudaSlice<u8>>>,
    bytes: usize,
    /// Most bytes to keep.
    limit: usize,
}

impl Idle {
    /// The size of buffer to allocate for `bytes`, so that similar ones are shared.
    fn class(bytes: usize) -> usize {
        let step = if bytes <= 1 << 20 { 256 } else { 4096 };
        bytes.checked_next_multiple_of(step).unwrap_or(bytes)
    }

    fn take(&mut self, class: usize) -> Option<CudaSlice<u8>> {
        let slice = self.by_size.get_mut(&class)?.pop()?;
        self.bytes -= class;
        Some(slice)
    }

    fn put(&mut self, slice: CudaSlice<u8>) {
        let bytes = slice.len();
        if self.bytes + bytes > self.limit {
            // The sizes of an earlier phase of the program would never leave.
            self.clear();
        }
        if bytes <= self.limit {
            self.bytes += bytes;
            self.by_size.entry(bytes).or_default().push(slice);
        }
    }

    fn clear(&mut self) {
        self.by_size.clear();
        self.bytes = 0;
    }
}

/// Dimensions, strides and the like, as a kernel argument.
///
/// Copying even a few bytes to the device takes longer than launching a kernel, and
/// a program goes through the same shapes again and again, so they stay there.
#[derive(Clone)]
struct Metadata(Arc<CudaSlice<u64>>);

// SAFETY: it is plain numbers in the order the kernels declare them.
unsafe impl DeviceRepr for ConvProduct {}

/// Most different [`Metadata`] kept, a few hundred bytes each. A program that comes
/// up with more starts over.
const MAX_METADATA: usize = 4096;

// SAFETY: the kernels only read it, through the pointer that a slice passes.
unsafe impl<'a, 'b: 'a> PushKernelArg<&'b Metadata> for LaunchArgs<'a> {
    fn arg(&mut self, arg: &'b Metadata) -> &mut Self {
        self.arg(arg.0.as_ref())
    }
}

/// Whether reading a tensor that is fine reports what else went wrong on the
/// device, as `Device::synchronize` does. Version 1 of the crate promises that, so
/// only another major version may turn it off.
const READS_REPORT_FOR_THE_DEVICE: bool = true;

type Validation = validation::Validation<Status>;
type Validations = validation::Validations<Status>;
type Ledger = validation::Ledger<Status>;

/// Where a bounds check reports the position of the first bad index, or
/// [`ALL_GOOD`]. Checks share a block, so that one copy reads many of them.
struct Status {
    block: Arc<CudaSlice<u64>>,
    slot: usize,
    /// What was checked, until the verdict is known: the index itself is only
    /// looked up if it is bad.
    indices: Mutex<Option<(Arc<Buffer>, Layout)>>,
}

const ALL_GOOD: u64 = u64::MAX;

/// Locks a cache even if a panic poisoned it: entries are added only once
/// complete, so what it holds is always usable.
fn lock_cache<T>(cache: &Mutex<T>) -> MutexGuard<'_, T> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Context {
    fn function(&self, name: &str) -> Result<CudaFunction> {
        #[cfg(test)]
        {
            self.launches.fetch_add(1, Ordering::Relaxed);
            crate::backend::conformance::coverage::note(|| name.to_owned());
        }
        let mut functions = lock_cache(&self.functions);
        if let Some(function) = functions.get(name) {
            return Ok(function.clone());
        }
        let function = self
            .module
            .load_function(name)
            .map_err(|error| backend_error("cuda_kernel", error))?;
        functions.insert(name.to_owned(), function.clone());
        Ok(function)
    }

    /// Run `allocate`, which all memory of the device comes from. If it fails, it is run
    /// once more after giving back everything that is only kept to be used again.
    fn allocating<T>(
        &self,
        allocate: impl Fn() -> std::result::Result<T, DriverError>,
    ) -> std::result::Result<T, DriverError> {
        let attempt = || {
            #[cfg(test)]
            if self.allocation_fault.strikes() {
                return Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY));
            }
            allocate()
        };
        attempt().or_else(|_| {
            // What was freed may be in pieces that are too small, or still in use.
            lock_cache(&self.idle).clear();
            self.stream.synchronize()?;
            if let Some(pool) = memory_pool(&self.raw) {
                // SAFETY: the pool belongs to the device for as long as the process runs.
                unsafe { sys::cuMemPoolTrimTo(pool, 0) }.result()?;
            }
            attempt()
        })
    }

    /// Wait for the stream to drain and settle every bounds check.
    fn wait(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|error| backend_error("synchronize", error))?;
        self.read_verdicts()
    }

    /// Read the outcome of every check that is still unknown. The copies are
    /// ordered after the kernels that write them.
    fn read_verdicts(&self) -> Result<()> {
        let mut blocks: Vec<(*const CudaSlice<u64>, Vec<u64>)> = Vec::new();
        for validation in self.ledger.unread() {
            let error = |error| backend_error(validation.op, error);
            let Status {
                block,
                slot,
                indices,
            } = &validation.status;
            let known = blocks.iter().find(|(at, _)| *at == Arc::as_ptr(block));
            let first_bad = if let Some((_, statuses)) = known {
                statuses[*slot]
            } else {
                let statuses = self.stream.clone_dtoh(block.as_ref()).map_err(error)?;
                let first_bad = statuses[*slot];
                blocks.push((Arc::as_ptr(block), statuses));
                first_bad
            };
            // Another reader that settles it at the same time finds the same.
            let mut indices = lock_cache(indices);
            let index = match indices.as_ref().filter(|_| first_bad != ALL_GOOD) {
                Some((buffer, layout)) => Some(
                    self.index_at(buffer, layout, first_bad as usize)
                        .map_err(error)?,
                ),
                None => None,
            };
            let _publishing = index.map(|_| Publishing::begin());
            let _ = validation.verdict.set(index);
            *indices = None;
        }
        self.ledger.settle();
        Ok(())
    }

    /// The element at the logical `position` of an I64 view.
    fn index_at(
        &self,
        buffer: &CudaSlice<u8>,
        layout: &Layout,
        position: usize,
    ) -> std::result::Result<i64, DriverError> {
        let mut rest = position;
        let mut at = layout.offset();
        for (&dim, &stride) in layout.dims().iter().zip(layout.strides()).rev() {
            at += rest % dim * stride;
            rest /= dim;
        }
        let bytes = self.stream.clone_dtoh(&buffer.slice(at * 8..at * 8 + 8))?;
        Ok(i64::from_ne_bytes(bytes.try_into().expect("eight bytes")))
    }

    /// A slot for one bounds check. None is used twice: a new block replaces one that
    /// is full, which goes away with the last check in it.
    fn next_status(&self) -> std::result::Result<(Arc<CudaSlice<u64>>, usize), DriverError> {
        let mut statuses = lock_cache(&self.statuses);
        let (block, slot) = match statuses.take() {
            Some((block, slot)) if slot < MAX_PENDING_VALIDATIONS => (block, slot),
            _ => {
                let good = [ALL_GOOD; MAX_PENDING_VALIDATIONS];
                let block = self.allocating(|| self.stream.clone_htod(&good))?;
                (Arc::new(block), 0)
            }
        };
        *statuses = Some((Arc::clone(&block), slot + 1));
        Ok((block, slot))
    }
}

pub(crate) struct CudaBackend {
    ordinal: usize,
}

#[derive(Clone)]
pub(crate) struct CudaStorage {
    buffer: Arc<Buffer>,
    dtype: DType,
    len: usize,
    context: Arc<Context>,
    validations: Validations,
}

impl CudaStorage {
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn device(&self) -> Device {
        Device::Cuda(self.context.ordinal)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Report what was found out by a read of this storage: the first bounds
    /// check behind it that failed, or else the first one of the device.
    fn check(&self) -> Result<()> {
        validation::report(&self.validations)?;
        if READS_REPORT_FOR_THE_DEVICE {
            return self.context.ledger.report_first();
        }
        Ok(())
    }

    /// This result of an indexing kernel, with the check of its own indices.
    fn checked_by(mut self, own: IndexCheck<'_>) -> CudaStorage {
        let IndexCheck {
            reserved,
            status,
            op,
            axis,
            bound,
        } = own;
        let own = Validation::new(status, op, axis, bound, &self.validations);
        reserved.watch(&own);
        self.validations = merge_validations(&[&self.validations, &Arc::new(vec![own])]);
        self
    }
}

/// A launched bounds check, on its way to the result it is about.
struct IndexCheck<'a> {
    reserved: validation::Slot<'a, Status>,
    status: Status,
    op: &'static str,
    axis: usize,
    bound: usize,
}

pub(crate) fn backend(ordinal: usize) -> &'static dyn BackendOps {
    static BACKENDS: OnceLock<Mutex<HashMap<usize, &'static CudaBackend>>> = OnceLock::new();
    *lock_cache(BACKENDS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| Box::leak(Box::new(CudaBackend { ordinal })))
}

pub(crate) fn is_available(ordinal: usize) -> bool {
    context(ordinal).is_ok()
}

fn context(ordinal: usize) -> Result<Arc<Context>> {
    static CONTEXTS: OnceLock<Mutex<HashMap<usize, ContextResult>>> = OnceLock::new();
    let result = lock_cache(CONTEXTS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| create_context(ordinal))
        .clone();
    result.map_err(|msg| Error::Backend {
        op: "cuda_device",
        msg,
    })
}

fn create_context(ordinal: usize) -> ContextResult {
    #[cfg(test)]
    let physical = crate::backend::faults::physical_ordinal(ordinal);
    #[cfg(not(test))]
    let physical = ordinal;
    let raw = std::panic::catch_unwind(|| CudaContext::new(physical))
        .map_err(|payload| {
            payload.downcast_ref::<&str>().map_or_else(
                || {
                    payload
                        .downcast_ref::<String>()
                        .cloned()
                        .unwrap_or_else(|| "CUDA driver initialization panicked".to_owned())
                },
                |message| (*message).to_owned(),
            )
        })?
        .map_err(|error| error.to_string())?;
    keep_memory(&raw).map_err(|error| error.to_string())?;
    let total = raw.total_mem().map_err(|error| error.to_string())?;
    let idle = Arc::new(Mutex::new(Idle {
        by_size: HashMap::new(),
        bytes: 0,
        limit: total / KEPT_MEMORY,
    }));
    let stream = raw.default_stream();
    let module = raw
        .load_module(Ptx::from_src(PTX))
        .map_err(|error| format!("failed to load kernels.ptx: {error}"))?;
    Ok(Arc::new(Context {
        ordinal,
        raw,
        stream,
        module,
        functions: Mutex::new(HashMap::new()),
        ledger: Ledger::default(),
        statuses: Mutex::default(),
        idle,
        metadata: Mutex::default(),
        #[cfg(test)]
        allocation_fault: Fault::default(),
        #[cfg(test)]
        launches: AtomicUsize::new(0),
    }))
}

fn backend_error(op: &'static str, error: impl std::fmt::Display) -> Error {
    Error::Backend {
        op,
        msg: error.to_string(),
    }
}

fn supported(op: &'static str, dtype: DType, device: Device) -> Result<()> {
    if matches!(dtype, DType::F16 | DType::F32 | DType::I64 | DType::Bool) {
        Ok(())
    } else {
        Err(Error::Unsupported { op, device, dtype })
    }
}

fn unsupported(op: &'static str, view: View<'_>) -> Error {
    Error::Unsupported {
        op,
        device: view.device(),
        dtype: view.dtype(),
    }
}

fn element_size(dtype: DType) -> usize {
    match dtype {
        DType::F16 | DType::BF16 => 2,
        DType::F32 => 4,
        DType::I64 | DType::F64 => 8,
        DType::Bool => 1,
    }
}

fn byte_len(op: &'static str, dtype: DType, len: usize) -> Result<usize> {
    len.max(1)
        .checked_mul(element_size(dtype))
        .ok_or_else(|| Error::InvalidArg {
            op,
            msg: format!("buffer byte length overflows usize for {len} {dtype} elements"),
        })
}

fn allocate_raw(context: &Context, dtype: DType, len: usize) -> Result<Buffer> {
    let class = Idle::class(byte_len("cuda_allocate", dtype, len)?);
    let known = lock_cache(&context.idle).take(class);
    let slice = match known {
        Some(slice) => slice,
        // SAFETY: every byte is initialized by a host copy or a kernel before it is read.
        None => context
            .allocating(|| unsafe { context.stream.alloc(class) })
            .map_err(|error| backend_error("cuda_allocate", error))?,
    };
    Ok(Buffer {
        slice: Some(slice),
        idle: Arc::clone(&context.idle),
    })
}

/// The part of a device's memory that stays with this process once it has used that
/// much, as a divisor. It limits both what the driver's pool holds on to and the
/// [`Idle`] buffers, and because the pool counts those as in use, about an eighth is
/// what stays in all.
///
/// The driver would otherwise give all of it back to the system whenever the host
/// waits for the device, and a training step that reads its loss got the same memory
/// again for 1.6 ms, or 17 if the buffers were large.
const KEPT_MEMORY: usize = 8;

/// The pool that `CudaStream::alloc` takes its memory from, if the device has any.
fn memory_pool(raw: &CudaContext) -> Option<sys::CUmemoryPool> {
    if !raw.has_async_alloc() {
        return None;
    }
    let mut pool = std::ptr::null_mut();
    // SAFETY: the pointer is valid for the write, and the device exists.
    unsafe { sys::cuDeviceGetDefaultMemPool(&raw mut pool, raw.cu_device()) }
        .result()
        .ok()?;
    Some(pool)
}

fn keep_memory(raw: &CudaContext) -> std::result::Result<(), DriverError> {
    let Some(pool) = memory_pool(raw) else {
        return Ok(());
    };
    let mut bytes = (raw.total_mem()? / KEPT_MEMORY) as u64;
    let attribute = sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
    // SAFETY: this attribute is read from a `u64`.
    unsafe { sys::cuMemPoolSetAttribute(pool, attribute, (&raw mut bytes).cast()) }.result()
}

/// The storage of a result computed from `inputs`, in operand order.
fn finish(
    context: &Arc<Context>,
    inputs: &[View<'_>],
    dtype: DType,
    len: usize,
    buffer: Buffer,
) -> Result<CudaStorage> {
    Ok(CudaStorage {
        buffer: Arc::new(buffer),
        dtype,
        len,
        context: Arc::clone(context),
        validations: checks_behind(inputs),
    })
}

/// The checks a result of `inputs` depends on.
fn checks_behind(inputs: &[View<'_>]) -> Validations {
    let sources: Vec<&Validations> = inputs
        .iter()
        .filter_map(|view| match view.storage() {
            Storage::Cuda(storage) => Some(&storage.validations),
            _ => None,
        })
        .collect();
    merge_validations(&sources)
}

/// `ordinal` is the CUDA device the caller is running on, and is what a
/// non-CUDA view is reported against: `view.device()` describes the storage
/// that is *present*, so using it on both sides of the mismatch would print
/// "expected cpu, got cpu" and never name the backend actually asked for.
fn storage<'a>(op: &'static str, ordinal: usize, view: View<'a>) -> Result<&'a CudaStorage> {
    match view.storage() {
        Storage::Cuda(storage) => Ok(storage),
        other => Err(Error::device_mismatch(
            op,
            Device::Cuda(ordinal),
            other.device(),
        )),
    }
}

fn check_context(op: &'static str, context: &Arc<Context>, views: &[View<'_>]) -> Result<()> {
    for &view in views {
        let value = storage(op, context.ordinal, view)?;
        if !Arc::ptr_eq(context, &value.context) {
            return Err(Error::DeviceMismatch {
                op,
                expected: Device::Cuda(context.ordinal),
                got: value.device(),
            });
        }
    }
    Ok(())
}

fn same_dtype(op: &'static str, views: &[View<'_>]) -> Result<DType> {
    let Some(first) = views.first() else {
        return Err(Error::InvalidArg {
            op,
            msg: "missing input".to_owned(),
        });
    };
    for view in &views[1..] {
        if view.dtype() != first.dtype() {
            return Err(Error::DTypeMismatch {
                op,
                expected: first.dtype(),
                got: view.dtype(),
            });
        }
        if view.device() != first.device() {
            return Err(Error::DeviceMismatch {
                op,
                expected: first.device(),
                got: view.device(),
            });
        }
    }
    supported(op, first.dtype(), first.device())?;
    Ok(first.dtype())
}

fn suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::I64 => "i64",
        DType::Bool => "bool",
        DType::BF16 | DType::F64 => unreachable!("unsupported CUDA dtype"),
    }
}

fn typed_name(base: &str, dtype: DType) -> String {
    format!("{base}_{}", suffix(dtype))
}

fn launch_config(op: &'static str, len: usize) -> Result<LaunchConfig> {
    let blocks = len.div_ceil(THREADS as usize);
    let blocks = u32::try_from(blocks)
        .ok()
        .filter(|&value| value <= i32::MAX as u32)
        .ok_or_else(|| Error::InvalidArg {
            op,
            msg: format!("CUDA grid requires {blocks} blocks, exceeding the grid-x limit"),
        })?;
    Ok(LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// How to launch the `parallel` kernels for `rows` of `width` elements, and how many
/// threads share a row: a warp or, for a long one, a block.
fn row_parallel_config(op: &'static str, rows: usize, width: usize) -> Result<(LaunchConfig, u32)> {
    const WARP: u32 = 32;
    let (blocks, lanes) = if width <= THREADS as usize {
        (rows.div_ceil((THREADS / WARP) as usize), WARP)
    } else {
        (rows, THREADS)
    };
    let config = launch_config(op, blocks.saturating_mul(THREADS as usize))?;
    Ok((config, lanes))
}

macro_rules! launch_configured {
    ($context:expr, $name:expr, $config:expr; $($arg:expr),+ $(,)?) => {{
        let function = $context.function(&$name)?;
        let mut launch = $context.stream.launch_builder(&function);
        $(launch.arg($arg);)+
        // SAFETY: each call site follows the corresponding `kernels.cu` ABI exactly,
        // and all buffers and metadata remain alive until cudarc's events complete.
        unsafe { launch.launch($config) }.map_err(|error| backend_error("cuda_launch", error))?;
        Ok::<(), Error>(())
    }};
}

macro_rules! launch {
    ($context:expr, $name:expr, $len:expr; $($arg:expr),+ $(,)?) => {{
        let len = $len;
        if len != 0 {
            launch_configured!($context, $name, launch_config("cuda_launch", len)?;
                $($arg),+
            )?;
        }
        Ok::<(), Error>(())
    }};
}

struct DeviceLayout {
    dims: Metadata,
    strides: Metadata,
    rank: u32,
    offset: u64,
}

fn upload_u64(context: &Context, values: impl IntoIterator<Item = u64>) -> Result<Metadata> {
    let mut values: Vec<u64> = values.into_iter().collect();
    if values.is_empty() {
        values.push(0);
    }
    let mut known = lock_cache(&context.metadata);
    if let Some(metadata) = known.get(&values) {
        return Ok(metadata.clone());
    }
    let slice = context
        .allocating(|| context.stream.clone_htod(&values))
        .map_err(|error| backend_error("cuda_metadata", error))?;
    if known.len() == MAX_METADATA {
        // What launches still use is freed behind them, in stream order.
        known.clear();
    }
    let metadata = Metadata(Arc::new(slice));
    known.insert(values, metadata.clone());
    Ok(metadata)
}

fn device_layout(context: &Context, layout: &Layout) -> Result<DeviceLayout> {
    Ok(DeviceLayout {
        dims: upload_u64(context, layout.dims().iter().map(|&value| value as u64))?,
        strides: upload_u64(context, layout.strides().iter().map(|&value| value as u64))?,
        rank: layout.rank() as u32,
        offset: layout.offset() as u64,
    })
}

/// Most axes the elementwise kernels take, once those are merged that can be.
const MAX_AXES: usize = 6;

/// The shape of an elementwise operation, as the kernels declare it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Axes {
    rank: u32,
    dims: [u32; MAX_AXES],
}

/// Where an operand of it lies.
#[repr(C)]
#[derive(Clone, Copy)]
struct Operand {
    offset: u64,
    strides: [u64; MAX_AXES],
}

// SAFETY: they are plain numbers in the order the kernels declare them.
unsafe impl DeviceRepr for Axes {}
unsafe impl DeviceRepr for Operand {}

/// How to walk through operands of the same shape together: with as few axes as
/// possible, or `None` if that is still more than the kernels take.
fn axes<const N: usize>(layouts: [&Layout; N]) -> Option<(Axes, [Operand; N])> {
    let mut dims: Vec<usize> = Vec::new();
    let mut strides: Vec<[usize; N]> = Vec::new();
    for (axis, &dim) in layouts[0].dims().iter().enumerate() {
        let step = layouts.map(|layout| layout.strides()[axis]);
        if dim == 1 {
            continue;
        }
        match (dims.last_mut(), strides.last_mut()) {
            // The axis before this one steps over all of it, in every operand.
            (Some(outer), Some(before))
                if before.iter().zip(&step).all(|(&b, &s)| b == s * dim) =>
            {
                *outer *= dim;
                *before = step;
            }
            _ => {
                dims.push(dim);
                strides.push(step);
            }
        }
    }
    // Several axes are taken apart in 32 bits, and a single one not at all.
    let rank = dims.len().max(1);
    let len = dims.iter().product::<usize>();
    if rank > MAX_AXES || (rank > 1 && len > u32::MAX as usize) {
        return None;
    }
    let axes = Axes {
        rank: rank as u32,
        dims: std::array::from_fn(|axis| dims.get(axis).map_or(1, |&dim| dim as u32)),
    };
    let operands = std::array::from_fn(|operand| Operand {
        offset: layouts[operand].offset() as u64,
        strides: std::array::from_fn(|axis| strides.get(axis).map_or(0, |s| s[operand] as u64)),
    });
    Some((axes, operands))
}

fn direct_contiguous(layout: &Layout) -> bool {
    layout.offset() == 0 && layout.is_contiguous()
}

/// Whether `x` and `indices` have the same extent on every axis strictly
/// between the first and `axis`. Then a flat row number in one is the same row
/// in the other, however many leading rows either has.
fn same_inner_rows(x: View<'_>, indices: View<'_>, axis: usize) -> bool {
    let x = &x.layout().dims()[..axis];
    let indices = &indices.layout().dims()[..axis];
    x.iter().skip(1).eq(indices.iter().skip(1))
}

fn checked_product(op: &'static str, values: impl IntoIterator<Item = usize>) -> Result<usize> {
    values.into_iter().try_fold(1usize, |product, value| {
        product.checked_mul(value).ok_or_else(|| Error::InvalidArg {
            op,
            msg: "output element count overflows usize".to_owned(),
        })
    })
}

fn reduced_len(layout: &Layout, axis: usize) -> usize {
    layout
        .dims()
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, value)| value)
        .product()
}

fn check_axis(op: &'static str, view: View<'_>, axis: usize) -> Result<()> {
    if axis < view.layout().rank() {
        Ok(())
    } else {
        Err(Error::InvalidAxis {
            op,
            axis: axis as isize,
            rank: view.layout().rank(),
        })
    }
}

/// PTX op codes. The matches carry no `_` arm on purpose: a new
/// [`BinaryOp`]/[`UnaryOp`] variant must fail to compile here rather than
/// silently pick up another op's code.
fn op_code_binary(op: BinaryOp) -> u32 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Maximum => 4,
        BinaryOp::Minimum => 5,
        BinaryOp::Pow => 6,
    }
}

fn op_code_unary(op: UnaryOp) -> u32 {
    match op {
        UnaryOp::Relu => 0,
        UnaryOp::Gelu => 1,
        UnaryOp::Exp => 2,
        UnaryOp::Ln => 3,
        UnaryOp::Sqrt => 4,
        UnaryOp::Tanh => 5,
        UnaryOp::Sigmoid => 6,
        UnaryOp::Neg => 7,
        UnaryOp::Abs => 8,
        UnaryOp::Sign => 9,
        UnaryOp::Recip => 10,
        UnaryOp::Floor => 11,
        UnaryOp::Ceil => 12,
        UnaryOp::Round => 13,
        UnaryOp::Erf => 14,
        UnaryOp::Expm1 => 15,
        UnaryOp::Log1p => 16,
        UnaryOp::Sin => 17,
        UnaryOp::Cos => 18,
        UnaryOp::Softplus => unreachable!("declined before dispatch"),
    }
}

fn op_code_cmp(op: CmpOp) -> u32 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

/// Copy one view onto another of the same shape. The kernel writes through a shared
/// reference, like the launch itself: the stream keeps the order.
fn copy(
    context: &Context,
    dtype: DType,
    (src, from): (&Buffer, &Layout),
    (dst, to): (&Buffer, &Layout),
) -> Result<()> {
    let len = from.num_elements();
    let Some((axes, [from, to])) = axes([from, to]) else {
        // More axes than the kernels take: one after another along the first.
        for index in 0..from.dims()[0] {
            let part = |layout: &Layout| {
                let part = layout.narrow(0, index, 1)?;
                let (dims, strides) = (part.dims()[1..].to_vec(), part.strides()[1..].into());
                Layout::from_parts(dims.into(), strides, part.offset())
            };
            copy(context, dtype, (src, &part(from)?), (dst, &part(to)?))?;
        }
        return Ok(());
    };
    let len64 = len as u64;
    launch!(context, typed_name("copy", dtype), len; src, dst, &len64, &axes, &from, &to)
}

/// Launch the bounds check of `indices` against an axis of `bound` elements. Its
/// verdict is read when a result that depends on it is.
fn validate_indices<'a>(
    context: &'a Arc<Context>,
    op: &'static str,
    indices: View<'_>,
    axis: usize,
    bound: usize,
) -> Result<IndexCheck<'a>> {
    let reserved = loop {
        match context.ledger.reserve() {
            Some(reserved) => break reserved,
            None => context.read_verdicts()?,
        }
    };
    let input = storage(op, context.ordinal, indices)?;
    let layout = device_layout(context, indices.layout())?;
    let len = indices.layout().num_elements();
    let (block, slot) = context
        .next_status()
        .map_err(|error| backend_error(op, error))?;
    let (len64, bound64, slot64) = (len as u64, bound as u64, slot as u64);
    launch!(context, "validate_indices", len;
        input.buffer.as_ref(), block.as_ref(), &layout.dims, &layout.strides,
        &layout.rank, &layout.offset, &len64, &bound64, &slot64
    )?;
    let checked = (Arc::clone(&input.buffer), indices.layout().clone());
    let status = Status {
        block,
        slot,
        indices: Mutex::new(Some(checked)),
    };
    Ok(IndexCheck {
        reserved,
        status,
        op,
        axis,
        bound,
    })
}

/// The dtype in which values that take several launches to add up are kept.
fn accumulation(dtype: DType) -> DType {
    if dtype == DType::F16 {
        DType::F32
    } else {
        dtype
    }
}

/// What a kernel of this backend returned.
fn into_cuda(storage: Storage) -> CudaStorage {
    let Storage::Cuda(storage) = storage else {
        unreachable!("a CUDA kernel returned another device's storage")
    };
    storage
}

/// How a loop of `rows` by `columns` steps for each of `len` elements is spread over
/// launches.
struct Steps {
    len: usize,
    rows: usize,
    /// Elements in a launch.
    part: usize,
    /// Rows of steps in a launch.
    segment: usize,
}

impl Steps {
    fn new(len: usize, rows: usize, columns: usize, work: usize, steps: usize) -> Steps {
        let segment = (steps / columns.max(1)).clamp(1, rows.max(1));
        let part = (work / (segment * columns).max(1)).max(1);
        Steps {
            len,
            rows,
            part,
            segment,
        }
    }

    /// Calls `launch` with how many elements, the first of them, the range of rows, and
    /// whether to go on from the rows before.
    fn launches(
        &self,
        mut launch: impl FnMut(u64, u64, [u64; 2], u32) -> Result<()>,
    ) -> Result<()> {
        for start in (0..self.len).step_by(self.part) {
            let count = self.part.min(self.len - start) as u64;
            for first in (0..self.rows.max(1)).step_by(self.segment) {
                let rows = [first, self.rows.min(first + self.segment)].map(|row| row as u64);
                launch(count, start as u64, rows, u32::from(first != 0))?;
            }
        }
        Ok(())
    }
}

/// How many steps of a loop one launch runs for each of `outputs` elements, if it may
/// run `work` in all. A multiple of the 16 that a tile of the matmul is deep.
fn line_segment(work: usize, outputs: usize) -> usize {
    (work / outputs.max(1) / 16 * 16).clamp(16, LINE_SEGMENT)
}

/// One pass of a sort, as the kernels declare it.
#[repr(C)]
#[derive(Clone, Copy)]
struct SortParams {
    offset: u64,
    stride: u64,
    axis_len: u32,
    out_stride: u32,
    rank: u32,
    axis: u32,
    width: u32,
    descending: u32,
}

// SAFETY: they are plain numbers in the order the kernels declare them.
unsafe impl DeviceRepr for SortParams {}

/// Whether a reduction visits its elements one after the other. The others are done
/// as partial sums by a block per line, from 64 elements on.
///
/// A product always is: regrouped factors can overflow in one part and underflow
/// in another, turning a finite answer into `inf * 0`.
fn runs_in_order(op: ReduceOp, dtype: DType) -> bool {
    op == ReduceOp::Prod || !matches!(dtype, DType::F16 | DType::F32)
}

/// A piece of an operand, with the layout to read it through.
struct Part {
    storage: Storage,
    layout: Layout,
}

impl Part {
    fn of(view: View<'_>) -> Part {
        Part {
            storage: view.storage().clone(),
            layout: view.layout().clone(),
        }
    }

    fn view(&self) -> View<'_> {
        View::new(&self.storage, &self.layout)
    }
}

struct MatmulPlan {
    batch: Vec<u64>,
    lhs_batch: Vec<u64>,
    rhs_batch: Vec<u64>,
    params: [u64; 9],
    batches: usize,
    len: usize,
}

fn matmul_plan(lhs: &Layout, rhs: &Layout) -> Result<MatmulPlan> {
    if lhs.rank() < 2 || rhs.rank() < 2 {
        return Err(Error::InvalidArg {
            op: "matmul",
            msg: "operands must be rank >= 2".to_owned(),
        });
    }
    let (lr, rr) = (lhs.rank(), rhs.rank());
    let (m, k, rk, n) = (
        lhs.dims()[lr - 2],
        lhs.dims()[lr - 1],
        rhs.dims()[rr - 2],
        rhs.dims()[rr - 1],
    );
    if k != rk {
        return Err(Error::ShapeMismatch {
            op: "matmul",
            lhs: lhs.shape().clone(),
            rhs: rhs.shape().clone(),
        });
    }
    let lb = &lhs.dims()[..lr - 2];
    let rb = &rhs.dims()[..rr - 2];
    let rank = lb.len().max(rb.len());
    let mut batch = vec![0; rank];
    let mut lhs_batch = vec![0; rank];
    let mut rhs_batch = vec![0; rank];
    for axis in 0..rank {
        let li = (axis + lb.len()).checked_sub(rank);
        let ri = (axis + rb.len()).checked_sub(rank);
        let ld = li.map_or(1, |index| lb[index]);
        let rd = ri.map_or(1, |index| rb[index]);
        let dim = if ld == rd {
            ld
        } else if ld == 1 {
            rd
        } else if rd == 1 {
            ld
        } else {
            return Err(Error::ShapeMismatch {
                op: "matmul",
                lhs: lhs.shape().clone(),
                rhs: rhs.shape().clone(),
            });
        };
        batch[axis] = dim as u64;
        lhs_batch[axis] = li
            .filter(|&index| lb[index] != 1)
            .map_or(0, |index| lhs.strides()[index] as u64);
        rhs_batch[axis] = ri
            .filter(|&index| rb[index] != 1)
            .map_or(0, |index| rhs.strides()[index] as u64);
    }
    let batches = checked_product("matmul", batch.iter().map(|&value| value as usize))?;
    let len = batches
        .checked_mul(m)
        .and_then(|value| value.checked_mul(n))
        .ok_or_else(|| Error::InvalidArg {
            op: "matmul",
            msg: "output element count overflows usize".to_owned(),
        })?;
    Ok(MatmulPlan {
        batch,
        lhs_batch,
        rhs_batch,
        params: [
            m as u64,
            k as u64,
            n as u64,
            lhs.offset() as u64,
            rhs.offset() as u64,
            lhs.strides()[lr - 2] as u64,
            lhs.strides()[lr - 1] as u64,
            rhs.strides()[rr - 2] as u64,
            rhs.strides()[rr - 1] as u64,
        ],
        batches,
        len,
    })
}

/// The threads across a block of the `gemm` kernels, and down one. A thread computes 8
/// by 8 outputs. Blocks of 64 by 128 outputs, or 64 by 64 of a narrow product, were the
/// fastest or close to it for nearly every shape on a GTX 1080. Of products with up to
/// 32 rows they compute half for nothing, which costs time once there are enough blocks
/// to fill the GPU; with fewer, the threads are needed to read the operands.
fn gemm_block(m: u64, n: u64, layers: u64) -> (u64, u64) {
    let short = m <= 32 && layers.saturating_mul(n.div_ceil(128)) >= 32;
    (if n > 64 { 16 } else { 8 }, if short { 4 } else { 8 })
}

/// The grid of the `gemm` kernels for `layers` products of `m` by `n`, or `None` if it
/// is too large.
fn gemm_config(m: u64, n: u64, layers: u64) -> Option<LaunchConfig> {
    const MAX_GRID: [u64; 3] = [i32::MAX as u64, 65_535, 65_535];

    let (x, y) = gemm_block(m, n, layers);
    let grid = [n.div_ceil(8 * x), m.div_ceil(8 * y), layers];
    if grid
        .iter()
        .zip(MAX_GRID)
        .any(|(&size, max)| size == 0 || size > max)
    {
        return None;
    }
    Some(LaunchConfig {
        grid_dim: (grid[0] as u32, grid[1] as u32, grid[2] as u32),
        block_dim: (x as u32, y as u32, 1),
        shared_mem_bytes: 0,
    })
}

/// How to launch the `gemm` kernel, or `None` if the product takes the loops, which
/// compute an output element per thread. That never depends on how deep one part of it
/// is. Both give the same bits. `gemm` forces the kernel, or the loops, where either can
/// compute the product, instead of picking the faster one.
fn matmul_config(dtype: DType, plan: &MatmulPlan, gemm: Option<bool>) -> Option<LaunchConfig> {
    let [m, _, n, ..] = plan.params;
    // The kernel finds its way within an operand in 32 bits.
    let k = plan.params[1].min(LINE_SEGMENT as u64);
    let strides = [(m, 5), (k, 6), (k, 7), (n, 8)].map(|(size, at)| size * plan.params[at]);
    let span = (strides[0] + strides[1]).max(strides[2] + strides[3]);
    if dtype == DType::I64 || m.max(n).max(span) > i32::MAX as u64 {
        return None;
    }
    // A block takes as long for one output as for all of its 2048 or more. On a GTX
    // 1080 the loops were up to 29x faster for products of up to 64 elements, and up to
    // 3x for up to 2^14 elements in all if their threads read `rhs` along its rows.
    let small = m * n <= 64 || (plan.params[8] == 1 && plan.len <= 1 << 14);
    if !gemm.unwrap_or(!small) {
        return None;
    }
    gemm_config(m, n, plan.batches as u64)
}

fn conv_params(geometry: &Conv2dGeometry, params: &Conv2dParams) -> [u64; 15] {
    let [n, ci, h, w] = geometry.input_dims();
    let [co, _, kh, kw] = geometry.weight_dims();
    let [_, _, oh, ow] = geometry.output_dims();
    [
        n,
        ci,
        h,
        w,
        co,
        kh,
        kw,
        oh,
        ow,
        params.stride.0,
        params.stride.1,
        params.padding.0,
        params.padding.1,
        params.dilation.0,
        params.dilation.1,
    ]
    .map(|value| value as u64)
}

impl CudaBackend {
    fn context(&self) -> Result<Arc<Context>> {
        context(self.ordinal)
    }

    /// The storages of operands of the same shape, and how to walk through them. Those
    /// with too many axes for the kernels are copied first.
    fn elementwise<const N: usize, T>(
        &self,
        op: &'static str,
        views: [View<'_>; N],
        launch: impl FnOnce([&Buffer; N], &Axes, &[Operand; N], usize) -> Result<T>,
    ) -> Result<T> {
        check_context(op, &self.context()?, &views)?;
        let mut parts = views.map(Part::of);
        if axes(views.map(|view| view.layout())).is_none() {
            for part in &mut parts {
                part.storage = self.copy_strided(part.view())?;
                part.layout = Layout::contiguous(part.layout.dims())?;
            }
        }
        let (axes, operands) =
            axes(parts.each_ref().map(|part| &part.layout)).expect("dense operands have one axis");
        let buffers = parts.each_ref().map(|part| match &part.storage {
            Storage::Cuda(storage) => storage.buffer.as_ref(),
            _ => unreachable!("the context was checked"),
        });
        launch(buffers, &axes, &operands, views[0].layout().num_elements())
    }

    fn binary_kernel(
        &self,
        base: &'static str,
        lhs: View<'_>,
        rhs: View<'_>,
        output_dtype: DType,
        code: u32,
    ) -> Result<Storage> {
        let dtype = same_dtype(base, &[lhs, rhs])?;
        let context = self.context()?;
        self.elementwise(base, [lhs, rhs], |[a, b], axes, [av, bv], len| {
            let mut output = allocate_raw(&context, output_dtype, len)?;
            let len64 = len as u64;
            launch!(&context, typed_name(base, dtype), len;
                a, b, &mut output, &len64, &code, axes, av, bv
            )?;
            let output = finish(&context, &[lhs, rhs], output_dtype, len, output)?;
            Ok(Storage::Cuda(output))
        })
    }

    /// One launch of a reduction into `output`, or, if `resume` is set, going on from
    /// what that holds.
    fn reduce_into(
        &self,
        op: ReduceOp,
        x: View<'_>,
        axis: usize,
        output: &mut Buffer,
        resume: bool,
    ) -> Result<()> {
        let context = self.context()?;
        check_context("reduce", &context, &[x])?;
        let input = storage("reduce", self.ordinal, x)?;
        let layout = device_layout(&context, x.layout())?;
        let len = reduced_len(x.layout(), axis);
        let (len64, axis32) = (len as u64, axis as u32);
        let code: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Max => 2,
            ReduceOp::Min => 3,
            ReduceOp::Prod => 4,
        };
        if !runs_in_order(op, x.dtype()) && x.layout().dims()[axis] >= 64 && len != 0 {
            let kernel = typed_name("reduce_parallel", x.dtype());
            let (config, lanes) = row_parallel_config("cuda_launch", len, x.layout().dims()[axis])?;
            launch_configured!(&context, kernel, config;
                input.buffer.as_ref(), output, &layout.dims, &layout.strides,
                &layout.rank, &layout.offset, &len64, &axis32, &code, &lanes
            )
        } else {
            let resume = u32::from(resume);
            launch!(&context, typed_name("reduce", x.dtype()), len;
                input.buffer.as_ref(), output, &layout.dims, &layout.strides,
                &layout.rank, &layout.offset, &len64, &axis32, &code, &resume
            )
        }
    }

    /// A reduction that [`runs_in_order`], along an axis too long for one launch:
    /// every `segment` elements get their own, which goes on from the last one's
    /// result. The elements keep their order, so the result has the bits a single
    /// launch would give.
    fn long_reduce(
        &self,
        op: ReduceOp,
        x: View<'_>,
        axis: usize,
        segment: usize,
    ) -> Result<Storage> {
        let context = self.context()?;
        let count = x.layout().dims()[axis];
        let len = reduced_len(x.layout(), axis);
        let dtype = accumulation(x.dtype());
        let mut output = allocate_raw(&context, dtype, len)?;
        // Only the whole sum can be divided.
        let step = if op == ReduceOp::Mean {
            ReduceOp::Sum
        } else {
            op
        };
        for start in (0..count).step_by(segment) {
            let layout = x.layout().narrow(axis, start, segment.min(count - start))?;
            let part = self.widened(View::new(x.storage(), &layout))?;
            self.reduce_into(step, part.view(), axis, &mut output, start != 0)?;
        }
        let result = finish(&context, &[x], dtype, len, output)?;
        let result = Storage::Cuda(self.narrowed(result, x.dtype())?);
        if op == ReduceOp::Mean {
            let dense = Layout::contiguous([len])?;
            return self.binary_scalar(BinaryOp::Div, View::new(&result, &dense), count as f64);
        }
        Ok(result)
    }

    /// `argmax` or `argmin`, with a launch for every `segment` positions. Each goes
    /// on from the best position of those before.
    fn arg_reduce_by(
        &self,
        op: ArgReduceOp,
        x: View<'_>,
        axis: usize,
        segment: usize,
    ) -> Result<Storage> {
        let context = self.context()?;
        check_context("arg_reduce", &context, &[x])?;
        let input = storage("arg_reduce", self.ordinal, x)?;
        let layout = device_layout(&context, x.layout())?;
        let len = reduced_len(x.layout(), axis);
        let count = x.layout().dims()[axis];
        let mut output = allocate_raw(&context, DType::I64, len)?;
        let (len64, axis32) = (len as u64, axis as u32);
        let code = u32::from(matches!(op, ArgReduceOp::ArgMin));
        for start in (0..count).step_by(segment) {
            let (start64, end64) = (start as u64, count.min(start + segment) as u64);
            launch!(&context, typed_name("arg_reduce", x.dtype()), len;
                input.buffer.as_ref(), &mut output, &layout.dims, &layout.strides,
                &layout.rank, &layout.offset, &len64, &axis32, &code, &start64, &end64
            )?;
        }
        Ok(Storage::Cuda(finish(
            &context,
            &[x],
            DType::I64,
            len,
            output,
        )?))
    }

    /// One launch of a matrix product into `output`, or, if `resume` is set, added on
    /// to what that holds.
    fn matmul_into(
        &self,
        lhs: View<'_>,
        rhs: View<'_>,
        output: &mut Buffer,
        resume: bool,
        gemm: Option<bool>,
    ) -> Result<()> {
        let dtype = lhs.dtype();
        let plan = matmul_plan(lhs.layout(), rhs.layout())?;
        let context = self.context()?;
        check_context("matmul", &context, &[lhs, rhs])?;
        let a = storage("matmul", self.ordinal, lhs)?;
        let b = storage("matmul", self.ordinal, rhs)?;
        let bd = upload_u64(&context, plan.batch.iter().copied())?;
        let lbs = upload_u64(&context, plan.lhs_batch.iter().copied())?;
        let rbs = upload_u64(&context, plan.rhs_batch.iter().copied())?;
        let p = upload_u64(&context, plan.params)?;
        let rank = plan.batch.len() as u32;
        let (len64, resume) = (plan.len as u64, u32::from(resume));
        if let Some(config) = matmul_config(dtype, &plan, gemm) {
            launch_configured!(&context, typed_name("gemm", dtype), config;
                a.buffer.as_ref(), b.buffer.as_ref(), output,
                &bd, &lbs, &rbs, &rank, &p, &resume
            )
        } else {
            launch!(&context, typed_name("matmul", dtype), plan.len;
                a.buffer.as_ref(), b.buffer.as_ref(), output,
                &bd, &lbs, &rbs, &rank, &p, &len64, &resume
            )
        }
    }

    /// A matrix product too deep for one launch: every `segment` columns of `lhs` and
    /// rows of `rhs` get their own, which adds on to the sums so far. The segment is a
    /// multiple of 16, so the kernels see the tiles they would in a single launch, and
    /// the result has its bits.
    fn long_matmul(
        &self,
        lhs: View<'_>,
        rhs: View<'_>,
        segment: usize,
        gemm: Option<bool>,
    ) -> Result<Storage> {
        debug_assert_eq!(segment % 16, 0);
        let context = self.context()?;
        let dtype = accumulation(lhs.dtype());
        let len = matmul_plan(lhs.layout(), rhs.layout())?.len;
        let mut output = allocate_raw(&context, dtype, len)?;
        let (left, right) = (lhs.layout().rank() - 1, rhs.layout().rank() - 2);
        let depth = lhs.layout().dims()[left];
        for start in (0..depth).step_by(segment) {
            let part = |x: View<'_>, axis| {
                let layout = x.layout().narrow(axis, start, segment.min(depth - start))?;
                self.widened(View::new(x.storage(), &layout))
            };
            let (a, b) = (part(lhs, left)?, part(rhs, right)?);
            self.matmul_into(a.view(), b.view(), &mut output, start != 0, gemm)?;
        }
        let result = finish(&context, &[lhs, rhs], dtype, len, output)?;
        Ok(Storage::Cuda(self.narrowed(result, lhs.dtype())?))
    }

    /// `gemm` is that of [`matmul_config`].
    fn matmul_with(&self, lhs: View<'_>, rhs: View<'_>, gemm: Option<bool>) -> Result<Storage> {
        let dtype = same_dtype("matmul", &[lhs, rhs])?;
        if dtype == DType::Bool {
            return Err(unsupported("matmul", lhs));
        }
        let plan = matmul_plan(lhs.layout(), rhs.layout())?;
        let segment = match matmul_config(dtype, &plan, gemm) {
            // A block computes all of its outputs, whether or not the product has them.
            Some(LaunchConfig {
                grid_dim: (columns, rows, layers),
                block_dim: (x, y, _),
                ..
            }) => {
                let blocks = [columns, rows, layers, 64 * x * y].map(|size| size as usize);
                line_segment(GEMM_WORK, blocks.iter().product())
            }
            None => line_segment(LOOP_WORK, plan.len),
        };
        if plan.params[1] as usize > segment {
            return self.long_matmul(lhs, rhs, segment, gemm);
        }
        let context = self.context()?;
        let mut output = allocate_raw(&context, dtype, plan.len)?;
        self.matmul_into(lhs, rhs, &mut output, false, gemm)?;
        Ok(Storage::Cuda(finish(
            &context,
            &[lhs, rhs],
            dtype,
            plan.len,
            output,
        )?))
    }

    /// `product` forces a convolution onto the `conv_gemm` kernels or off them, where
    /// either can compute it, instead of picking the faster one. One launch of those
    /// computes `work` multiply-adds at most.
    fn conv_with(
        &self,
        op: ConvOp,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        product: Option<bool>,
        work: usize,
    ) -> Result<Storage> {
        let Some(input) = inputs.first() else {
            return Err(Error::InvalidArg {
                op: "conv",
                msg: "missing input".to_owned(),
            });
        };
        let dtype = same_dtype("conv", inputs)?;
        if dtype == DType::Bool {
            return Err(unsupported("conv", *input));
        }
        let context = self.context()?;
        check_context("conv", &context, inputs)?;
        if !matches!(
            op,
            ConvOp::Conv2d | ConvOp::Conv2dInputGrad | ConvOp::Conv2dWeightGrad
        ) {
            return self.pool_by(op, inputs, params, LOOP_WORK, WINDOW_SEGMENT);
        }
        let plan = conv_plan(op, inputs, params)?;
        let [_, ci, _, _] = plan.geometry.input_dims();
        let [co, _, kh, kw] = plan.geometry.weight_dims();
        let [_, _, _, ow] = plan.geometry.output_dims();
        let empty = inputs.iter().any(|view| view.layout().num_elements() == 0);
        let wanted = || product.unwrap_or_else(|| product_pays_off(op, &plan.geometry, params));
        let factors = match (op, plan.second) {
            _ if empty || dtype == DType::I64 || !wanted() => None,
            (ConvOp::Conv2d | ConvOp::Conv2dInputGrad, Some(weight)) => Some((weight, plan.first)),
            (ConvOp::Conv2dWeightGrad, Some(input)) => Some((plan.first, input)),
            _ => None,
        };
        let product = match factors {
            Some((lhs, rhs)) => self.conv_product(op, lhs, rhs, &plan.geometry, params, work)?,
            None => None,
        };
        // The product also multiplies by the zeros around the image, and so turns a
        // non-finite factor into NaN where the definition skips it. Any element that is
        // NaN is therefore computed again, from its own terms alone.
        let whole = op != ConvOp::Conv2dInputGrad && params.padding == (0, 0);
        let mut product = match product {
            Some(mut product) if whole => {
                product.validations = checks_behind(inputs);
                return Ok(Storage::Cuda(product));
            }
            product => product,
        };
        if op == ConvOp::Conv2dWeightGrad {
            let taps = (LOOP_WORK / plan.len.max(1)).min(WINDOW_SEGMENT);
            let segment = (taps / ow.max(1)).max(1);
            return self.conv_weight_grad(inputs, params, segment, product);
        }
        // What one element of the output looks at.
        let channels = if op == ConvOp::Conv2d { ci } else { co };
        let part = (LOOP_WORK / (channels * kh * kw).max(1)).max(1);
        self.conv_by(op, inputs, params, part, product.take())
    }

    /// A pooling or its gradient. A launch looks at `work` positions at most, and at
    /// `segment` for any one element, or a row of the window if that is more.
    fn pool_by(
        &self,
        op: ConvOp,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        work: usize,
        segment: usize,
    ) -> Result<Storage> {
        let context = self.context()?;
        let plan = conv_plan(op, inputs, params)?;
        let p = conv_params(&plan.geometry, params);
        let [_, _, kh, kw] = plan.geometry.weight_dims();
        let [_, _, oh, ow] = plan.geometry.output_dims();
        let strides = |view: View<'_>| {
            upload_u64(&context, view.layout().strides().iter().map(|&v| v as u64))
        };
        let average = u32::from(matches!(op, ConvOp::AvgPool2d | ConvOp::AvgPool2dBackward));

        // Which element of the image won each window.
        let winners = match (op, plan.second) {
            (ConvOp::MaxPool2dBackward, Some(image)) => {
                let x = storage("conv", self.ordinal, image)?;
                let (xs, xo) = (strides(image)?, image.layout().offset() as u64);
                let len = plan.first.layout().num_elements();
                let mut winners = allocate_raw(&context, DType::I64, len)?;
                let name = typed_name("pool_argmax", image.dtype());
                Steps::new(len, kh, kw, work, segment).launches(|count, start, rows, resume| {
                    launch!(&context, name, count as usize;
                        x.buffer.as_ref(), &mut winners, &xs, &xo,
                        &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9],
                        &p[10], &p[11], &p[12], &p[13], &p[14],
                        &count, &start, &rows[0], &rows[1], &resume
                    )
                })?;
                Some(winners)
            }
            _ => None,
        };

        let steps = if plan.second.is_some() {
            // The windows over one element.
            let rows = kh.div_ceil(params.stride.0).min(oh);
            let columns = kw.div_ceil(params.stride.1).min(ow);
            Steps::new(plan.len, rows, columns, work, segment)
        } else {
            Steps::new(plan.len, kh, kw, work, segment)
        };
        // One launch rounds the F16 sum itself.
        let first = if steps.rows > steps.segment {
            self.widened(plan.first)?
        } else {
            Part::of(plan.first)
        };
        let dtype = first.storage.dtype();
        let a = storage("conv", self.ordinal, first.view())?;
        let (as_, ao) = (strides(first.view())?, first.layout.offset() as u64);
        let name = typed_name(plan.kernel, dtype);
        let mut output = allocate_raw(&context, dtype, plan.len)?;
        steps.launches(|count, start, rows, resume| {
            if plan.second.is_some() {
                // Average pooling does not look at the winners.
                let winners = winners.as_ref().unwrap_or(a.buffer.as_ref());
                launch!(&context, name, count as usize;
                    a.buffer.as_ref(), winners, &mut output, &as_, &ao,
                    &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9],
                    &p[10], &p[11], &p[12], &p[13], &p[14],
                    &count, &start, &average, &rows[0], &rows[1], &resume
                )
            } else {
                launch!(&context, name, count as usize;
                    a.buffer.as_ref(), &mut output, &as_, &ao,
                    &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9],
                    &p[10], &p[11], &p[12], &p[13], &p[14],
                    &count, &start, &average, &rows[0], &rows[1], &resume
                )
            }
        })?;
        let output = finish(&context, inputs, dtype, plan.len, output)?;
        Ok(Storage::Cuda(self.narrowed(output, plan.first.dtype())?))
    }

    /// A convolution or one of its gradients as a [`ConvProduct`], or `None` if the
    /// kernels cannot address it. `lhs` and `rhs` are the factors named there.
    fn conv_product(
        &self,
        op: ConvOp,
        lhs: View<'_>,
        rhs: View<'_>,
        geometry: &Conv2dGeometry,
        params: &Conv2dParams,
        work: usize,
    ) -> Result<Option<CudaStorage>> {
        // The kernels step through the last two axes of `lhs` as one.
        let (dims, strides) = (lhs.layout().dims(), lhs.layout().strides());
        if (dims[3] != 1 && strides[3] != 1) || (dims[2] != 1 && strides[2] != dims[3]) {
            let (packed, dense) = (self.copy_strided(lhs)?, Layout::contiguous(dims)?);
            let lhs = View::new(&packed, &dense);
            return self.conv_product(op, lhs, rhs, geometry, params, work);
        }
        let Some(mut plan) = ConvProduct::new(op, geometry, params, lhs.layout(), rhs.layout())
        else {
            return Ok(None);
        };
        let (m, n) = (u64::from(plan.m), u64::from(plan.n));
        let mut layers = geometry.batch;
        if op == ConvOp::Conv2dWeightGrad {
            let Some(config) = gemm_config(m, n, 1) else {
                return Ok(None);
            };
            let tiles = config.grid_dim.0 as usize * config.grid_dim.1 as usize;
            let parts = (PARTIAL_BLOCKS / tiles).min(plan.k as usize / PARTIAL_DEPTH);
            // At most what one launch may compute, however few blocks there are.
            let most = line_segment(work, 1) as u32;
            plan.split = plan
                .k
                .div_ceil(parts.max(1) as u32)
                .next_multiple_of(16)
                .min(most);
            layers = plan.k.div_ceil(plan.split) as usize;
        }
        let Some(config) = gemm_config(m, n, layers as u64) else {
            return Ok(None);
        };
        let context = self.context()?;
        let a = storage("conv", self.ordinal, lhs)?;
        let b = storage("conv", self.ordinal, rhs)?;
        let dtype = lhs.dtype();
        // Partial sums stay in F32, so that F16 is rounded once.
        let summed = layers > 1 && op == ConvOp::Conv2dWeightGrad;
        let (kernel, accumulated) = if summed && dtype == DType::F16 {
            ("conv_gemm_f16_to_f32".to_owned(), DType::F32)
        } else {
            (typed_name("conv_gemm", dtype), dtype)
        };
        let len = plan.m as usize * plan.n as usize;
        let total = checked_product("conv", [layers, len])?;
        let mut output = allocate_raw(&context, accumulated, total)?;
        // A launch takes as many layers as it may, or else a part of one.
        let (columns, rows, layers) = config.grid_dim;
        let (x, y, _) = config.block_dim;
        let depth = if plan.split == 0 { plan.k } else { plan.split };
        let block = (64 * x * y) as usize * depth as usize;
        let column = block.saturating_mul(rows as usize);
        let wide = (work / column).clamp(1, columns as usize);
        let deep = (work / column.saturating_mul(columns as usize)).max(1);
        for layer in (0..layers).step_by(deep) {
            for first in (0..columns).step_by(wide) {
                let part = LaunchConfig {
                    grid_dim: (
                        (columns - first).min(wide as u32),
                        rows,
                        (layers - layer).min(deep as u32),
                    ),
                    ..config
                };
                launch_configured!(&context, kernel, part;
                    a.buffer.as_ref(), b.buffer.as_ref(), &mut output, &plan, &layer, &first
                )?;
            }
        }
        let output = finish(&context, &[], accumulated, total, output)?;
        if !summed {
            return Ok(Some(output));
        }
        let partials = Layout::contiguous([layers as usize, len])?;
        let sum = self.reduce(
            ReduceOp::Sum,
            View::new(&Storage::Cuda(output), &partials),
            0,
        )?;
        self.narrowed(into_cuda(sum), dtype).map(Some)
    }

    /// A convolution or its input gradient, with a launch for every `part` elements of
    /// the output. Given the `product` for it, only the elements
    /// that are NaN there are computed.
    fn conv_by(
        &self,
        op: ConvOp,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        part: usize,
        product: Option<CudaStorage>,
    ) -> Result<Storage> {
        let context = self.context()?;
        check_context("conv", &context, inputs)?;
        let ConvPlan {
            geometry,
            kernel,
            len,
            first,
            second,
        } = conv_plan(op, inputs, params)?;
        let dtype = first.dtype();
        let name = typed_name(kernel, dtype);
        let a = storage("conv", self.ordinal, first)?;
        let as_ = upload_u64(&context, first.layout().strides().iter().map(|&v| v as u64))?;
        let ao = first.layout().offset() as u64;
        let second = second.expect("a convolution has two operands");
        let b = storage("conv", self.ordinal, second)?;
        let bs = upload_u64(
            &context,
            second.layout().strides().iter().map(|&v| v as u64),
        )?;
        let bo = second.layout().offset() as u64;
        let p = conv_params(&geometry, params);
        let repair = u32::from(product.is_some());
        let mut output = match product {
            Some(product) => product,
            None => finish(
                &context,
                &[],
                dtype,
                len,
                allocate_raw(&context, dtype, len)?,
            )?,
        };
        output.validations = checks_behind(inputs);
        let target = output.buffer.as_ref();
        for start in (0..len).step_by(part) {
            let count = part.min(len - start);
            let (count64, start) = (count as u64, start as u64);
            launch!(&context, name, count;
                a.buffer.as_ref(), b.buffer.as_ref(), target, &as_, &ao, &bs, &bo,
                &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9],
                &p[10], &p[11], &p[12], &p[13], &p[14], &count64, &start, &repair
            )?;
        }
        Ok(Storage::Cuda(output))
    }

    /// The gradient of a convolution's weight. Every element of it is a sum over all
    /// output images, so a launch adds up `segment` rows of them. Given the `product`
    /// for it, only the elements that are NaN there are computed.
    fn conv_weight_grad(
        &self,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        segment: usize,
        product: Option<CudaStorage>,
    ) -> Result<Storage> {
        let plan = conv_plan(ConvOp::Conv2dWeightGrad, inputs, params)?;
        let context = self.context()?;
        check_context("conv", &context, inputs)?;
        let [n, _, oh, _] = plan.geometry.output_dims();
        let (rows, len) = (n * oh, plan.len);
        let [grad, x] = [Some(plan.first), plan.second].map(|view| {
            let view = view.expect("a weight gradient has two operands");
            // One launch rounds the F16 sum itself.
            if rows > segment {
                self.widened(view)
            } else {
                Ok(Part::of(view))
            }
        });
        let (grad, x) = (grad?, x?);
        let dtype = grad.storage.dtype();
        // Its own buffer, because an element is not NaN any more after the first part.
        let repair = u32::from(product.is_some());
        let product = match product {
            Some(product) if product.dtype != dtype => {
                let dense = Layout::contiguous([len])?;
                Some(into_cuda(
                    self.cast(View::new(&Storage::Cuda(product), &dense), dtype)?,
                ))
            }
            product => product,
        };
        let a = storage("conv", self.ordinal, grad.view())?;
        let b = storage("conv", self.ordinal, x.view())?;
        let strides =
            |part: &Part| upload_u64(&context, part.layout.strides().iter().map(|&v| v as u64));
        let (gs, xs) = (strides(&grad)?, strides(&x)?);
        let (go, xo) = (grad.layout.offset() as u64, x.layout.offset() as u64);
        let p = conv_params(&plan.geometry, params);
        let len64 = len as u64;
        let known = product
            .as_ref()
            .map_or(a.buffer.as_ref(), |known| known.buffer.as_ref());
        let mut output = allocate_raw(&context, dtype, len)?;
        // Without rows it is still a launch, which writes zeros.
        for start in (0..rows.max(1)).step_by(segment) {
            let resume = u32::from(start != 0);
            let (first, last) = (start as u64, rows.min(start + segment) as u64);
            launch!(&context, typed_name("conv_weight_grad", dtype), len;
                a.buffer.as_ref(), b.buffer.as_ref(), &mut output, &gs, &go, &xs, &xo,
                &p[0], &p[1], &p[2], &p[3], &p[4], &p[5], &p[6], &p[7], &p[8], &p[9],
                &p[10], &p[11], &p[12], &p[13], &p[14], &len64, &first, &last, &resume,
                known, &repair
            )?;
        }
        let sum = finish(&context, inputs, dtype, len, output)?;
        Ok(Storage::Cuda(self.narrowed(sum, plan.first.dtype())?))
    }

    /// `x`, in the dtype its sums are kept in from one launch to the next. They are
    /// rounded once, by [`narrowed`](Self::narrowed).
    fn widened(&self, x: View<'_>) -> Result<Part> {
        if x.dtype() == accumulation(x.dtype()) {
            return Ok(Part::of(x));
        }
        Ok(Part {
            storage: self.cast(x, accumulation(x.dtype()))?,
            layout: Layout::contiguous(x.layout().dims())?,
        })
    }

    /// The dense `x`, rounded to `dtype` if that is not what it was summed up in.
    fn narrowed(&self, x: CudaStorage, dtype: DType) -> Result<CudaStorage> {
        if x.dtype == dtype {
            return Ok(x);
        }
        let dense = Layout::contiguous([x.len])?;
        self.cast(View::new(&Storage::Cuda(x), &dense), dtype)
            .map(into_cuda)
    }

    /// A dense copy of `x` to add to, in the dtype to do that in.
    fn accumulator(&self, x: View<'_>) -> Result<CudaStorage> {
        // Casting to the same dtype copies.
        self.cast(x, accumulation(x.dtype())).map(into_cuda)
    }

    /// The operands from their first element on, one after another: as they are if
    /// they lie like that, and otherwise copied.
    fn dense_inputs(&self, inputs: &[View<'_>]) -> Result<Vec<Storage>> {
        let dense = |&view: &View<'_>| {
            if direct_contiguous(view.layout()) {
                Ok(view.storage().clone())
            } else {
                self.copy_strided(view)
            }
        };
        inputs.iter().map(dense).collect()
    }

    fn fused_layer_norm(&self, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        if inputs.len() == 4 {
            if !scalars.is_empty() {
                return Err(Error::InvalidArg {
                    op: "fused_layer_norm_backward_input",
                    msg: "backward accepts no scalars".to_owned(),
                });
            }
            let [grad, xhat, inv, weight] = inputs else {
                unreachable!()
            };
            if !matches!(grad.dtype(), DType::F16 | DType::F32) {
                return Err(unsupported("fused_layer_norm_backward_input", *grad));
            }
            if weight.dtype() != grad.dtype() {
                return Err(Error::DTypeMismatch {
                    op: "fused_layer_norm_backward_input",
                    expected: grad.dtype(),
                    got: weight.dtype(),
                });
            }
            for stat in [xhat, inv] {
                if stat.dtype() != DType::F32 {
                    return Err(Error::DTypeMismatch {
                        op: "fused_layer_norm_backward_input",
                        expected: DType::F32,
                        got: stat.dtype(),
                    });
                }
            }
            let width = *grad
                .layout()
                .dims()
                .last()
                .ok_or_else(|| Error::InvalidArg {
                    op: "fused_layer_norm_backward_input",
                    msg: "requires rank >= 1".to_owned(),
                })?;
            if width == 0 {
                return Err(Error::InvalidArg {
                    op: "fused_layer_norm_backward_input",
                    msg: "last-axis width must be non-zero".to_owned(),
                });
            }
            let rank = grad.layout().rank();
            if xhat.layout().shape() != grad.layout().shape()
                || inv.layout().rank() != rank
                || inv.layout().dims()[..rank - 1] != grad.layout().dims()[..rank - 1]
                || inv.layout().dims()[rank - 1] != 1
                || weight.layout().rank() != 1
                || weight.layout().dims()[0] != width
            {
                return Err(Error::ShapeMismatch {
                    op: "fused_layer_norm_backward_input",
                    lhs: grad.layout().shape().clone(),
                    rhs: xhat.layout().shape().clone(),
                });
            }
            let rows = grad.layout().num_elements() / width;
            let context = self.context()?;
            check_context("fused_layer_norm_backward_input", &context, inputs)?;
            let g = storage("fused_layer_norm_backward_input", self.ordinal, *grad)?;
            let h = storage("fused_layer_norm_backward_input", self.ordinal, *xhat)?;
            let i = storage("fused_layer_norm_backward_input", self.ordinal, *inv)?;
            let w = storage("fused_layer_norm_backward_input", self.ordinal, *weight)?;
            let gl = device_layout(&context, grad.layout())?;
            let hl = device_layout(&context, xhat.layout())?;
            let il = device_layout(&context, inv.layout())?;
            let ws = upload_u64(
                &context,
                weight.layout().strides().iter().map(|&v| v as u64),
            )?;
            let wo = weight.layout().offset() as u64;
            let rows64 = rows as u64;
            let width64 = width as u64;
            let mut output = allocate_raw(&context, grad.dtype(), grad.layout().num_elements())?;
            let parallel = width >= PARALLEL_WIDTH;
            let kernel = typed_name(
                if parallel {
                    "layer_norm_backward_parallel"
                } else {
                    "layer_norm_backward"
                },
                grad.dtype(),
            );
            if parallel && rows != 0 {
                let (config, lanes) = row_parallel_config("cuda_launch", rows, width)?;
                launch_configured!(&context, kernel, config;
                    g.buffer.as_ref(), h.buffer.as_ref(), i.buffer.as_ref(), w.buffer.as_ref(),
                    &mut output, &gl.dims, &gl.strides, &gl.rank, &gl.offset,
                    &hl.dims, &hl.strides, &hl.rank, &hl.offset,
                    &il.dims, &il.strides, &il.rank, &il.offset, &ws, &wo, &rows64, &width64, &lanes
                )?;
            } else {
                launch!(&context, kernel, rows;
                    g.buffer.as_ref(), h.buffer.as_ref(), i.buffer.as_ref(), w.buffer.as_ref(),
                    &mut output, &gl.dims, &gl.strides, &gl.rank, &gl.offset,
                    &hl.dims, &hl.strides, &hl.rank, &hl.offset,
                    &il.dims, &il.strides, &il.rank, &il.offset, &ws, &wo, &rows64, &width64
                )?;
            }
            return Ok(vec![Storage::Cuda(finish(
                &context,
                inputs,
                grad.dtype(),
                grad.layout().num_elements(),
                output,
            )?)]);
        }
        if inputs.len() != 3 || !(scalars.len() == 1 || scalars.len() == 2) {
            return Err(Error::InvalidArg {
                op: "fused_layer_norm",
                msg: "expected three inputs and one or two scalars".to_owned(),
            });
        }
        let [x, weight, bias] = inputs else {
            unreachable!()
        };
        let dtype = same_dtype("fused_layer_norm", inputs)?;
        if !matches!(dtype, DType::F16 | DType::F32) {
            return Err(unsupported("fused_layer_norm", *x));
        }
        let width = *x.layout().dims().last().ok_or_else(|| Error::InvalidArg {
            op: "fused_layer_norm",
            msg: "requires rank >= 1".to_owned(),
        })?;
        if width == 0 {
            return Err(Error::InvalidArg {
                op: "fused_layer_norm",
                msg: "last-axis width must be non-zero".to_owned(),
            });
        }
        for affine in [weight, bias] {
            if affine.layout().rank() != 1 || affine.layout().dims()[0] != width {
                return Err(Error::ShapeMismatch {
                    op: "fused_layer_norm",
                    lhs: x.layout().shape().clone(),
                    rhs: affine.layout().shape().clone(),
                });
            }
        }
        let eps64 = scalars[0];
        if !(eps64.is_finite() && eps64 > 0.0) {
            return Err(Error::InvalidArg {
                op: "fused_layer_norm",
                msg: format!("eps must be finite and positive, got {eps64}"),
            });
        }
        let save = match scalars.get(1) {
            None => false,
            Some(&1.0) => true,
            Some(value) => {
                return Err(Error::InvalidArg {
                    op: "fused_layer_norm",
                    msg: format!("save_stats must be encoded as 1, got {value}"),
                });
            }
        };
        let rows = x.layout().num_elements() / width;
        let context = self.context()?;
        check_context("fused_layer_norm", &context, inputs)?;
        let xv = storage("fused_layer_norm", self.ordinal, *x)?;
        let wv = storage("fused_layer_norm", self.ordinal, *weight)?;
        let bv = storage("fused_layer_norm", self.ordinal, *bias)?;
        let xl = device_layout(&context, x.layout())?;
        let ws = upload_u64(
            &context,
            weight.layout().strides().iter().map(|&v| v as u64),
        )?;
        let bs = upload_u64(&context, bias.layout().strides().iter().map(|&v| v as u64))?;
        let wo = weight.layout().offset() as u64;
        let bo = bias.layout().offset() as u64;
        let rows64 = rows as u64;
        let width64 = width as u64;
        let eps = eps64 as f32;
        let save32 = u32::from(save);
        let len = x.layout().num_elements();
        let mut output = allocate_raw(&context, dtype, len)?;
        let mut xhat = allocate_raw(&context, DType::F32, if save { len } else { 1 })?;
        let mut invout = allocate_raw(&context, DType::F32, if save { rows } else { 1 })?;
        let parallel = width >= PARALLEL_WIDTH;
        let kernel = typed_name(
            if parallel {
                "layer_norm_parallel"
            } else {
                "layer_norm"
            },
            dtype,
        );
        if parallel && rows != 0 {
            let (config, lanes) = row_parallel_config("cuda_launch", rows, width)?;
            launch_configured!(&context, kernel, config;
                xv.buffer.as_ref(), wv.buffer.as_ref(), bv.buffer.as_ref(), &mut output,
                &mut xhat, &mut invout, &xl.dims, &xl.strides, &xl.rank, &xl.offset,
                &ws, &wo, &bs, &bo, &rows64, &width64, &eps, &save32, &lanes
            )?;
        } else {
            launch!(&context, kernel, rows;
                xv.buffer.as_ref(), wv.buffer.as_ref(), bv.buffer.as_ref(), &mut output,
                &mut xhat, &mut invout, &xl.dims, &xl.strides, &xl.rank, &xl.offset,
                &ws, &wo, &bs, &bo, &rows64, &width64, &eps, &save32
            )?;
        }
        let mut values = vec![Storage::Cuda(finish(&context, inputs, dtype, len, output)?)];
        if save {
            values.push(Storage::Cuda(finish(
                &context,
                inputs,
                DType::F32,
                len,
                xhat,
            )?));
            values.push(Storage::Cuda(finish(
                &context,
                inputs,
                DType::F32,
                rows,
                invout,
            )?));
        }
        Ok(values)
    }

    fn fused_sgd(&self, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        if !(inputs.len() == 2 || inputs.len() == 3) || scalars.len() != 3 {
            return Err(Error::InvalidArg {
                op: "fused_sgd_step",
                msg: "expected two or three inputs and three scalars".to_owned(),
            });
        }
        let dtype = same_dtype("fused_sgd_step", &inputs[..2])?;
        if !matches!(dtype, DType::F16 | DType::F32) {
            return Err(unsupported("fused_sgd_step", inputs[0]));
        }
        validate_optimizer("fused_sgd_step", inputs, 2)?;
        crate::optim::validate::sgd_scalars(
            "fused_sgd_step",
            scalars[0],
            scalars[1],
            scalars[2],
            dtype,
        )?;
        let use_momentum = scalars[1] as f32 != 0.0;
        if inputs.len() == 3 && !use_momentum {
            return Err(Error::InvalidArg {
                op: "fused_sgd_step",
                msg: "a velocity input requires non-zero momentum".to_owned(),
            });
        }
        let context = self.context()?;
        check_context("fused_sgd_step", &context, inputs)?;
        let dense = self.dense_inputs(inputs)?;
        let values: Vec<&CudaStorage> = dense
            .iter()
            .map(|value| match value {
                Storage::Cuda(value) => value,
                _ => unreachable!(),
            })
            .collect();
        let len = inputs[0].layout().num_elements();
        let mut next = allocate_raw(&context, dtype, len)?;
        let mut next_velocity =
            allocate_raw(&context, DType::F32, if use_momentum { len } else { 1 })?;
        let hp = [scalars[0] as f32, scalars[1] as f32, scalars[2] as f32];
        let hasv = u32::from(values.len() == 3);
        let usem = u32::from(use_momentum);
        let len64 = len as u64;
        let velocity = values
            .get(2)
            .map_or(values[0].buffer.as_ref(), |v| v.buffer.as_ref());
        launch!(&context, typed_name("sgd", dtype), len;
            values[0].buffer.as_ref(), values[1].buffer.as_ref(), velocity,
            &mut next, &mut next_velocity, &len64, &hp, &hasv, &usem
        )?;
        let mut output = vec![Storage::Cuda(finish(&context, inputs, dtype, len, next)?)];
        if use_momentum {
            output.push(Storage::Cuda(finish(
                &context,
                inputs,
                DType::F32,
                len,
                next_velocity,
            )?));
        }
        Ok(output)
    }

    fn fused_adam(&self, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        if inputs.len() != 4 || scalars.len() != 8 {
            return Err(Error::InvalidArg {
                op: "fused_adam_step",
                msg: "expected four inputs and eight scalars".to_owned(),
            });
        }
        let dtype = same_dtype("fused_adam_step", &inputs[..2])?;
        if !matches!(dtype, DType::F16 | DType::F32)
            || inputs[2].dtype() != DType::F32
            || inputs[3].dtype() != DType::F32
        {
            return Err(unsupported("fused_adam_step", inputs[0]));
        }
        validate_optimizer("fused_adam_step", inputs, 2)?;
        crate::optim::validate::adam_scalars("fused_adam_step", scalars, dtype)?;
        let context = self.context()?;
        check_context("fused_adam_step", &context, inputs)?;
        let dense = self.dense_inputs(inputs)?;
        let values: Vec<&CudaStorage> = dense
            .iter()
            .map(|value| match value {
                Storage::Cuda(value) => value,
                _ => unreachable!(),
            })
            .collect();
        let len = inputs[0].layout().num_elements();
        let mut next = allocate_raw(&context, dtype, len)?;
        let mut next_m = allocate_raw(&context, DType::F32, len)?;
        let mut next_v = allocate_raw(&context, DType::F32, len)?;
        let hp: [f32; 8] = std::array::from_fn(|i| scalars[i] as f32);
        let len64 = len as u64;
        launch!(&context, typed_name("adam", dtype), len;
            values[0].buffer.as_ref(), values[1].buffer.as_ref(),
            values[2].buffer.as_ref(), values[3].buffer.as_ref(),
            &mut next, &mut next_m, &mut next_v, &len64, &hp
        )?;
        Ok(vec![
            Storage::Cuda(finish(&context, inputs, dtype, len, next)?),
            Storage::Cuda(finish(&context, inputs, DType::F32, len, next_m)?),
            Storage::Cuda(finish(&context, inputs, DType::F32, len, next_v)?),
        ])
    }
}

fn validate_optimizer(
    op: &'static str,
    inputs: &[View<'_>],
    parameter_inputs: usize,
) -> Result<()> {
    let param = inputs[0];
    let acc_dtype = if param.dtype() == DType::F16 {
        DType::F32
    } else {
        param.dtype()
    };
    for (index, input) in inputs.iter().enumerate() {
        let expected = if index < parameter_inputs {
            param.dtype()
        } else {
            acc_dtype
        };
        if input.dtype() != expected {
            return Err(Error::DTypeMismatch {
                op,
                expected,
                got: input.dtype(),
            });
        }
        if input.layout().shape() != param.layout().shape() {
            return Err(Error::ShapeMismatch {
                op,
                lhs: param.layout().shape().clone(),
                rhs: input.layout().shape().clone(),
            });
        }
    }
    Ok(())
}

impl BackendOps for CudaBackend {
    fn transfer_in(&self, host: CpuStorage) -> Result<Storage> {
        let context = self.context()?;
        let dtype = host.dtype();
        supported("from_vec", dtype, Device::Cuda(self.ordinal))?;
        let len = host.len();
        let mut raw = allocate_raw(&context, dtype, len)?;
        if len != 0 {
            match host {
                CpuStorage::F16(values) => {
                    let mut view = unsafe { raw.transmute_mut::<half::f16>(len) }.unwrap();
                    context.stream.memcpy_htod(values.as_slice(), &mut view)
                }
                CpuStorage::F32(values) => {
                    let mut view = unsafe { raw.transmute_mut::<f32>(len) }.unwrap();
                    context.stream.memcpy_htod(values.as_slice(), &mut view)
                }
                CpuStorage::I64(values) => {
                    let mut view = unsafe { raw.transmute_mut::<i64>(len) }.unwrap();
                    context.stream.memcpy_htod(values.as_slice(), &mut view)
                }
                CpuStorage::Bool(values) => {
                    let bytes: Vec<u8> = values.iter().map(|&value| u8::from(value)).collect();
                    context.stream.memcpy_htod(&bytes, &mut *raw)
                }
                CpuStorage::BF16(_) | CpuStorage::F64(_) => unreachable!("dtype validated"),
            }
            .map_err(|error| backend_error("from_vec", error))?;
        }
        Ok(Storage::Cuda(finish(&context, &[], dtype, len, raw)?))
    }

    fn transfer_out(&self, x: View<'_>) -> Result<CpuStorage> {
        supported("transfer_out", x.dtype(), x.device())?;
        let context = self.context()?;
        check_context("transfer_out", &context, &[x])?;
        let dense = if x.layout().is_contiguous()
            && x.layout().offset() == 0
            && x.layout().num_elements() == storage("transfer_out", self.ordinal, x)?.len
        {
            None
        } else {
            Some(self.copy_strided(x)?)
        };
        let value = match &dense {
            Some(Storage::Cuda(value)) => value,
            Some(_) => unreachable!(),
            None => storage("transfer_out", self.ordinal, x)?,
        };
        let len = x.layout().num_elements();
        let result = match value.dtype {
            DType::F16 => {
                let view = unsafe { value.buffer.transmute::<half::f16>(len) }.unwrap();
                CpuStorage::F16(Arc::new(
                    context
                        .stream
                        .clone_dtoh(&view)
                        .map_err(|e| backend_error("transfer_out", e))?,
                ))
            }
            DType::F32 => {
                let view = unsafe { value.buffer.transmute::<f32>(len) }.unwrap();
                CpuStorage::F32(Arc::new(
                    context
                        .stream
                        .clone_dtoh(&view)
                        .map_err(|e| backend_error("transfer_out", e))?,
                ))
            }
            DType::I64 => {
                let view = unsafe { value.buffer.transmute::<i64>(len) }.unwrap();
                CpuStorage::I64(Arc::new(
                    context
                        .stream
                        .clone_dtoh(&view)
                        .map_err(|e| backend_error("transfer_out", e))?,
                ))
            }
            DType::Bool => {
                let bytes = context
                    .stream
                    .clone_dtoh(&value.buffer.slice(..len.max(1)))
                    .map_err(|e| backend_error("transfer_out", e))?;
                CpuStorage::Bool(Arc::new(
                    bytes[..len].iter().map(|&value| value != 0).collect(),
                ))
            }
            DType::BF16 | DType::F64 => unreachable!("unsupported CUDA storage"),
        };
        context.read_verdicts()?;
        value.check()?;
        Ok(result)
    }

    /// Wait for the stream to drain.
    ///
    /// Kernel launches on this backend are asynchronous — a launch returns as
    /// soon as the driver has queued it — so this stream synchronize is what
    /// turns "submitted" into "completed", and the only point at which a launch
    /// failure can be observed without a host copy.
    fn synchronize(&self) -> Result<()> {
        let context = self.context()?;
        context.wait()?;
        context.ledger.report_first()
    }

    fn settle(&self, x: &Storage) -> Result<()> {
        self.context()?.wait()?;
        match x {
            Storage::Cuda(x) => x.check(),
            _ => Ok(()),
        }
    }

    fn known_failure(&self, x: &Storage) -> Option<Arc<dyn Deferred>> {
        let Storage::Cuda(x) = x else { return None };
        let failure = validation::known_failure(&x.validations)?;
        Some(Arc::clone(failure) as Arc<dyn Deferred>)
    }

    fn inherit_checks(&self, value: &Storage, source: &Storage) -> Result<Option<Storage>> {
        // Nothing fuses on this backend, so running a deferred `source` now costs
        // what it would later.
        let Storage::Cuda(source) = source.ready()? else {
            return Ok(None);
        };
        if source.validations.is_empty() {
            return Ok(None);
        }
        let Storage::Cuda(value) = value.ready()? else {
            return Ok(None);
        };
        // Another device's checks were settled when the data left it.
        if Arc::ptr_eq(&value.validations, &source.validations)
            || !Arc::ptr_eq(&value.context, &source.context)
        {
            return Ok(None);
        }
        let checks = [&source.validations, &value.validations];
        Ok(Some(Storage::Cuda(CudaStorage {
            validations: merge_validations(&checks),
            ..value.clone()
        })))
    }

    fn copy_strided(&self, x: View<'_>) -> Result<Storage> {
        supported("copy_strided", x.dtype(), x.device())?;
        let context = self.context()?;
        check_context("copy_strided", &context, &[x])?;
        let input = storage("copy_strided", self.ordinal, x)?;
        let len = x.layout().num_elements();
        let output = allocate_raw(&context, x.dtype(), len)?;
        let dense = Layout::contiguous(x.layout().dims())?;
        copy(
            &context,
            x.dtype(),
            (&input.buffer, x.layout()),
            (&output, &dense),
        )?;
        let output = finish(&context, &[x], x.dtype(), len, output)?;
        Ok(Storage::Cuda(output))
    }

    fn copy_into(&self, src: View<'_>, dst: &mut Storage, dst_layout: &Layout) -> Result<()> {
        if src.layout().shape() != dst_layout.shape() {
            // Destination-shaped op, so the destination is the requirement on
            // both this check and the dtype check below.
            return Err(Error::shape_mismatch(
                "copy_into",
                dst_layout.shape(),
                src.layout().shape(),
            ));
        }
        let input = storage("copy_into", self.ordinal, src)?;
        let Storage::Cuda(output) = dst else {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: src.device(),
                got: dst.device(),
            });
        };
        if input.dtype != output.dtype {
            // The destination's dtype is likewise the requirement, matching
            // the CPU, Metal and WGPU backends.
            return Err(Error::dtype_mismatch(
                "copy_into",
                output.dtype,
                input.dtype,
            ));
        }
        if !Arc::ptr_eq(&input.context, &output.context) {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: input.device(),
                got: output.device(),
            });
        }
        let target = Arc::get_mut(&mut output.buffer).ok_or_else(|| Error::InvalidArg {
            op: "copy_into",
            msg: "destination storage is already shared".to_owned(),
        })?;
        copy(
            &input.context,
            input.dtype,
            (&input.buffer, src.layout()),
            (target, dst_layout),
        )?;
        // The rest of the destination still depends on what was written before.
        output.validations = merge_validations(&[&output.validations, &input.validations]);
        Ok(())
    }

    fn full(&self, len: usize, dtype: DType, value: f64) -> Result<Storage> {
        supported("full", dtype, Device::Cuda(self.ordinal))?;
        let context = self.context()?;
        let mut output = allocate_raw(&context, dtype, len)?;
        let len64 = len as u64;
        match dtype {
            DType::F16 => {
                let value = value as f32;
                launch!(&context, "full_f16", len; &mut output, &len64, &value)?;
            }
            DType::F32 => {
                let value = value as f32;
                launch!(&context, "full_f32", len; &mut output, &len64, &value)?;
            }
            DType::I64 => {
                let value = value as i64;
                launch!(&context, "full_i64", len; &mut output, &len64, &value)?;
            }
            DType::Bool => {
                let value = u32::from(value != 0.0);
                launch!(&context, "full_bool", len; &mut output, &len64, &value)?;
            }
            DType::BF16 | DType::F64 => unreachable!("dtype validated"),
        }
        Ok(Storage::Cuda(finish(&context, &[], dtype, len, output)?))
    }

    fn cast(&self, x: View<'_>, to: DType) -> Result<Storage> {
        supported("to_dtype", x.dtype(), x.device())?;
        supported("to_dtype", to, x.device())?;
        if x.dtype() == to {
            return self.copy_strided(x);
        }
        let context = self.context()?;
        self.elementwise("to_dtype", [x], |[input], axes, [view], len| {
            let mut output = allocate_raw(&context, to, len)?;
            let len64 = len as u64;
            let name = format!("cast_{}_to_{}", suffix(x.dtype()), suffix(to));
            launch!(&context, name, len; input, &mut output, &len64, axes, view)?;
            Ok(Storage::Cuda(finish(&context, &[x], to, len, output)?))
        })
    }

    fn binary(&self, op: BinaryOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        if lhs.dtype() == DType::Bool || (op == BinaryOp::Pow && lhs.dtype() == DType::I64) {
            return Err(unsupported("binary", lhs));
        }
        self.binary_kernel("binary", lhs, rhs, lhs.dtype(), op_code_binary(op))
    }

    fn binary_scalar(&self, op: BinaryOp, x: View<'_>, scalar: f64) -> Result<Storage> {
        supported("binary_scalar", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool || (op == BinaryOp::Pow && x.dtype() == DType::I64) {
            return Err(unsupported("binary_scalar", x));
        }
        let context = self.context()?;
        self.elementwise("binary_scalar", [x], |[input], axes, [view], len| {
            let mut output = allocate_raw(&context, x.dtype(), len)?;
            let len64 = len as u64;
            let code = op_code_binary(op);
            let name = typed_name("scalar", x.dtype());
            if x.dtype() == DType::I64 {
                let scalar = scalar as i64;
                launch!(&context, name, len;
                    input, &mut output, &len64, &scalar, &code, axes, view
                )?;
            } else {
                let scalar = scalar as f32;
                launch!(&context, name, len;
                    input, &mut output, &len64, &scalar, &code, axes, view
                )?;
            }
            let output = finish(&context, &[x], x.dtype(), len, output)?;
            Ok(Storage::Cuda(output))
        })
    }

    fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
        supported("unary", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool
            || (x.dtype() == DType::I64 && !matches!(op, UnaryOp::Neg | UnaryOp::Abs))
            // The op layer composes it on accelerators.
            || op == UnaryOp::Softplus
        {
            return Err(unsupported("unary", x));
        }
        let context = self.context()?;
        self.elementwise("unary", [x], |[input], axes, [view], len| {
            let mut output = allocate_raw(&context, x.dtype(), len)?;
            let len64 = len as u64;
            let code = op_code_unary(op);
            launch!(&context, typed_name("unary", x.dtype()), len;
                input, &mut output, &len64, &code, axes, view
            )?;
            let output = finish(&context, &[x], x.dtype(), len, output)?;
            Ok(Storage::Cuda(output))
        })
    }

    fn compare(&self, op: CmpOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        self.binary_kernel("compare", lhs, rhs, DType::Bool, op_code_cmp(op))
    }

    fn where_cond(&self, cond: View<'_>, on_true: View<'_>, on_false: View<'_>) -> Result<Storage> {
        if cond.dtype() != DType::Bool {
            return Err(Error::DTypeMismatch {
                op: "where",
                expected: DType::Bool,
                got: cond.dtype(),
            });
        }
        let dtype = same_dtype("where", &[on_true, on_false])?;
        let context = self.context()?;
        let inputs = [cond, on_true, on_false];
        self.elementwise("where", inputs, |[c, t, f], axes, [cv, tv, fv], len| {
            let mut output = allocate_raw(&context, dtype, len)?;
            let len64 = len as u64;
            launch!(&context, typed_name("where", dtype), len;
                c, t, f, &mut output, &len64, axes, cv, tv, fv
            )?;
            let output = finish(&context, &inputs, dtype, len, output)?;
            Ok(Storage::Cuda(output))
        })
    }

    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f64) -> Result<Storage> {
        supported("masked_fill", x.dtype(), x.device())?;
        if mask.dtype() != DType::Bool {
            return Err(Error::DTypeMismatch {
                op: "masked_fill",
                expected: DType::Bool,
                got: mask.dtype(),
            });
        }
        let context = self.context()?;
        self.elementwise(
            "masked_fill",
            [x, mask],
            |[input, m], axes, [xv, mv], len| {
                let mut output = allocate_raw(&context, x.dtype(), len)?;
                let len64 = len as u64;
                let name = typed_name("masked", x.dtype());
                if x.dtype() == DType::I64 {
                    let fill = value as i64;
                    launch!(&context, name, len;
                        input, m, &mut output, &len64, &fill, axes, xv, mv
                    )?;
                } else {
                    let fill = if x.dtype() == DType::Bool {
                        f32::from(value != 0.0)
                    } else {
                        value as f32
                    };
                    launch!(&context, name, len;
                        input, m, &mut output, &len64, &fill, axes, xv, mv
                    )?;
                }
                let output = finish(&context, &[x, mask], x.dtype(), len, output)?;
                Ok(Storage::Cuda(output))
            },
        )
    }

    fn reduce(&self, op: ReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        supported("reduce", x.dtype(), x.device())?;
        check_axis("reduce", x, axis)?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("reduce", x));
        }
        let len = reduced_len(x.layout(), axis);
        let segment = line_segment(LOOP_WORK, len);
        if runs_in_order(op, x.dtype()) && x.layout().dims()[axis] > segment {
            return self.long_reduce(op, x, axis, segment);
        }
        let context = self.context()?;
        let mut output = allocate_raw(&context, x.dtype(), len)?;
        self.reduce_into(op, x, axis, &mut output, false)?;
        Ok(Storage::Cuda(finish(
            &context,
            &[x],
            x.dtype(),
            len,
            output,
        )?))
    }

    fn arg_reduce(&self, op: ArgReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        supported("arg_reduce", x.dtype(), x.device())?;
        check_axis("arg_reduce", x, axis)?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("arg_reduce", x));
        }
        let segment = line_segment(LOOP_WORK, reduced_len(x.layout(), axis));
        self.arg_reduce_by(op, x, axis, segment)
    }

    fn matmul(&self, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        self.matmul_with(lhs, rhs, None)
    }

    fn index_select(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        supported("index_select", x.dtype(), x.device())?;
        check_axis("index_select", x, axis)?;
        if indices.dtype() != DType::I64 {
            return Err(Error::DTypeMismatch {
                op: "index_select",
                expected: DType::I64,
                got: indices.dtype(),
            });
        }
        if indices.layout().rank() != 1 {
            return Err(Error::RankMismatch {
                op: "index_select",
                expected: 1,
                got: indices.layout().rank(),
            });
        }
        let context = self.context()?;
        check_context("index_select", &context, &[x, indices])?;
        let verdict = validate_indices(
            &context,
            "index_select",
            indices,
            axis,
            x.layout().dims()[axis],
        )?;
        let xv = storage("index_select", self.ordinal, x)?;
        let iv = storage("index_select", self.ordinal, indices)?;
        let mut dims = x.layout().dims().to_vec();
        dims[axis] = indices.layout().num_elements();
        let len = checked_product("index_select", dims.iter().copied())?;
        let mut output = allocate_raw(&context, x.dtype(), len)?;
        let fast =
            axis == 0 && direct_contiguous(x.layout()) && direct_contiguous(indices.layout());
        if fast {
            let len64 = len as u64;
            let inner =
                checked_product("index_select", x.layout().dims()[1..].iter().copied())? as u64;
            let bound = x.layout().dims()[axis] as u64;
            launch!(&context, typed_name("index_select_axis0", x.dtype()), len;
                xv.buffer.as_ref(), iv.buffer.as_ref(), &mut output, &len64, &inner, &bound
            )?;
        } else {
            let xl = device_layout(&context, x.layout())?;
            let il = device_layout(&context, indices.layout())?;
            let od = upload_u64(&context, dims.iter().map(|&v| v as u64))?;
            let axis32 = axis as u32;
            let len64 = len as u64;
            launch!(&context, typed_name("index_select", x.dtype()), len;
                xv.buffer.as_ref(), iv.buffer.as_ref(), &mut output,
                &xl.dims, &xl.strides, &xl.rank, &xl.offset,
                &il.dims, &il.strides, &il.rank, &il.offset, &od, &axis32, &len64
            )?;
        }
        Ok(Storage::Cuda(
            finish(&context, &[x, indices], x.dtype(), len, output)?.checked_by(verdict),
        ))
    }

    fn index_add(
        &self,
        x: View<'_>,
        axis: usize,
        indices: View<'_>,
        src: View<'_>,
    ) -> Result<Storage> {
        let dtype = same_dtype("index_add", &[x, src])?;
        check_axis("index_add", x, axis)?;
        if dtype == DType::Bool {
            return Err(unsupported("index_add", x));
        }
        if indices.dtype() != DType::I64 {
            return Err(Error::DTypeMismatch {
                op: "index_add",
                expected: DType::I64,
                got: indices.dtype(),
            });
        }
        if indices.layout().rank() != 1 {
            return Err(Error::RankMismatch {
                op: "index_add",
                expected: 1,
                got: indices.layout().rank(),
            });
        }
        let mut expected = x.layout().dims().to_vec();
        expected[axis] = indices.layout().num_elements();
        if src.layout().dims() != expected {
            return Err(Error::ShapeMismatch {
                op: "index_add",
                lhs: crate::shape::Shape::from(expected),
                rhs: src.layout().shape().clone(),
            });
        }
        let context = self.context()?;
        check_context("index_add", &context, &[x, indices, src])?;
        let verdict = validate_indices(
            &context,
            "index_add",
            indices,
            axis,
            x.layout().dims()[axis],
        )?;
        let sum = self.accumulator(x)?;
        let src = self.widened(src)?;
        let (src, wide) = (src.view(), src.storage.dtype());
        let iv = storage("index_add", self.ordinal, indices)?;
        let sv = storage("index_add", self.ordinal, src)?;
        let sl = device_layout(&context, src.layout())?;
        let src_len = src.layout().num_elements();
        let src_len64 = src_len as u64;
        // The kernels add atomically, through a shared reference like any other.
        if axis == 0 && direct_contiguous(indices.layout()) {
            let inner = checked_product("index_add", x.layout().dims()[1..].iter().copied())?;
            let (inner, bound) = (inner as u64, x.layout().dims()[0] as u64);
            launch!(&context, typed_name("index_add_axis0", wide), src_len;
                iv.buffer.as_ref(), sv.buffer.as_ref(), sum.buffer.as_ref(),
                &src_len64, &inner, &bound,
                &sl.dims, &sl.strides, &sl.rank, &sl.offset
            )?;
        } else {
            let xd = upload_u64(&context, x.layout().dims().iter().map(|&v| v as u64))?;
            let il = device_layout(&context, indices.layout())?;
            let axis32 = axis as u32;
            launch!(&context, typed_name("index_add", wide), src_len;
                iv.buffer.as_ref(), sv.buffer.as_ref(), sum.buffer.as_ref(), &xd,
                &il.dims, &il.strides, &il.rank, &il.offset,
                &sl.dims, &sl.strides, &sl.rank, &sl.offset, &axis32, &src_len64
            )?;
        }
        let mut sum = self.narrowed(sum, dtype)?;
        sum.validations = checks_behind(&[x, indices, src]);
        Ok(Storage::Cuda(sum.checked_by(verdict)))
    }

    fn gather(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        supported("gather", x.dtype(), x.device())?;
        check_axis("gather", x, axis)?;
        validate_gather_shape("gather", x, axis, indices)?;
        let context = self.context()?;
        check_context("gather", &context, &[x, indices])?;
        let verdict = validate_indices(&context, "gather", indices, axis, x.layout().dims()[axis])?;
        let xv = storage("gather", self.ordinal, x)?;
        let iv = storage("gather", self.ordinal, indices)?;
        let len = indices.layout().num_elements();
        let mut output = allocate_raw(&context, x.dtype(), len)?;
        // `gather_last` numbers its rows by flat position in the index grid,
        // which is the row of `x` only while the two agree on every axis
        // between the first and the last; a shorter first axis just stops
        // early.
        let fast = axis + 1 == x.layout().rank()
            && direct_contiguous(x.layout())
            && direct_contiguous(indices.layout())
            && same_inner_rows(x, indices, axis);
        if fast {
            let len64 = len as u64;
            let classes = x.layout().dims()[axis] as u64;
            let picks = indices.layout().dims()[axis] as u64;
            let bound = x.layout().dims()[axis] as u64;
            launch!(&context, typed_name("gather_last", x.dtype()), len;
                xv.buffer.as_ref(), iv.buffer.as_ref(), &mut output,
                &len64, &classes, &picks, &bound
            )?;
        } else {
            let xl = device_layout(&context, x.layout())?;
            let il = device_layout(&context, indices.layout())?;
            let axis32 = axis as u32;
            let len64 = len as u64;
            launch!(&context, typed_name("gather", x.dtype()), len;
                xv.buffer.as_ref(), iv.buffer.as_ref(), &mut output,
                &xl.dims, &xl.strides, &xl.rank, &xl.offset,
                &il.dims, &il.strides, &il.rank, &il.offset, &axis32, &len64
            )?;
        }
        Ok(Storage::Cuda(
            finish(&context, &[x, indices], x.dtype(), len, output)?.checked_by(verdict),
        ))
    }

    fn scatter_add(
        &self,
        x: View<'_>,
        axis: usize,
        indices: View<'_>,
        src: View<'_>,
    ) -> Result<Storage> {
        let dtype = same_dtype("scatter_add", &[x, src])?;
        check_axis("scatter_add", x, axis)?;
        if dtype == DType::Bool {
            return Err(unsupported("scatter_add", x));
        }
        validate_scatter_shape(x, axis, indices, src)?;
        let context = self.context()?;
        check_context("scatter_add", &context, &[x, indices, src])?;
        let verdict = validate_indices(
            &context,
            "scatter_add",
            indices,
            axis,
            x.layout().dims()[axis],
        )?;
        let sum = self.accumulator(x)?;
        let src = self.widened(src)?;
        let (src, wide) = (src.view(), src.storage.dtype());
        let iv = storage("scatter_add", self.ordinal, indices)?;
        let sv = storage("scatter_add", self.ordinal, src)?;
        let sl = device_layout(&context, src.layout())?;
        let index_len = indices.layout().num_elements();
        let index_len64 = index_len as u64;
        // `scatter_add_last` walks the index grid and, like `gather_last`, takes a
        // row's flat position there for its row in `x`.
        if axis + 1 == x.layout().rank()
            && direct_contiguous(indices.layout())
            && indices.layout().dims() == src.layout().dims()
            && same_inner_rows(x, indices, axis)
        {
            let classes = x.layout().dims()[axis] as u64;
            let picks = indices.layout().dims()[axis] as u64;
            launch!(&context, typed_name("scatter_add_last", wide), index_len;
                iv.buffer.as_ref(), sv.buffer.as_ref(), sum.buffer.as_ref(),
                &index_len64, &classes, &picks,
                &sl.dims, &sl.strides, &sl.rank, &sl.offset
            )?;
        } else {
            let xd = upload_u64(&context, x.layout().dims().iter().map(|&v| v as u64))?;
            let il = device_layout(&context, indices.layout())?;
            let axis32 = axis as u32;
            launch!(&context, typed_name("scatter_add", wide), index_len;
                iv.buffer.as_ref(), sv.buffer.as_ref(), sum.buffer.as_ref(), &xd,
                &il.dims, &il.strides, &il.rank, &il.offset,
                &sl.strides, &sl.offset, &axis32, &index_len64
            )?;
        }
        let mut sum = self.narrowed(sum, dtype)?;
        sum.validations = checks_behind(&[x, indices, src]);
        Ok(Storage::Cuda(sum.checked_by(verdict)))
    }

    fn arg_sort(&self, x: View<'_>, axis: usize, descending: bool) -> Result<Storage> {
        supported("arg_sort", x.dtype(), x.device())?;
        check_axis("arg_sort", x, axis)?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("arg_sort", x));
        }
        let context = self.context()?;
        check_context("arg_sort", &context, &[x])?;
        let input = storage("arg_sort", self.ordinal, x)?;
        let layout = device_layout(&context, x.layout())?;
        let dims = x.layout().dims();
        let len = x.layout().num_elements();
        // The kernel counts elements in 32 bits, and twice the width of a run.
        if len > i32::MAX as usize {
            return Err(Error::InvalidArg {
                op: "arg_sort",
                msg: format!("sorting {len} elements, more than CUDA kernels count"),
            });
        }
        // A line of one element still needs a pass to write its position.
        let passes = dims[axis].max(2).next_power_of_two().ilog2();
        let mut output = allocate_raw(&context, DType::I64, len)?;
        let mut scratch = allocate_raw(&context, DType::I64, if passes > 1 { len } else { 1 })?;
        for pass in 0..passes {
            // Alternate buffers so that the last pass lands in `output`.
            let (from, to) = if (passes - pass) % 2 == 1 {
                (&scratch, &mut output)
            } else {
                (&output, &mut scratch)
            };
            let params = SortParams {
                offset: layout.offset,
                stride: x.layout().strides()[axis] as u64,
                axis_len: dims[axis] as u32,
                out_stride: dims[axis + 1..].iter().product::<usize>() as u32,
                rank: layout.rank,
                axis: axis as u32,
                width: 1 << pass,
                descending: u32::from(descending),
            };
            // Every step of the search reads a position and an element.
            let part = LOOP_WORK / (2 * (pass as usize + 1));
            for begin in (0..len).step_by(part) {
                let count = part.min(len - begin);
                let (begin, count32) = (begin as u32, count as u32);
                launch!(&context, typed_name("arg_sort", x.dtype()), count;
                    input.buffer.as_ref(), from, &mut *to,
                    &layout.dims, &layout.strides, &params, &begin, &count32
                )?;
            }
        }
        let output = finish(&context, &[x], DType::I64, len, output)?;
        Ok(Storage::Cuda(output))
    }

    fn conv(&self, op: ConvOp, inputs: &[View<'_>], params: &Conv2dParams) -> Result<Storage> {
        self.conv_with(op, inputs, params, None, GEMM_WORK)
    }

    fn fused(&self, op: FusedOp, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        let Some(input) = inputs.first() else {
            return Err(Error::InvalidArg {
                op: "fused",
                msg: "missing input".to_owned(),
            });
        };
        match op {
            FusedOp::Softmax => {
                if inputs.len() != 1 || !scalars.is_empty() {
                    return Err(Error::InvalidArg {
                        op: "fused_softmax",
                        msg: "expected one input and no scalars".to_owned(),
                    });
                }
                if !matches!(input.dtype(), DType::F16 | DType::F32) {
                    return Err(unsupported("fused_softmax", *input));
                }
                let width = *input
                    .layout()
                    .dims()
                    .last()
                    .ok_or_else(|| Error::InvalidArg {
                        op: "fused_softmax",
                        msg: "requires rank >= 1".to_owned(),
                    })?;
                if width == 0 {
                    return Err(Error::InvalidArg {
                        op: "fused_softmax",
                        msg: "last-axis width must be non-zero".to_owned(),
                    });
                }
                let rows = input.layout().num_elements() / width;
                let context = self.context()?;
                check_context("fused_softmax", &context, inputs)?;
                let x = storage("fused_softmax", self.ordinal, *input)?;
                let layout = device_layout(&context, input.layout())?;
                let mut output =
                    allocate_raw(&context, input.dtype(), input.layout().num_elements())?;
                let rows64 = rows as u64;
                let width64 = width as u64;
                let parallel = width >= PARALLEL_WIDTH;
                let kernel = typed_name(
                    if parallel {
                        "softmax_parallel"
                    } else {
                        "softmax"
                    },
                    input.dtype(),
                );
                if parallel && rows != 0 {
                    let (config, lanes) = row_parallel_config("cuda_launch", rows, width)?;
                    launch_configured!(&context, kernel, config;
                        x.buffer.as_ref(), &mut output, &layout.dims, &layout.strides,
                        &layout.rank, &layout.offset, &rows64, &width64, &lanes
                    )?;
                } else {
                    launch!(&context, kernel, rows;
                        x.buffer.as_ref(), &mut output, &layout.dims, &layout.strides,
                        &layout.rank, &layout.offset, &rows64, &width64
                    )?;
                }
                Ok(vec![Storage::Cuda(finish(
                    &context,
                    inputs,
                    input.dtype(),
                    input.layout().num_elements(),
                    output,
                )?)])
            }
            FusedOp::LayerNorm => self.fused_layer_norm(inputs, scalars),
            FusedOp::SgdStep => self.fused_sgd(inputs, scalars),
            FusedOp::AdamStep => self.fused_adam(inputs, scalars),
        }
    }
}

fn validate_gather_shape(
    op: &'static str,
    x: View<'_>,
    axis: usize,
    indices: View<'_>,
) -> Result<()> {
    if indices.dtype() != DType::I64 {
        return Err(Error::DTypeMismatch {
            op,
            expected: DType::I64,
            got: indices.dtype(),
        });
    }
    if indices.layout().rank() != x.layout().rank() {
        return Err(Error::RankMismatch {
            op,
            expected: x.layout().rank(),
            got: indices.layout().rank(),
        });
    }
    for (other, (&index_dim, &source_dim)) in indices
        .layout()
        .dims()
        .iter()
        .zip(x.layout().dims())
        .enumerate()
    {
        if other != axis && index_dim > source_dim {
            return Err(Error::ShapeMismatch {
                op,
                lhs: x.layout().shape().clone(),
                rhs: indices.layout().shape().clone(),
            });
        }
    }
    Ok(())
}

fn validate_scatter_shape(
    x: View<'_>,
    axis: usize,
    indices: View<'_>,
    src: View<'_>,
) -> Result<()> {
    validate_gather_shape("scatter_add", x, axis, indices)?;
    if src.layout().rank() != x.layout().rank() {
        return Err(Error::RankMismatch {
            op: "scatter_add",
            expected: x.layout().rank(),
            got: src.layout().rank(),
        });
    }
    if indices
        .layout()
        .dims()
        .iter()
        .zip(src.layout().dims())
        .any(|(&a, &b)| a > b)
    {
        return Err(Error::ShapeMismatch {
            op: "scatter_add",
            lhs: src.layout().shape().clone(),
            rhs: indices.layout().shape().clone(),
        });
    }
    Ok(())
}

/// Whether a [`ConvProduct`] beats the loops that compute one output element per
/// thread. It does for nearly every shape, from a few channels up by 20x and more.
/// The exception is an input gradient of few channels, which are rows of a block of
/// 64: its loops are the cheapest, and under a stride they also skip the taps that
/// reach no output position, which the product multiplies as zeros. On a GTX 1080 the
/// two broke even at about 4, 11, 32 and 90 channels when 1, 4, 16 and 64 positions
/// lie between two that count.
fn product_pays_off(op: ConvOp, geometry: &Conv2dGeometry, params: &Conv2dParams) -> bool {
    let [_, channels, ..] = geometry.input_dims();
    let skipped = params.stride.0.min(params.kernel.0) * params.stride.1.min(params.kernel.1);
    op != ConvOp::Conv2dInputGrad || channels as f64 >= 4.0 * (skipped as f64).powf(0.75)
}

struct ConvPlan<'a> {
    geometry: Conv2dGeometry,
    kernel: &'static str,
    len: usize,
    first: View<'a>,
    second: Option<View<'a>>,
}

fn conv_plan<'a>(op: ConvOp, inputs: &[View<'a>], params: &Conv2dParams) -> Result<ConvPlan<'a>> {
    match (op, inputs) {
        (ConvOp::Conv2d, [x, weight]) => {
            let geometry = Conv2dGeometry::conv2d(
                "conv2d",
                x.layout().dims(),
                weight.layout().dims(),
                params,
            )?;
            let len = checked_product("conv2d", geometry.output_dims())?;
            Ok(ConvPlan {
                geometry,
                kernel: "conv2d",
                len,
                first: *x,
                second: Some(*weight),
            })
        }
        (ConvOp::MaxPool2d | ConvOp::AvgPool2d, [x]) => {
            let geometry = Conv2dGeometry::pool("pool2d", x.layout().dims(), params)?;
            let len = checked_product("pool2d", geometry.output_dims())?;
            Ok(ConvPlan {
                geometry,
                kernel: "pool",
                len,
                first: *x,
                second: None,
            })
        }
        (ConvOp::Conv2dInputGrad, [grad, weight, original]) => {
            let geometry = Conv2dGeometry::conv2d(
                "conv2d_backward_input",
                original.layout().dims(),
                weight.layout().dims(),
                params,
            )?;
            if grad.layout().dims() != geometry.output_dims()
                || weight.layout().dims() != geometry.weight_dims()
            {
                return Err(Error::ShapeMismatch {
                    op: "conv2d_backward_input",
                    lhs: grad.layout().shape().clone(),
                    rhs: crate::shape::Shape::from(geometry.output_dims()),
                });
            }
            Ok(ConvPlan {
                geometry,
                kernel: "conv_input_grad",
                len: original.layout().num_elements(),
                first: *grad,
                second: Some(*weight),
            })
        }
        (ConvOp::Conv2dWeightGrad, [grad, original, weight]) => {
            let geometry = Conv2dGeometry::conv2d(
                "conv2d_backward_weight",
                original.layout().dims(),
                weight.layout().dims(),
                params,
            )?;
            if grad.layout().dims() != geometry.output_dims() {
                return Err(Error::ShapeMismatch {
                    op: "conv2d_backward_weight",
                    lhs: grad.layout().shape().clone(),
                    rhs: crate::shape::Shape::from(geometry.output_dims()),
                });
            }
            Ok(ConvPlan {
                geometry,
                kernel: "conv_weight_grad",
                len: weight.layout().num_elements(),
                first: *grad,
                second: Some(*original),
            })
        }
        (ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward, [grad, original]) => {
            let geometry =
                Conv2dGeometry::pool("pool2d_backward", original.layout().dims(), params)?;
            if grad.layout().dims() != geometry.output_dims() {
                return Err(Error::ShapeMismatch {
                    op: "pool2d_backward",
                    lhs: grad.layout().shape().clone(),
                    rhs: crate::shape::Shape::from(geometry.output_dims()),
                });
            }
            Ok(ConvPlan {
                geometry,
                kernel: "pool_backward",
                len: original.layout().num_elements(),
                first: *grad,
                second: Some(*original),
            })
        }
        _ => Err(Error::InvalidArg {
            op: "conv",
            msg: format!("invalid {op:?} operand encoding"),
        }),
    }
}

#[cfg(test)]
pub(crate) mod tests;
