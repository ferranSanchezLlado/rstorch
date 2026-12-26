//! Apple Metal backend: ordinal-scoped shared contexts and ordered async
//! command encoding.

use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

#[cfg(test)]
use std::sync::atomic::AtomicUsize;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLCopyAllDevices,
    MTLDevice, MTLGPUFamily, MTLLanguageVersion, MTLLibrary, MTLResourceOptions, MTLSize,
};

#[cfg(test)]
use crate::backend::faults::Fault;
use crate::backend::{
    ArgReduceOp, BackendOps, BinaryOp, CmpOp, Conv2dParams, ConvOp, FusedOp, ReduceOp, UnaryOp,
    View,
    conv_geometry::Conv2dGeometry,
    deferred::{self, Deferred, PublicCall, Publishing, Reported, Unreported},
};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::{CpuStorage, Storage};

const SOURCE: &str = include_str!("kernels.metal");
const COMMIT_THRESHOLD: usize = 64;
/// Threads per threadgroup to aim for; see [`threads_per_group`].
const TARGET_THREADS_PER_GROUP: usize = 256;
const PARALLEL_REDUCTION_WIDTH: usize = 256;
const MAX_GRID_SIZE: usize = u32::MAX as usize;
/// Most steps of an in-order loop a command buffer runs for one output element.
/// They wait for each other on a single thread, or a single threadgroup, so this
/// many take about a tenth of a second on an M4 Pro, and a command buffer that
/// runs for seconds may be killed. A multiple of every block a matmul works on.
const LINE_SEGMENT: usize = 1 << 20;
/// Most multiply-adds of one matmul command buffer, which take about a tenth of a
/// second on an M4 Pro: with the `gemm` shader, and with the others in I64.
const GEMM_WORK: usize = 1 << 36;
const MATMUL_WORK: usize = 1 << 31;
type ContextResult = std::result::Result<Arc<Context>, String>;
type ContextRegistry = Mutex<HashMap<usize, ContextResult>>;
struct MetalObject<P: ?Sized>(Retained<ProtocolObject<P>>);

impl<P: ?Sized> Deref for MetalObject<P> {
    type Target = ProtocolObject<P>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<P: ?Sized> From<Retained<ProtocolObject<P>>> for MetalObject<P> {
    fn from(value: Retained<ProtocolObject<P>>) -> Self {
        Self(value)
    }
}

// SAFETY: Metal objects used here support multithreaded ownership. Mutable
// command encoding and allocator state are serialized by the context mutexes,
// and shared buffer host access occurs only after the command queue is drained.
macro_rules! unsafe_impl_metal_send_sync {
    ($($protocol:ty),+ $(,)?) => {$(
        // Clippy can't see the SAFETY argument above: `Retained<ProtocolObject<P>>`
        // is not `Send`/`Sync` by default, but these specific Metal object kinds
        // are made safe to share by the context mutexes and drain-before-host-read
        // discipline documented there.
        #[allow(clippy::non_send_fields_in_send_ty)]
        unsafe impl Send for MetalObject<$protocol> {}
        unsafe impl Sync for MetalObject<$protocol> {}
    )+};
}

unsafe_impl_metal_send_sync!(
    dyn MTLDevice,
    dyn MTLBuffer,
    dyn MTLCommandQueue,
    dyn MTLCommandBuffer,
    dyn MTLComputeCommandEncoder,
    dyn MTLLibrary,
    dyn MTLComputePipelineState,
);

type MetalDevice = MetalObject<dyn MTLDevice>;
type MetalBuffer = MetalObject<dyn MTLBuffer>;
type MetalCommandQueue = MetalObject<dyn MTLCommandQueue>;
type MetalCommandBuffer = MetalObject<dyn MTLCommandBuffer>;
type MetalComputeCommandEncoder = MetalObject<dyn MTLComputeCommandEncoder>;
type MetalLibrary = MetalObject<dyn MTLLibrary>;
type MetalPipeline = MetalObject<dyn MTLComputePipelineState>;
type MetalPipelineRef = ProtocolObject<dyn MTLComputePipelineState>;
type MetalEncoderRef = ProtocolObject<dyn MTLComputeCommandEncoder>;

trait MetalEncoderExt {
    fn set_buffer(&self, index: u64, buffer: Option<&ProtocolObject<dyn MTLBuffer>>, offset: u64);
}

impl MetalEncoderExt for MetalEncoderRef {
    fn set_buffer(&self, index: u64, buffer: Option<&ProtocolObject<dyn MTLBuffer>>, offset: u64) {
        // SAFETY: Buffers are retained in `OpenBuffer::resources` until GPU
        // completion. Shader argument indices and offsets are defined by SOURCE.
        unsafe { self.setBuffer_offset_atIndex(buffer, offset as usize, index as usize) };
    }
}

/// What a context has done, for tests that count it. Those use a context of their
/// own, because other tests run on device 0 at the same time.
#[cfg(test)]
#[derive(Default)]
struct Instrumentation {
    dispatches: AtomicUsize,
    commits: AtomicUsize,
    waits: AtomicUsize,
    transfer_in: AtomicUsize,
    transfer_out: AtomicUsize,
    max_dispatches_per_buffer: AtomicUsize,
    max_pending: AtomicUsize,
}

#[cfg(test)]
fn observe_max(counter: &AtomicUsize, value: usize) {
    counter.fetch_max(value, Ordering::Relaxed);
}

pub(crate) struct MetalBackend {
    ordinal: usize,
}

#[derive(Clone)]
pub(crate) struct MetalStorage {
    buffer: Arc<MetalBuffer>,
    dtype: DType,
    len: usize,
    context: Arc<Context>,
    health: Health,
}

/// What is known to be wrong with a storage.
type Health = Arc<Condition>;

#[derive(Default)]
struct Condition {
    /// Why the storage is invalid: set once the command buffers behind it have
    /// finished and one of them failed, or found an index out of range. It is
    /// never cleared, so every read of the storage reports the same failure.
    ///
    /// Whoever reads it must first have [`drain`]ed the queue, because until then
    /// an unset one only means that nothing is known yet.
    failure: OnceLock<Failure>,
    /// A failure that is known to be behind the storage although its own command
    /// buffer is not done: `failure` will be set, to this or to one of an earlier
    /// operand. See [`Submission::foresee`].
    foreseen: OnceLock<Failure>,
}

impl Condition {
    /// What is wrong, as far as that can be told without waiting.
    fn known(&self) -> Option<&Failure> {
        self.failure.get().or_else(|| self.foreseen.get())
    }
}

/// A deferred error, shared by all the storages it spoiled.
type Failure = Arc<Cause>;

struct Cause {
    reason: Reason,
    reported: Reported,
    /// Whether it has spoiled a result yet. The first time is when it becomes
    /// something for `Device::synchronize` to report.
    spoiled: AtomicBool,
}

enum Reason {
    Index {
        op: &'static str,
        index: i64,
        axis: usize,
        size: usize,
    },
    Command(String),
}

impl Cause {
    fn new(reason: Reason, reported: Reported) -> Failure {
        Arc::new(Cause {
            reason,
            reported,
            spoiled: AtomicBool::new(false),
        })
    }
}

impl Deferred for Cause {
    fn error(&self) -> Error {
        match self.reason {
            Reason::Index {
                op,
                index,
                axis,
                size,
            } => Error::IndexOutOfBounds {
                op,
                index,
                axis,
                size,
            },
            Reason::Command(ref msg) => Error::Backend {
                op: "metal_command",
                msg: msg.clone(),
            },
        }
    }

    fn reported(&self) -> &Reported {
        &self.reported
    }
}

/// Whether reading a tensor that is fine reports what else went wrong on the
/// device, as `Device::synchronize` does. Version 1 of the crate promises that, so
/// only another major version may turn it off.
const READS_REPORT_FOR_THE_DEVICE: bool = true;

struct Context {
    ordinal: usize,
    raw: MetalDevice,
    queue: MetalCommandQueue,
    library: MetalLibrary,
    /// Whether the GPU multiplies `simdgroup` matrices, which the `gemm`
    /// shaders are built on. Without it matmul uses the tiled kernel.
    simdgroup_matrix: bool,
    pipelines: Mutex<HashMap<PipelineKey, Arc<MetalPipeline>>>,
    submission: Mutex<Submission>,
    pool: Mutex<BufferPool>,
    #[cfg(test)]
    counters: Instrumentation,
    #[cfg(test)]
    allocation_fault: Fault,
    /// Creating a command buffer.
    #[cfg(test)]
    creation_fault: Fault,
    /// Running one.
    #[cfg(test)]
    command_fault: Fault,
}

/// Work on its way to the GPU, and what is to be learned from it.
///
/// # Why failures are deferred
///
/// Every indexed op (`index_select`, `gather`, `index_add`, `scatter_add`) runs
/// a bounds check of its own first. Reading the verdict there and then would
/// wait for the whole queue in the middle of encoding: an embedding lookup would
/// cost a round trip, and a transformer step several. Removing those waits
/// measured -69% on forward and -36% on a full `AdamW` step. A command buffer
/// that fails is only known to have failed once it is done, too.
///
/// So each command buffer keeps a journal of its bounds checks and of which
/// result depends on which. When it has completed, [`settle`] marks the results
/// that are invalid and whatever depends on them. Command buffers are settled in
/// submission order, so a failure reaches later ones through the journal of each.
/// That costs no synchronization: completed buffers are settled while the next
/// ones are encoded, and the rest at the next host boundary.
///
/// A result computed in a loop can be ahead of the settled command buffers
/// forever, although a failure behind it was found long ago. Each failure is
/// therefore also [foreseen](Submission::foresee) for all that is outstanding when
/// it is found, and from then on passed along as operations are encoded.
///
/// The other backends have a storage carry the checks of all its ancestors
/// instead. Here every command buffer can fail on its own, so that would be a set
/// of command buffers as well, merged for every operand of every operation. An
/// entry in a journal costs two reference counts.
///
/// The shaders skip a bad index themselves, so this is never a memory-safety
/// question, only a reporting one.
#[derive(Default)]
struct Submission {
    open: Option<OpenBuffer>,
    pending: VecDeque<PendingBuffer>,
    /// What `Device::synchronize` has to report: the failures that spoiled a
    /// result, whether or not that is still alive.
    failures: Unreported<Cause>,
    /// How many of the outstanding edges belong to no dispatch. A command buffer
    /// can only hold so many dispatches, and the queue so many command buffers,
    /// but nothing else limits these.
    metadata: usize,
    /// Pretend that no command buffer completes until it is waited for.
    #[cfg(test)]
    held: bool,
}

struct OpenBuffer {
    command: MetalCommandBuffer,
    encoder: MetalComputeCommandEncoder,
    resources: Vec<Arc<MetalBuffer>>,
    journal: Journal,
    dispatches: usize,
}

struct PendingBuffer {
    command: MetalCommandBuffer,
    _resources: Vec<Arc<MetalBuffer>>,
    journal: Journal,
    #[cfg(test)]
    fail: bool,
}

#[derive(Default)]
struct Journal {
    /// One `u32` for each of `checks`: the first failing position, or
    /// [`NO_FAILURE`].
    status: Option<Arc<MetalBuffer>>,
    checks: Vec<Check>,
    /// What depends on what, in program order. The first failure to reach a
    /// result is the one it keeps.
    edges: Vec<Edge>,
    /// How many of `edges` are not `computed`.
    metadata: usize,
}

struct Edge {
    source: Health,
    result: Health,
    /// Whether this command buffer computes `result` from `source`, so that the
    /// result is lost with it. Otherwise it only takes over what is wrong with
    /// the source.
    computed: bool,
}

impl Journal {
    fn depend(&mut self, source: &Health, result: &Health, computed: bool) {
        if let Some(failure) = source.known() {
            let _ = result.foreseen.set(Arc::clone(failure));
        }
        self.metadata += usize::from(!computed);
        self.edges.push(Edge {
            source: Arc::clone(source),
            result: Arc::clone(result),
            computed,
        });
    }
}

/// An encoded bounds check.
struct Check {
    op: &'static str,
    reported: Reported,
    axis: usize,
    bound: usize,
    /// The checked indices. Holding the buffer keeps the allocator from
    /// recycling it before a failing position is turned back into its value.
    indices: Arc<MetalBuffer>,
    layout: Layout,
    verdict: Health,
}

/// Edges an open command buffer may hold before it is committed whatever it
/// computes: results without elements add some, but no dispatch.
const MAX_EDGES: usize = 64 * COMMIT_THRESHOLD;
/// Outstanding edges without a dispatch at which encoding waits for the oldest
/// command buffer. The bounds checks and gradients of ordinary operations add up
/// to less than two for each dispatch the queue can hold.
const MAX_METADATA: usize = 4 * MAX_EDGES;

/// The value of a status slot whose check has not failed. Never a position: a
/// dispatch is capped at [`MAX_GRID_SIZE`] threads.
const NO_FAILURE: u32 = u32::MAX;

/// Locks state that a panic elsewhere may have poisoned. Whatever is behind
/// these locks is only changed by complete steps, so it is always usable.
fn lock<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn backend(ordinal: usize) -> &'static dyn BackendOps {
    static BACKENDS: OnceLock<Mutex<HashMap<usize, &'static MetalBackend>>> = OnceLock::new();
    *lock(BACKENDS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| Box::leak(Box::new(MetalBackend { ordinal })))
}

/// Whether `ordinal` can initialize the complete Metal context used by real
/// backend operations. This deliberately goes through [`context`] so the
/// result is cached with normal backend initialization, including runtime
/// shader compilation and command-queue creation.
pub(crate) fn is_available(ordinal: usize) -> bool {
    context(ordinal).is_ok()
}

fn context(ordinal: usize) -> Result<Arc<Context>> {
    static CONTEXTS: OnceLock<ContextRegistry> = OnceLock::new();
    let value = lock(CONTEXTS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| create_context(ordinal))
        .clone();
    value.map_err(|msg| Error::Backend {
        op: "metal_device",
        msg,
    })
}

fn create_context(ordinal: usize) -> std::result::Result<Arc<Context>, String> {
    autoreleasepool(|_| {
        let devices = MTLCopyAllDevices();
        #[cfg(test)]
        let index = crate::backend::faults::physical_ordinal(ordinal);
        #[cfg(not(test))]
        let index = ordinal;
        let raw: MetalDevice = (index < devices.len())
            .then(|| devices.objectAtIndex(index))
            .ok_or_else(|| {
                format!("invalid Metal device ordinal {ordinal}; no such device is available")
            })?
            .into();
        // Every Apple-silicon Mac. Intel Macs and virtual machines are not in
        // this family and may accept a shader they cannot run, so they also get
        // the language version that keeps the newer atomics out.
        let apple7 = raw.supportsFamily(MTLGPUFamily::Apple7);
        let options = MTLCompileOptions::new();
        if !apple7 {
            options.setLanguageVersion(MTLLanguageVersion::Version2_3);
        }
        let source = NSString::from_str(SOURCE);
        let library: MetalLibrary = raw
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| format!("runtime shader compilation failed: {e}"))?
            .into();
        let queue: MetalCommandQueue = raw
            .newCommandQueue()
            .ok_or_else(|| "Metal failed to create a command queue".to_owned())?
            .into();
        Ok(Arc::new(Context {
            ordinal,
            raw,
            queue,
            library,
            simdgroup_matrix: apple7,
            pipelines: Mutex::new(HashMap::new()),
            submission: Mutex::new(Submission::default()),
            pool: Mutex::new(BufferPool::default()),
            #[cfg(test)]
            counters: Instrumentation::default(),
            #[cfg(test)]
            allocation_fault: Fault::default(),
            #[cfg(test)]
            creation_fault: Fault::default(),
            #[cfg(test)]
            command_fault: Fault::default(),
        }))
    })
}

impl MetalStorage {
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn device(&self) -> Device {
        Device::Metal(self.context.ordinal)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Report what was found out by a read of this storage, for which the queue
    /// was [`drain`]ed: its own failure, or else the first one of the device.
    fn check(&self, mut drained: MutexGuard<'_, Submission>) -> Result<()> {
        if let Some(failure) = self.health.failure.get() {
            return Err(deferred::report(&**failure));
        }
        if READS_REPORT_FOR_THE_DEVICE {
            return drained.failures.report_first();
        }
        Ok(())
    }
}

/// `ordinal` is the Metal device the caller is running on, and is what a
/// non-Metal view is reported against: `view.device()` describes the storage
/// that is *present*, so using it on both sides of the mismatch would print
/// "expected cpu, got cpu" and never name the backend actually asked for.
fn metal_storage<'a>(op: &'static str, ordinal: usize, view: View<'a>) -> Result<&'a MetalStorage> {
    match view.storage() {
        Storage::Metal(storage) => Ok(storage),
        _ => Err(Error::device_mismatch(
            op,
            Device::Metal(ordinal),
            view.device(),
        )),
    }
}

fn check_context(op: &'static str, context: &Arc<Context>, views: &[View<'_>]) -> Result<()> {
    for view in views {
        let storage = metal_storage(op, context.ordinal, *view)?;
        if !Arc::ptr_eq(context, &storage.context) {
            return Err(Error::DeviceMismatch {
                op,
                expected: Device::Metal(context.ordinal),
                got: storage.device(),
            });
        }
    }
    Ok(())
}

fn unsupported(op: &'static str, view: View<'_>) -> Error {
    Error::Unsupported {
        op,
        device: view.device(),
        dtype: view.dtype(),
    }
}

fn supported_dtype(op: &'static str, dtype: DType, device: Device) -> Result<()> {
    if matches!(dtype, DType::F16 | DType::F32 | DType::I64 | DType::Bool) {
        Ok(())
    } else {
        Err(Error::Unsupported { op, device, dtype })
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

fn byte_len(dtype: DType, len: usize) -> Result<u64> {
    let size = element_size(dtype);
    let bytes = len
        .max(1)
        .checked_mul(size)
        .ok_or_else(|| Error::InvalidArg {
            op: "metal_allocate",
            msg: format!("buffer byte length overflows usize for {len} {dtype} elements"),
        })?;
    u64::try_from(bytes).map_err(|_| Error::InvalidArg {
        op: "metal_allocate",
        msg: format!("buffer byte length {bytes} exceeds u64::MAX"),
    })
}

/// Caching allocator for Metal buffers, keyed by byte size.
///
/// A buffer is reusable only when the pool holds the sole `Arc` reference.
/// Tensors, open command buffers, and pending validation work hold clones while
/// the GPU may still access it. Reusing a buffer based only on tensor lifetime
/// could let a new operation overwrite an in-flight result.
///
/// Buffers stay cached, so the pool grows to the peak footprint of each size
/// class.
#[derive(Default)]
struct BufferPool {
    by_size: HashMap<u64, Vec<Arc<MetalBuffer>>>,
}

impl BufferPool {
    /// A size-classed buffer at least `bytes` long, recycled if one is idle, or
    /// `None` if the device is out of memory.
    fn take(&mut self, context: &Context, bytes: u64) -> Result<Option<Arc<MetalBuffer>>> {
        let limit = context.raw.maxBufferLength() as u64;
        if bytes > limit {
            return Err(Error::InvalidArg {
                op: "metal_allocate",
                msg: format!(
                    "a buffer of {bytes} bytes exceeds this device's maxBufferLength of {limit}"
                ),
            });
        }
        let alignment = if bytes <= 1 << 20 { 256 } else { 4096 };
        let class = bytes.next_multiple_of(alignment).min(limit);
        let slots = self.by_size.entry(class).or_default();
        if let Some(idle) = slots.iter().find(|buffer| Arc::strong_count(buffer) == 1) {
            return Ok(Some(Arc::clone(idle)));
        }
        let buffer = context.new_buffer(class).map(Arc::new);
        slots.extend(buffer.clone());
        Ok(buffer)
    }

    /// Give up what is cached but idle.
    fn release_idle(&mut self) {
        for slots in self.by_size.values_mut() {
            slots.retain(|buffer| Arc::strong_count(buffer) > 1);
        }
    }
}

fn out_of_memory(bytes: u64) -> Error {
    Error::Backend {
        op: "metal_allocate",
        msg: format!("the device could not allocate a buffer of {bytes} bytes"),
    }
}

impl Context {
    /// `None` if the device is out of memory.
    fn new_buffer(&self, bytes: u64) -> Option<MetalBuffer> {
        #[cfg(test)]
        if self.allocation_fault.strikes() {
            return None;
        }
        self.raw
            .newBufferWithLength_options(bytes as usize, MTLResourceOptions::StorageModeShared)
            .map(MetalBuffer::from)
    }

    /// Whether one of the latest dispatches computed `result` from `source`. A
    /// `false` may only mean that it was longer ago.
    fn just_linked(&self, source: &Health, result: &Health) -> bool {
        const LATEST: usize = 8;
        let submission = lock(&self.submission);
        submission.open.as_ref().is_some_and(|open| {
            let edges = open.journal.edges.iter().rev().take(LATEST);
            edges
                .into_iter()
                .any(|edge| Arc::ptr_eq(&edge.source, source) && Arc::ptr_eq(&edge.result, result))
        })
    }

    /// Record that each `result` is only as valid as its `source`, where that
    /// does not follow from the operands of a dispatch.
    ///
    /// Everything encoded so far is in the newest command buffer or an earlier
    /// one, so its journal settles the pairs late enough.
    fn link<const N: usize>(&self, pairs: [(&Health, &Health); N]) {
        let mut submission = lock(&self.submission);
        let Submission {
            open,
            pending,
            failures,
            ..
        } = &mut *submission;
        let journal = match open {
            Some(open) => Some(&mut open.journal),
            None => pending.back_mut().map(|pending| &mut pending.journal),
        };
        let Some(journal) = journal else {
            for (source, result) in pairs {
                pass_on(source.failure.get(), result, failures);
            }
            return;
        };
        for (source, result) in pairs {
            journal.depend(source, result, false);
        }
        let full = journal.edges.len() >= MAX_EDGES;
        submission.metadata += N;
        if full && submission.open.is_some() || submission.metadata >= MAX_METADATA {
            autoreleasepool(|_| {
                commit_open(self, &mut submission);
                reap(&mut submission);
                while submission.metadata >= MAX_METADATA {
                    wait(self, &mut submission, 1);
                }
            });
        }
    }
}

/// Mark `result` as spoiled by `failure`, unless it already is by another. A
/// failure is one to report from the first result it spoils: a bounds check that
/// only failed because its operands had never does.
fn pass_on(failure: Option<&Failure>, result: &Health, failures: &mut Unreported<Cause>) {
    let Some(failure) = failure else {
        return;
    };
    let spoiled = result.failure.set(Arc::clone(failure)).is_ok();
    if spoiled && !failure.spoiled.swap(true, Ordering::Relaxed) {
        failures.push(failure);
    }
}

/// Wait for work in flight and give up what is idle then, which may be all that
/// is missing. The caller must not be encoding.
fn reclaim(context: &Context) {
    drop(drain(context));
    lock(&context.pool).release_idle();
}

fn allocate(context: &Arc<Context>, dtype: DType, len: usize) -> Result<MetalStorage> {
    let bytes = byte_len(dtype, len)?;
    let mut buffer = lock(&context.pool).take(context, bytes)?;
    if buffer.is_none() {
        reclaim(context);
        buffer = lock(&context.pool).take(context, bytes)?;
    }
    let buffer = buffer.ok_or_else(|| out_of_memory(bytes))?;
    Ok(MetalStorage {
        buffer,
        dtype,
        len,
        context: Arc::clone(context),
        health: Health::default(),
    })
}

/// A cache key identifying one compiled shader.
///
/// The key is built from `Copy` parts rather than the shader's name string so
/// that a cache **hit** — the overwhelmingly common case, once a model is
/// warm — costs no allocation. Formatting `"reduce_f32"` on every dispatch put
/// a heap allocation on the hot path of a backend whose whole problem is
/// per-op overhead; the MSL name is now built only on a miss.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PipelineKey {
    /// A shader whose name is fixed (`validate_indices`, the copy kernels).
    Named(&'static str),
    /// A dtype-specialized family: `("reduce", F32)` names `reduce_f32`.
    Typed(&'static str, DType),
    /// `cast_{from}_to_{to}`.
    Cast(DType, DType),
}

impl PipelineKey {
    /// The Metal function name this key selects. Only called on a cache miss.
    fn shader_name(self) -> String {
        match self {
            PipelineKey::Named(name) => name.to_owned(),
            PipelineKey::Typed(base, dtype) => format!("{base}_{}", suffix(dtype)),
            PipelineKey::Cast(from, to) => {
                format!("cast_{}_to_{}", suffix(from), suffix(to))
            }
        }
    }
}

/// The pipeline for a dtype-specialized shader family.
fn pipeline_typed(
    context: &Context,
    base: &'static str,
    dtype: DType,
) -> Result<Arc<MetalPipeline>> {
    pipeline(context, PipelineKey::Typed(base, dtype))
}

fn pipeline(context: &Context, key: PipelineKey) -> Result<Arc<MetalPipeline>> {
    let mut pipelines = lock(&context.pipelines);
    if let Some(pipeline) = pipelines.get(&key) {
        return Ok(Arc::clone(pipeline));
    }
    let name = key.shader_name();
    let pipeline = autoreleasepool(|_| {
        let name = NSString::from_str(&name);
        let function =
            context
                .library
                .newFunctionWithName(&name)
                .ok_or_else(|| Error::Backend {
                    op: "metal_pipeline",
                    msg: format!("Metal shader function {name:?} was not found"),
                })?;
        context
            .raw
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Backend {
                op: "metal_pipeline",
                msg: e.to_string(),
            })
    })?;
    let pipeline = Arc::new(MetalPipeline::from(pipeline));
    pipelines.insert(key, Arc::clone(&pipeline));
    drop(pipelines);
    Ok(pipeline)
}

/// Settle the command buffers that have completed, without waiting for others.
fn reap(submission: &mut Submission) {
    #[cfg(test)]
    if submission.held {
        return;
    }
    let completed = submission.pending.iter().take_while(|pending| {
        let status = pending.command.status();
        status == MTLCommandBufferStatus::Completed || status == MTLCommandBufferStatus::Error
    });
    let completed = completed.count();
    settle(submission, completed);
}

/// Wait for the oldest `count` command buffers and settle them.
#[cfg_attr(not(test), allow(unused_variables))]
fn wait(context: &Context, submission: &mut Submission, count: usize) {
    for pending in submission.pending.iter().take(count) {
        #[cfg(test)]
        context.counters.waits.fetch_add(1, Ordering::Relaxed);
        pending.command.waitUntilCompleted();
    }
    settle(submission, count);
}

/// Take the oldest `count` pending command buffers, which have completed, and
/// mark every result that they show to be invalid.
fn settle(submission: &mut Submission, count: usize) {
    // From the first failure on. Results are looked at without this lock.
    let mut publishing = None;
    for _ in 0..count {
        let Some(done) = submission.pending.pop_front() else {
            break;
        };
        submission.metadata -= done.journal.metadata;
        let failure = command_failure(&done);
        if failure.is_some() {
            publishing.get_or_insert_with(Publishing::begin);
        }
        for (slot, check) in done.journal.checks.iter().enumerate() {
            // A check that did not run has not passed.
            let failed = || check.failure(done.journal.status.as_ref(), slot);
            if let Some(failure) = failure.clone().or_else(failed) {
                publishing.get_or_insert_with(Publishing::begin);
                let _ = check.verdict.failure.set(failure);
            }
        }
        match failure {
            None => {
                for edge in &done.journal.edges {
                    pass_on(
                        edge.source.failure.get(),
                        &edge.result,
                        &mut submission.failures,
                    );
                }
            }
            Some(failure) => {
                settle_lost(&done.journal.edges, &failure, &mut submission.failures);
            }
        }
    }
    if publishing.is_some() {
        submission.foresee();
    }
}

/// Settle the edges of a command buffer that failed. A result reports its first
/// operand that is invalid, and only if there is none that it was lost itself. So
/// that is decided when the result is first used, or at the end.
fn settle_lost(edges: &[Edge], failure: &Failure, failures: &mut Unreported<Cause>) {
    let mut lost = HashSet::new();
    for edge in edges {
        if lost.contains(&Arc::as_ptr(&edge.source)) {
            pass_on(Some(failure), &edge.source, failures);
        }
        pass_on(edge.source.failure.get(), &edge.result, failures);
        if edge.computed {
            lost.insert(Arc::as_ptr(&edge.result));
        }
    }
    for edge in edges.iter().filter(|edge| edge.computed) {
        pass_on(Some(failure), &edge.result, failures);
    }
    // The device failed, even if everything it computed was invalid already.
    if !failure.spoiled.swap(true, Ordering::Relaxed) {
        failures.push(failure);
    }
}

impl Submission {
    /// Pass what is known by now on to everything outstanding that depends on it.
    /// Needed whenever a failure is new, once for all that were settled together:
    /// what is encoded later gets it from [`Journal::depend`].
    fn foresee(&self) {
        let pending = self.pending.iter().map(|pending| &pending.journal);
        let open = self.open.iter().map(|open| &open.journal);
        for edge in pending.chain(open).flat_map(|journal| &journal.edges) {
            if let Some(failure) = edge.source.known() {
                let _ = edge.result.foreseen.set(Arc::clone(failure));
            }
        }
    }
}

/// Why a completed command buffer did not do its work. Metal reports running out
/// of memory here as well, since it backs a buffer with memory only when used.
fn command_failure(done: &PendingBuffer) -> Option<Failure> {
    #[cfg(test)]
    if done.fail {
        let reason = Reason::Command("injected".to_owned());
        return Some(Cause::new(reason, Reported::default()));
    }
    if done.command.status() != MTLCommandBufferStatus::Error {
        return None;
    }
    let reason = done.command.error().map_or_else(
        || "no reason given".to_owned(),
        |error| error.localizedDescription().to_string(),
    );
    let msg = format!("a Metal command buffer failed: {reason}");
    Some(Cause::new(Reason::Command(msg), Reported::default()))
}

impl Check {
    /// What this check, in `slot` of a completed command buffer, found.
    fn failure(&self, status: Option<&Arc<MetalBuffer>>, slot: usize) -> Option<Failure> {
        // SAFETY: a check is given a slot of its command buffer's status buffer,
        // which has one for each of them. The command buffer has completed and
        // was the only one to use it.
        let position = unsafe { status?.contents().cast::<u32>().add(slot).read() };
        if position == NO_FAILURE {
            return None;
        }
        let at = storage_index(&self.layout, position as usize);
        // SAFETY: `position` is a logical index the kernel read through this
        // same layout, so `at` is in bounds of the retained `i64` buffer, which
        // no completed or future command writes.
        let index = unsafe { self.indices.contents().cast::<i64>().add(at).read() };
        let reason = Reason::Index {
            op: self.op,
            index,
            axis: self.axis,
            size: self.bound,
        };
        Some(Cause::new(reason, self.reported.clone()))
    }
}

impl OpenBuffer {
    fn new(context: &Context) -> Result<OpenBuffer> {
        let refused = |what: &str| Error::Backend {
            op: "metal_command",
            msg: format!("Metal could not create a {what}"),
        };
        #[cfg(test)]
        if context.creation_fault.strikes() {
            return Err(refused("command buffer"));
        }
        let command = context.queue.commandBuffer();
        let command = command.ok_or_else(|| refused("command buffer"))?;
        let encoder = command.computeCommandEncoder();
        let encoder = encoder.ok_or_else(|| refused("compute command encoder"))?;
        Ok(OpenBuffer {
            command: command.into(),
            encoder: encoder.into(),
            resources: Vec::with_capacity(4 * COMMIT_THRESHOLD),
            journal: Journal {
                edges: Vec::with_capacity(4 * COMMIT_THRESHOLD),
                ..Journal::default()
            },
            dispatches: 0,
        })
    }
}

/// Add dispatches to the open command buffer, starting one if there is none, and
/// commit it once it is full. This also settles what has completed since.
fn with_open(context: &Context, record: impl FnOnce(&mut OpenBuffer) -> Result<()>) -> Result<()> {
    autoreleasepool(|_| {
        // The lock must stay held for the whole encode-and-maybe-commit
        // sequence below, not just the first use; there is nothing to tighten.
        #[allow(clippy::significant_drop_tightening)]
        let mut submission = lock(&context.submission);
        reap(&mut submission);
        let open = match &mut submission.open {
            Some(open) => open,
            none => none.insert(OpenBuffer::new(context)?),
        };
        record(open)?;
        if open.dispatches >= COMMIT_THRESHOLD {
            commit_open(context, &mut submission);
        }
        Ok(())
    })
}

#[cfg_attr(not(test), allow(unused_variables))]
fn commit_open(context: &Context, submission: &mut Submission) {
    if let Some(open) = submission.open.take() {
        #[cfg(test)]
        {
            context.counters.commits.fetch_add(1, Ordering::Relaxed);
            observe_max(&context.counters.max_dispatches_per_buffer, open.dispatches);
        }
        open.encoder.endEncoding();
        open.command.commit();
        submission.pending.push_back(PendingBuffer {
            command: open.command,
            _resources: open.resources,
            journal: open.journal,
            #[cfg(test)]
            fail: context.command_fault.strikes(),
        });
        #[cfg(test)]
        observe_max(&context.counters.max_pending, submission.pending.len());
    }
}

/// Encode one thread for each of `len` elements. See [`encode_threadgroups`].
fn encode(
    context: &Context,
    pipeline: &MetalPipelineRef,
    len: usize,
    reads: &[&MetalStorage],
    writes: &[&MetalStorage],
    set_args: impl FnOnce(&MetalEncoderRef),
) -> Result<()> {
    if len == 0 {
        // The result is still only as good as what it would be computed from.
        for write in writes {
            for read in reads {
                context.link([(&read.health, &write.health)]);
            }
        }
        return Ok(());
    }
    let (groups, threads) = line_of_threads(pipeline, len)?;
    encode_threadgroups(context, pipeline, groups, threads, reads, writes, set_args)
}

/// The threadgroups that hold `len` threads.
fn line_of_threads(pipeline: &MetalPipelineRef, len: usize) -> Result<(MTLSize, MTLSize)> {
    if len > MAX_GRID_SIZE {
        return Err(Error::InvalidArg {
            op: "metal_dispatch",
            msg: format!("grid size {len} exceeds u32::MAX"),
        });
    }
    let line = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let group = threads_per_group(pipeline);
    Ok((line(len.div_ceil(group)), line(group)))
}

/// Encode one dispatch. `reads` and `writes` are the storages the shader uses,
/// both to keep them alive until it has run and because a failure behind any of
/// `reads` invalidates all of `writes`. The first failed one is what they report,
/// so `reads` is in operand order.
fn encode_threadgroups(
    context: &Context,
    pipeline: &MetalPipelineRef,
    groups: MTLSize,
    threads: MTLSize,
    reads: &[&MetalStorage],
    writes: &[&MetalStorage],
    set_args: impl FnOnce(&MetalEncoderRef),
) -> Result<()> {
    with_open(context, |open| {
        open.dispatch(context, pipeline, groups, threads, set_args);
        let used = reads.iter().chain(writes);
        open.resources
            .extend(used.map(|storage| Arc::clone(&storage.buffer)));
        for write in writes {
            for read in reads {
                open.journal.depend(&read.health, &write.health, true);
            }
        }
        Ok(())
    })
}

impl OpenBuffer {
    #[cfg_attr(not(test), allow(unused_variables))]
    fn dispatch(
        &mut self,
        context: &Context,
        pipeline: &MetalPipelineRef,
        groups: MTLSize,
        threads: MTLSize,
        set_args: impl FnOnce(&MetalEncoderRef),
    ) {
        self.encoder.setComputePipelineState(pipeline);
        set_args(&self.encoder);
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
        self.dispatches += 1;
        #[cfg(test)]
        {
            context.counters.dispatches.fetch_add(1, Ordering::Relaxed);
            crate::backend::conformance::coverage::note(|| tests::kernel_name(context, pipeline));
        }
    }
}

/// Threads per threadgroup this shader should be dispatched with.
///
/// The previous rule was `thread_execution_width().min(max_total)`, which on
/// every Apple GPU is `min(32, 1024)` — one SIMD group per threadgroup. That
/// leaves the hardware badly under-occupied: a GPU core interleaves several
/// SIMD groups to hide memory latency, and with one per group it has nothing to
/// switch to. It also multiplies the threadgroup count, and hence the
/// dispatch-side bookkeeping, by 8× against the value below.
///
/// [`TARGET_THREADS_PER_GROUP`] is preferred over the 1024-thread maximum
/// because a large group raises register pressure and can *reduce* the number
/// of groups resident per core. The result is rounded down to a whole number of
/// SIMD groups so no partial group is dispatched, and is never zero.
fn threads_per_group(pipeline: &MetalPipelineRef) -> usize {
    let width = pipeline.threadExecutionWidth().max(1);
    let max = pipeline.maxTotalThreadsPerThreadgroup().max(width);
    let target = TARGET_THREADS_PER_GROUP.min(max);
    (target / width).max(1) * width
}

/// Commit the open command buffer, wait for every submitted one, and settle them
/// all. This is the host boundary: afterwards the [`Health`] of every storage
/// that existed before the call is final.
fn drain(context: &Context) -> MutexGuard<'_, Submission> {
    // Keep submission serialization through the wait. Otherwise another host
    // reader can take this reader's pending buffers and return before the
    // commands producing its storage have completed.
    let mut submission = lock(&context.submission);
    autoreleasepool(|_| {
        commit_open(context, &mut submission);
        let all = submission.pending.len();
        wait(context, &mut submission, all);
    });
    submission
}

/// The rows of `width` elements that `layout` holds.
fn rows_of(op: &'static str, layout: &Layout, width: usize) -> Result<usize> {
    let rows = layout.num_elements().checked_div(width);
    rows.ok_or_else(|| Error::InvalidArg {
        op,
        msg: "last-axis width must be non-zero".to_owned(),
    })
}

fn checked_product(op: &'static str, values: impl IntoIterator<Item = usize>) -> Result<usize> {
    values.into_iter().try_fold(1usize, |product, value| {
        product.checked_mul(value).ok_or_else(|| Error::InvalidArg {
            op,
            msg: "output element count overflows usize".to_owned(),
        })
    })
}

fn set_bytes<T>(encoder: &MetalEncoderRef, index: u64, values: &[T]) {
    if values.is_empty() {
        // A rank-0 layout or an unbatched matmul. The shader reads none of it,
        // but Metal requires every declared argument to be bound.
        return set_bytes(encoder, index, &[0u64]);
    }
    let bytes = NonNull::new(values.as_ptr().cast::<c_void>().cast_mut())
        .expect("slice pointers are non-null");
    // SAFETY: `bytes` is valid for the supplied length and Metal copies it
    // before returning. Call sites use indices declared by the selected shader.
    unsafe {
        encoder.setBytes_length_atIndex(bytes, std::mem::size_of_val(values), index as usize);
    }
}

/// Pass a dims or strides slice as the shader's `ulong` array.
fn set_words(encoder: &MetalEncoderRef, index: u64, values: &[usize]) {
    let words: Vec<u64> = values.iter().map(|&value| value as u64).collect();
    set_bytes(encoder, index, &words);
}

fn layout_args(encoder: &MetalEncoderRef, start: u64, layout: &Layout) {
    const INLINE_RANK: usize = 8;
    if layout.rank() <= INLINE_RANK {
        let mut dims = [0u64; INLINE_RANK];
        let mut strides = [0u64; INLINE_RANK];
        for (slot, &value) in dims.iter_mut().zip(layout.dims()) {
            *slot = value as u64;
        }
        for (slot, &value) in strides.iter_mut().zip(layout.strides()) {
            *slot = value as u64;
        }
        set_bytes(encoder, start, &dims[..layout.rank()]);
        set_bytes(encoder, start + 1, &strides[..layout.rank()]);
    } else {
        let dims: Vec<u64> = layout.dims().iter().map(|&v| v as u64).collect();
        let strides: Vec<u64> = layout.strides().iter().map(|&v| v as u64).collect();
        set_bytes(encoder, start, &dims);
        set_bytes(encoder, start + 1, &strides);
    }
    set_bytes(encoder, start + 2, &[layout.rank() as u32]);
    set_bytes(encoder, start + 3, &[layout.offset() as u64]);
}

/// The host twin of the shader's `view_offset`.
fn storage_index(layout: &Layout, mut logical: usize) -> usize {
    let mut at = layout.offset();
    for (&dim, &stride) in layout.dims().iter().zip(layout.strides()).rev() {
        at += logical % dim * stride;
        logical /= dim;
    }
    at
}

fn is_row_major(layout: &Layout) -> bool {
    let mut expected = 1;
    for (&dim, &stride) in layout.dims().iter().zip(layout.strides()).rev() {
        if stride != expected {
            return false;
        }
        let Some(next) = expected.checked_mul(dim) else {
            return false;
        };
        expected = next;
    }
    true
}

fn copy_name(dtype: DType, into: bool) -> &'static str {
    match (dtype, into) {
        (DType::F16, false) => "copy_f16",
        (DType::F32, false) => "copy_f32",
        (DType::I64, false) => "copy_i64",
        (DType::Bool, false) => "copy_bool",
        (DType::F16, true) => "copy_into_f16",
        (DType::F32, true) => "copy_into_f32",
        (DType::I64, true) => "copy_into_i64",
        (DType::Bool, true) => "copy_into_bool",
        _ => unreachable!("dtype validated before copy pipeline lookup"),
    }
}

fn suffix(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "f16",
        DType::F32 => "f32",
        DType::I64 => "i64",
        DType::Bool => "bool",
        DType::BF16 | DType::F64 => unreachable!("unsupported Metal dtype"),
    }
}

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
        // No Metal shader; `unary` declines it before reaching here.
        UnaryOp::Softplus => unreachable!("guarded by the caller"),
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
    supported_dtype(op, first.dtype(), first.device())?;
    Ok(first.dtype())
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

fn validate_fused_optimizer_views(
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
    for (index, &input) in inputs.iter().enumerate() {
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

/// Encode the bounds check of `indices` against an axis of `bound` elements and
/// return where its verdict will be, for [`Context::link`] to pass on to whatever
/// is computed through them. The caller has run `check_context`.
fn validate_indices(
    op: &'static str,
    ordinal: usize,
    indices: View<'_>,
    axis: usize,
    bound: usize,
) -> Result<Health> {
    let verdict = Health::default();
    let len = indices.layout().num_elements();
    if len == 0 {
        return Ok(verdict);
    }
    let context = context(ordinal)?;
    let input = metal_storage(op, ordinal, indices)?;
    let pipe = pipeline(&context, PipelineKey::Named("validate_indices"))?;
    let (groups, threads) = line_of_threads(&pipe, len)?;
    let (op, reported) = PublicCall::current(op);
    let lacks_status = Cell::new(false);
    let encode = || {
        with_open(&context, |open| {
            let slot = open.journal.checks.len();
            let status = match &open.journal.status {
                Some(status) => Arc::clone(status),
                None => match new_status(&context)? {
                    Some(status) => status,
                    None => {
                        lacks_status.set(true);
                        return Ok(());
                    }
                },
            };
            lacks_status.set(false);
            open.dispatch(&context, &pipe, groups, threads, |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&status), (slot * size_of::<u32>()) as u64);
                layout_args(encoder, 2, indices.layout());
                set_bytes(encoder, 6, &[len as u64]);
                set_bytes(encoder, 7, &[bound as u64]);
            });
            open.journal.status = Some(status);
            open.journal.checks.push(Check {
                op,
                reported: reported.clone(),
                axis,
                bound,
                indices: Arc::clone(&input.buffer),
                layout: indices.layout().clone(),
                verdict: Arc::clone(&verdict),
            });
            Ok(())
        })
    };
    encode()?;
    if lacks_status.get() {
        reclaim(&context);
        encode()?;
    }
    if lacks_status.get() {
        return Err(out_of_memory(STATUS_BYTES));
    }
    Ok(verdict)
}

const STATUS_BYTES: u64 = (COMMIT_THRESHOLD * size_of::<u32>()) as u64;

/// Status slots for the checks of one command buffer, or `None` if the device is
/// out of memory. Each check is a dispatch, so there is a slot for every dispatch
/// the command buffer may hold.
fn new_status(context: &Context) -> Result<Option<Arc<MetalBuffer>>> {
    let Some(status) = lock(&context.pool).take(context, STATUS_BYTES)? else {
        return Ok(None);
    };
    // SAFETY: a shared buffer of at least this many `u32`s that no command
    // buffer is using, or the pool would not have handed it out.
    unsafe {
        std::slice::from_raw_parts_mut(status.contents().cast::<u32>().as_ptr(), COMMIT_THRESHOLD)
    }
    .fill(NO_FAILURE);
    Ok(Some(status))
}

fn output_for(context: &Arc<Context>, dtype: DType, len: usize) -> Result<MetalStorage> {
    allocate(context, dtype, len)
}

/// The output element count of a reduction of `layout` over `axis`: the product
/// of every *other* dimension.
///
/// Deliberately a product rather than `num_elements() / dims()[axis]`: an empty
/// reduction axis makes that division by zero, which panics instead of
/// returning the reduction's identity the way the CPU backend does. Empty axes
/// are reachable (`narrow(axis, i, 0)`, an empty batch), and `sum` over one is
/// legal.
fn reduced_len(layout: &Layout, axis: usize) -> usize {
    layout
        .dims()
        .iter()
        .enumerate()
        .filter(|&(a, _)| a != axis)
        .map(|(_, dim)| dim)
        .product()
}

fn encode_binary(
    backend: &MetalBackend,
    name: &'static str,
    lhs: View<'_>,
    rhs: View<'_>,
    output_dtype: DType,
    code: u32,
) -> Result<Storage> {
    let dtype = same_dtype(name, &[lhs, rhs])?;
    let context = context(backend.ordinal)?;
    check_context(name, &context, &[lhs, rhs])?;
    let a = metal_storage(name, backend.ordinal, lhs)?;
    let b = metal_storage(name, backend.ordinal, rhs)?;
    let output = output_for(&context, output_dtype, lhs.layout().num_elements())?;
    let pipe = pipeline_typed(&context, name, dtype)?;
    encode(
        &context,
        &pipe,
        output.len,
        &[a, b],
        &[&output],
        |encoder| {
            encoder.set_buffer(0, Some(&a.buffer), 0);
            encoder.set_buffer(1, Some(&b.buffer), 0);
            encoder.set_buffer(2, Some(&output.buffer), 0);
            layout_args(encoder, 3, lhs.layout());
            layout_args(encoder, 7, rhs.layout());
            set_bytes(encoder, 11, &[output.len as u64]);
            set_bytes(encoder, 12, &[code]);
            set_bytes(
                encoder,
                13,
                &[u32::from(
                    lhs.layout().is_contiguous() && rhs.layout().is_contiguous(),
                )],
            );
        },
    )?;
    Ok(Storage::Metal(output))
}

/// Whether one thread computes a whole line of this reduction, one element after
/// the other, however long it is. Threads share the lines of the others from 64
/// elements on.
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
    let mut batch = vec![0u64; rank];
    let mut lhs_batch = vec![0u64; rank];
    let mut rhs_batch = vec![0u64; rank];
    for axis in 0..rank {
        let li = (axis + lb.len()).checked_sub(rank);
        let ri = (axis + rb.len()).checked_sub(rank);
        let ld = li.map_or(1, |i| lb[i]);
        let rd = ri.map_or(1, |i| rb[i]);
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
            .filter(|&i| lb[i] != 1)
            .map_or(0, |i| lhs.strides()[i] as u64);
        rhs_batch[axis] = ri
            .filter(|&i| rb[i] != 1)
            .map_or(0, |i| rhs.strides()[i] as u64);
    }
    // Fold batch axes the rhs is broadcast over into the rows when the lhs
    // walks them as one run: `[B, S, D] @ [D, E]`, every `Linear`, is a single
    // `[B * S, D]` product rather than `B` small ones.
    let mut rows = m as u64;
    let mut row_stride = lhs.strides()[lr - 2] as u64;
    while let (Some(&dim), Some(&step), Some(&0)) =
        (batch.last(), lhs_batch.last(), rhs_batch.last())
    {
        if dim != 1 {
            if rows == 1 {
                row_stride = step;
            } else if step != rows * row_stride {
                break;
            }
            rows *= dim;
        }
        batch.pop();
        lhs_batch.pop();
        rhs_batch.pop();
    }
    let batches = batch.iter().try_fold(1usize, |count, &dim| {
        count
            .checked_mul(dim as usize)
            .ok_or_else(|| Error::InvalidArg {
                op: "matmul",
                msg: "broadcast batch size overflows usize".to_owned(),
            })
    })?;
    let len = batches
        .checked_mul(rows as usize)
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
            rows,
            k as u64,
            n as u64,
            lhs.offset() as u64,
            rhs.offset() as u64,
            row_stride,
            lhs.strides()[lr - 1] as u64,
            rhs.strides()[rr - 2] as u64,
            rhs.strides()[rr - 1] as u64,
        ],
        batches,
        len,
    })
}

/// The arguments of the `conv_gemm` shader: a convolution or one of its
/// gradients as `out[batch] = lhs @ unfold(rhs[batch])`.
///
/// With `W` the weight, `X` the input, `G` the output cotangent, and a row of the
/// unfolded matrix per element that one output element sums over:
///
/// ```text
/// output[n][oc, (oh, ow)]          = W[oc, (ic, kh, kw)] @ X[n] unfolded
/// input_grad[n][ic, (ih, iw)]      = W[ic, (oc, kh, kw)] @ G[n] unfolded
/// weight_grad[oc, (ic, kh, kw)]    = G[oc, (n, oh, ow)]  @ X unfolded
/// ```
///
/// The CPU's `im2col` writes the unfolded matrix out. Here it would be the image
/// `kernel_h * kernel_w` times over, so each threadgroup instead computes the
/// tile it is about to multiply. That leaves two pieces of scratch memory: up to
/// [`PARTIAL_GROUPS`] tiles of partial weight gradients, and a dense copy of
/// `lhs` if its last two axes are not dense. The input gradient likewise reads
/// the cotangent through the inverse window rather than folding a product back.
/// Every output element is summed in F32, in an order that only depends on the
/// shapes, and rounded once.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvProduct {
    lhs_offset: u64,
    rhs_offset: u64,
    rhs_batch: u64,
    lhs_row: u32,
    lhs_outer: u32,
    rhs_depth: u32,
    rhs_col: u32,
    rhs_y: u32,
    rhs_x: u32,
    m: u32,
    k: u32,
    n: u32,
    /// Depth of the partial product each threadgroup layer computes, or zero if
    /// a layer is a batch item.
    split: u32,
    depth_grid: [u32; 2],
    col_grid: [u32; 2],
    depth_step: [i32; 2],
    col_step: [i32; 2],
    origin: [i32; 2],
    size: [i32; 2],
    divisor: [i32; 2],
}

impl ConvProduct {
    /// The product for `op`, or `None` if a count, or a distance within an
    /// operand, is past the shader's 32 bits. `lhs` must be dense along its last
    /// two axes.
    fn new(
        op: ConvOp,
        geometry: &Conv2dGeometry,
        params: &Conv2dParams,
        lhs: &Layout,
        rhs: &Layout,
    ) -> Option<ConvProduct> {
        let count = |sizes: &[usize]| {
            let product = sizes
                .iter()
                .try_fold(1usize, |n, &size| n.checked_mul(size))?;
            i32::try_from(product).ok().map(|product| product as u32)
        };
        let pair = |(h, w): (usize, usize)| Some([count(&[h])? as i32, count(&[w])? as i32]);
        let [batch, ci, h, w] = geometry.input_dims();
        let [co, _, kh, kw] = geometry.weight_dims();
        let [_, _, oh, ow] = geometry.output_dims();
        let (step, tap, pad) = (
            pair(params.stride)?,
            pair(params.dilation)?,
            pair(params.padding)?,
        );
        // The padded image bounds every coordinate the shader adds up, and the
        // span of an operand every distance.
        pair((
            h.checked_add(2 * params.padding.0)?,
            w.checked_add(2 * params.padding.1)?,
        ))?;
        for layout in [lhs, rhs] {
            let mut axes = layout.dims().iter().zip(layout.strides());
            axes.try_fold(0u32, |span, (&dim, &stride)| {
                span.checked_add(count(&[dim, stride])?)
            })?;
        }
        let [kernel, input, output] = [pair((kh, kw))?, pair((h, w))?, pair((oh, ow))?];
        let unsigned = |grid: [i32; 2]| grid.map(|size| size as u32);
        let common = ConvProduct {
            lhs_offset: lhs.offset() as u64,
            rhs_offset: rhs.offset() as u64,
            rhs_y: rhs.strides()[2] as u32,
            rhs_x: rhs.strides()[3] as u32,
            origin: pad.map(|pad| -pad),
            size: input,
            divisor: [1, 1],
            ..ConvProduct::default()
        };
        let (l, r) = (lhs.strides(), rhs.strides());
        Some(match op {
            ConvOp::Conv2dInputGrad => ConvProduct {
                lhs_row: l[1] as u32,
                lhs_outer: l[0] as u32,
                rhs_batch: r[0] as u64,
                rhs_depth: r[1] as u32,
                m: count(&[ci])?,
                k: count(&[co, kh, kw])?,
                n: count(&[h, w])?,
                depth_grid: unsigned(kernel),
                col_grid: unsigned(input),
                // `source = out * step + tap * dilation - pad`, solved for `out`.
                depth_step: tap.map(|tap| -tap),
                col_step: [1, 1],
                origin: pad,
                size: output,
                divisor: step,
                ..common
            },
            ConvOp::Conv2dWeightGrad => ConvProduct {
                lhs_row: l[1] as u32,
                lhs_outer: l[0] as u32,
                rhs_depth: r[0] as u32,
                rhs_col: r[1] as u32,
                m: count(&[co])?,
                k: count(&[batch, oh, ow])?,
                n: count(&[ci, kh, kw])?,
                depth_grid: unsigned(output),
                col_grid: unsigned(kernel),
                depth_step: step,
                col_step: tap,
                ..common
            },
            _ => ConvProduct {
                lhs_row: l[0] as u32,
                lhs_outer: l[1] as u32,
                rhs_batch: r[0] as u64,
                rhs_depth: r[1] as u32,
                m: count(&[co])?,
                k: count(&[ci, kh, kw])?,
                n: count(&[oh, ow])?,
                depth_grid: unsigned(kernel),
                col_grid: unsigned(output),
                depth_step: tap,
                col_step: step,
                ..common
            },
        })
    }
}

/// Threadgroups a weight gradient is spread over. The weight alone may be a
/// single tile, whose sum over every output position would then run on one GPU
/// core, so the depth is cut into partial products until there are about this
/// many tiles. It also bounds the memory they take to 1 MiB.
const PARTIAL_GROUPS: usize = 256;
/// Least depth of a partial product.
const PARTIAL_DEPTH: usize = 256;

/// Whether a [`ConvProduct`] beats the loops that compute one output element per
/// thread. From a few channels up it does so by 5x and more, for nearly every
/// shape. The exception is an input gradient of few channels, which are rows of
/// a 32-row tile: its loops are the cheapest, and under a stride they also skip
/// the taps that reach no output position, which the product multiplies as
/// zeros. The factor is the measured break-even for a kernel as wide as its
/// stride.
fn product_pays_off(op: ConvOp, geometry: &Conv2dGeometry, params: &Conv2dParams) -> bool {
    let [_, channels, ..] = geometry.input_dims();
    let skipped = params.stride.0.min(params.kernel.0) * params.stride.1.min(params.kernel.1);
    op != ConvOp::Conv2dInputGrad || (channels > 1 && 4 * channels >= skipped)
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

impl MetalBackend {
    fn fused_layer_norm(&self, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        if inputs.len() == 4 {
            if !scalars.is_empty() {
                return Err(Error::InvalidArg {
                    op: "fused_layer_norm_backward_input",
                    msg: "backward accepts no scalars".to_owned(),
                });
            }
            let [grad, xhat, inv_std, weight] = inputs else {
                unreachable!()
            };
            if !matches!(grad.dtype(), DType::F16 | DType::F32)
                || weight.dtype() != grad.dtype()
                || xhat.dtype() != DType::F32
                || inv_std.dtype() != DType::F32
            {
                return Err(unsupported("fused_layer_norm_backward_input", *grad));
            }
            let width = grad.layout().dims()[grad.layout().rank() - 1];
            let rows = rows_of("fused_layer_norm_backward_input", grad.layout(), width)?;
            let context = context(self.ordinal)?;
            check_context("fused_layer_norm_backward_input", &context, inputs)?;
            let g = metal_storage("fused_layer_norm_backward_input", self.ordinal, *grad)?;
            let h = metal_storage("fused_layer_norm_backward_input", self.ordinal, *xhat)?;
            let i = metal_storage("fused_layer_norm_backward_input", self.ordinal, *inv_std)?;
            let w = metal_storage("fused_layer_norm_backward_input", self.ordinal, *weight)?;
            let output = output_for(&context, grad.dtype(), grad.layout().num_elements())?;
            let parallel = width >= 64;
            let pipe = pipeline_typed(
                &context,
                if parallel {
                    "layer_norm_backward_parallel"
                } else {
                    "layer_norm_backward"
                },
                grad.dtype(),
            )?;
            let (reads, writes) = ([g, h, i, w], [&output]);
            let set_args = |encoder: &MetalEncoderRef| {
                encoder.set_buffer(0, Some(&g.buffer), 0);
                encoder.set_buffer(1, Some(&h.buffer), 0);
                encoder.set_buffer(2, Some(&i.buffer), 0);
                encoder.set_buffer(3, Some(&w.buffer), 0);
                encoder.set_buffer(4, Some(&output.buffer), 0);
                layout_args(encoder, 5, grad.layout());
                layout_args(encoder, 9, xhat.layout());
                set_bytes(
                    encoder,
                    13,
                    &inv_std
                        .layout()
                        .strides()
                        .iter()
                        .map(|&v| v as u64)
                        .collect::<Vec<_>>(),
                );
                set_bytes(encoder, 14, &[inv_std.layout().offset() as u64]);
                set_bytes(
                    encoder,
                    15,
                    &weight
                        .layout()
                        .strides()
                        .iter()
                        .map(|&v| v as u64)
                        .collect::<Vec<_>>(),
                );
                set_bytes(encoder, 16, &[weight.layout().offset() as u64]);
                set_bytes(encoder, 17, &[rows as u64]);
                set_bytes(encoder, 18, &[width as u64]);
            };
            if parallel && rows != 0 {
                encode_threadgroups(
                    &context,
                    &pipe,
                    MTLSize {
                        width: rows,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: PARALLEL_REDUCTION_WIDTH,
                        height: 1,
                        depth: 1,
                    },
                    &reads,
                    &writes,
                    set_args,
                )?;
            } else {
                encode(&context, &pipe, rows, &reads, &writes, set_args)?;
            }
            return Ok(vec![Storage::Metal(output)]);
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
        let width = x.layout().dims()[x.layout().rank() - 1];
        let rows = rows_of("fused_layer_norm", x.layout(), width)?;
        let save = scalars.get(1).is_some_and(|&value| value == 1.0);
        let context = context(self.ordinal)?;
        check_context("fused_layer_norm", &context, inputs)?;
        let xv = metal_storage("fused_layer_norm", self.ordinal, *x)?;
        let wv = metal_storage("fused_layer_norm", self.ordinal, *weight)?;
        let bv = metal_storage("fused_layer_norm", self.ordinal, *bias)?;
        let output = output_for(&context, dtype, x.layout().num_elements())?;
        let xhat = output_for(
            &context,
            DType::F32,
            if save { x.layout().num_elements() } else { 1 },
        )?;
        let inv = output_for(&context, DType::F32, if save { rows } else { 1 })?;
        let parallel = width >= 64;
        let pipe = pipeline_typed(
            &context,
            if parallel {
                "layer_norm_parallel"
            } else {
                "layer_norm"
            },
            dtype,
        )?;
        let (reads, writes) = ([xv, wv, bv], [&output, &xhat, &inv]);
        let set_args = |encoder: &MetalEncoderRef| {
            encoder.set_buffer(0, Some(&xv.buffer), 0);
            encoder.set_buffer(1, Some(&wv.buffer), 0);
            encoder.set_buffer(2, Some(&bv.buffer), 0);
            encoder.set_buffer(3, Some(&output.buffer), 0);
            encoder.set_buffer(4, Some(&xhat.buffer), 0);
            encoder.set_buffer(5, Some(&inv.buffer), 0);
            layout_args(encoder, 6, x.layout());
            set_bytes(
                encoder,
                10,
                &weight
                    .layout()
                    .strides()
                    .iter()
                    .map(|&v| v as u64)
                    .collect::<Vec<_>>(),
            );
            set_bytes(encoder, 11, &[weight.layout().offset() as u64]);
            set_bytes(
                encoder,
                12,
                &bias
                    .layout()
                    .strides()
                    .iter()
                    .map(|&v| v as u64)
                    .collect::<Vec<_>>(),
            );
            set_bytes(encoder, 13, &[bias.layout().offset() as u64]);
            set_bytes(encoder, 14, &[rows as u64]);
            set_bytes(encoder, 15, &[width as u64]);
            set_bytes(encoder, 16, &[scalars[0] as f32]);
            set_bytes(encoder, 17, &[u32::from(save)]);
        };
        if parallel && rows != 0 {
            encode_threadgroups(
                &context,
                &pipe,
                MTLSize {
                    width: rows,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: PARALLEL_REDUCTION_WIDTH,
                    height: 1,
                    depth: 1,
                },
                &reads,
                &writes,
                set_args,
            )?;
        } else {
            encode(&context, &pipe, rows, &reads, &writes, set_args)?;
        }
        let mut outputs = vec![Storage::Metal(output)];
        if save {
            outputs.push(Storage::Metal(xhat));
            outputs.push(Storage::Metal(inv));
        }
        Ok(outputs)
    }

    fn fused_sgd(&self, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        if !(inputs.len() == 2 || inputs.len() == 3) || scalars.len() != 3 {
            return Err(Error::InvalidArg {
                op: "fused_sgd_step",
                msg: "expected two or three inputs and three scalars".to_owned(),
            });
        }
        let [lr, momentum, decay] = scalars else {
            unreachable!()
        };
        let dtype = same_dtype("fused_sgd_step", &inputs[..2])?;
        if !matches!(dtype, DType::F16 | DType::F32) {
            return Err(unsupported("fused_sgd_step", inputs[0]));
        }
        if let Some(velocity) = inputs.get(2)
            && velocity.dtype() != DType::F32
        {
            return Err(Error::DTypeMismatch {
                op: "fused_sgd_step",
                expected: DType::F32,
                got: velocity.dtype(),
            });
        }
        validate_fused_optimizer_views("fused_sgd_step", inputs, 2)?;
        // The same range check CPU and CUDA apply. Without it a NaN `lr` or an
        // out-of-range `momentum` is an error on those two and silent garbage
        // here, and `conformance` cannot see the difference: it compares
        // successful values and declared declines, never rejections.
        crate::optim::validate::sgd_scalars("fused_sgd_step", *lr, *momentum, *decay, dtype)?;
        if inputs.len() == 3 && *momentum as f32 == 0.0 {
            return Err(Error::InvalidArg {
                op: "fused_sgd_step",
                msg: "a velocity input requires non-zero momentum".to_owned(),
            });
        }
        let context = context(self.ordinal)?;
        check_context("fused_sgd_step", &context, inputs)?;
        let dense = inputs
            .iter()
            .map(|&input| {
                if input.layout().is_contiguous() {
                    Ok(None)
                } else {
                    self.copy_strided(input).map(Some)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let values: Vec<&MetalStorage> = dense
            .iter()
            .zip(inputs)
            .map(|(storage, &input)| match storage {
                Some(Storage::Metal(value)) => Ok(value),
                Some(Storage::Cpu(_)) | Some(Storage::Pending(_)) => unreachable!(),
                #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
                Some(Storage::Wgpu(_)) => unreachable!(),
                None => metal_storage("fused_sgd_step", self.ordinal, input),
            })
            .collect::<Result<Vec<_>>>()?;
        let p = values[0];
        let g = values[1];
        let velocity = values.get(2).copied();
        // A dense view may be the head of a longer buffer, so the buffers do not
        // say how much there is to update.
        let len = inputs[0].layout().num_elements();
        let next = output_for(&context, dtype, len)?;
        let next_velocity =
            output_for(&context, DType::F32, if *momentum != 0.0 { len } else { 1 })?;
        let pipe = pipeline_typed(&context, "sgd", dtype)?;
        let hp = [*lr as f32, *momentum as f32, *decay as f32];
        let use_momentum = *momentum != 0.0;
        encode(
            &context,
            &pipe,
            len,
            &values,
            &[&next, &next_velocity],
            |encoder| {
                encoder.set_buffer(0, Some(&p.buffer), 0);
                encoder.set_buffer(1, Some(&g.buffer), 0);
                // Every argument must be bound, though the first step reads no velocity.
                encoder.set_buffer(2, Some(&velocity.unwrap_or(p).buffer), 0);
                encoder.set_buffer(3, Some(&next.buffer), 0);
                encoder.set_buffer(4, Some(&next_velocity.buffer), 0);
                set_bytes(encoder, 5, &[len as u64]);
                set_bytes(encoder, 6, &hp);
                set_bytes(encoder, 7, &[u32::from(velocity.is_some())]);
                set_bytes(encoder, 8, &[u32::from(use_momentum)]);
            },
        )?;
        let mut outputs = vec![Storage::Metal(next)];
        if use_momentum {
            outputs.push(Storage::Metal(next_velocity));
        }
        Ok(outputs)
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
        validate_fused_optimizer_views("fused_adam_step", inputs, 2)?;
        // As in `fused_sgd`: the scalar range check CPU and CUDA both apply.
        crate::optim::validate::adam_scalars("fused_adam_step", scalars, dtype)?;
        let context = context(self.ordinal)?;
        check_context("fused_adam_step", &context, inputs)?;
        let dense = inputs
            .iter()
            .map(|&input| {
                if input.layout().is_contiguous() {
                    Ok(None)
                } else {
                    self.copy_strided(input).map(Some)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let values: Vec<&MetalStorage> = dense
            .iter()
            .zip(inputs)
            .map(|(storage, &input)| match storage {
                Some(Storage::Metal(value)) => Ok(value),
                Some(Storage::Cpu(_)) | Some(Storage::Pending(_)) => unreachable!(),
                #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
                Some(Storage::Wgpu(_)) => unreachable!(),
                None => metal_storage("fused_adam_step", self.ordinal, input),
            })
            .collect::<Result<Vec<_>>>()?;
        let [p, g, m, v] = values.as_slice() else {
            unreachable!()
        };
        // As in `fused_sgd`: the length of the view, not of its buffer.
        let len = inputs[0].layout().num_elements();
        let next = output_for(&context, dtype, len)?;
        let next_m = output_for(&context, DType::F32, len)?;
        let next_v = output_for(&context, DType::F32, len)?;
        let pipe = pipeline_typed(&context, "adam", dtype)?;
        let hp: Vec<f32> = scalars.iter().map(|&value| value as f32).collect();
        encode(
            &context,
            &pipe,
            len,
            &values,
            &[&next, &next_m, &next_v],
            |encoder| {
                encoder.set_buffer(0, Some(&p.buffer), 0);
                encoder.set_buffer(1, Some(&g.buffer), 0);
                encoder.set_buffer(2, Some(&m.buffer), 0);
                encoder.set_buffer(3, Some(&v.buffer), 0);
                encoder.set_buffer(4, Some(&next.buffer), 0);
                encoder.set_buffer(5, Some(&next_m.buffer), 0);
                encoder.set_buffer(6, Some(&next_v.buffer), 0);
                set_bytes(encoder, 7, &[len as u64]);
                set_bytes(encoder, 8, &hp);
            },
        )?;
        Ok(vec![
            Storage::Metal(next),
            Storage::Metal(next_m),
            Storage::Metal(next_v),
        ])
    }

    /// One reduction dispatch. With `resume`, one that is not split over threads
    /// carries on from what `output` holds.
    fn reduce_into(
        &self,
        op: ReduceOp,
        x: View<'_>,
        axis: usize,
        output: &MetalStorage,
        resume: bool,
    ) -> Result<()> {
        let context = context(self.ordinal)?;
        check_context("reduce", &context, &[x])?;
        let input = metal_storage("reduce", self.ordinal, x)?;
        let len = output.len;
        let parallel = !runs_in_order(op, x.dtype()) && x.layout().dims()[axis] >= 64;
        let pipe = pipeline_typed(
            &context,
            if parallel {
                "reduce_parallel"
            } else {
                "reduce"
            },
            x.dtype(),
        )?;
        let code = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Max => 2,
            ReduceOp::Min => 3,
            ReduceOp::Prod => 4,
        };
        let set_args = |encoder: &MetalEncoderRef| {
            encoder.set_buffer(0, Some(&input.buffer), 0);
            encoder.set_buffer(1, Some(&output.buffer), 0);
            layout_args(encoder, 2, x.layout());
            set_bytes(encoder, 6, &[len as u64]);
            set_bytes(encoder, 7, &[axis as u32]);
            set_bytes(encoder, 8, &[code]);
            set_bytes(encoder, 9, &[u32::from(resume)]);
        };
        if parallel && len != 0 {
            encode_threadgroups(
                &context,
                &pipe,
                MTLSize {
                    width: len,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: PARALLEL_REDUCTION_WIDTH,
                    height: 1,
                    depth: 1,
                },
                &[input],
                &[output],
                set_args,
            )?;
        } else {
            encode(&context, &pipe, len, &[input], &[output], set_args)?;
        }
        Ok(())
    }

    /// A reduction that [`runs_in_order`], along an axis too long for one command
    /// buffer: every `segment` elements get their own, which goes on from the last
    /// one's result. The elements keep their order, so the result has the bits a
    /// single dispatch would give.
    fn long_reduce(
        &self,
        op: ReduceOp,
        x: View<'_>,
        axis: usize,
        segment: usize,
    ) -> Result<Storage> {
        let context = context(self.ordinal)?;
        let count = x.layout().dims()[axis];
        let half = x.dtype() == DType::F16;
        let dtype = if half { DType::F32 } else { x.dtype() };
        let output = output_for(&context, dtype, reduced_len(x.layout(), axis))?;
        // Only the whole sum can be divided.
        let step = if op == ReduceOp::Mean {
            ReduceOp::Sum
        } else {
            op
        };
        for start in (0..count).step_by(segment) {
            let part = self.part(x, axis, start, segment.min(count - start), half)?;
            self.reduce_into(step, part.view(), axis, &output, start != 0)?;
            commit_open(&context, &mut lock(&context.submission));
        }
        let result = self.narrowed(output, half)?;
        if op == ReduceOp::Mean {
            let dense = Layout::contiguous([result.len()])?;
            return self.binary_scalar(BinaryOp::Div, View::new(&result, &dense), count as f64);
        }
        Ok(result)
    }

    /// `argmax` or `argmin`, with a command buffer for every `segment` positions
    /// if there are more. Each goes on from the best position of those before.
    fn arg_reduce_by(
        &self,
        op: ArgReduceOp,
        x: View<'_>,
        axis: usize,
        segment: usize,
    ) -> Result<Storage> {
        let context = context(self.ordinal)?;
        check_context("arg_reduce", &context, &[x])?;
        let count = x.layout().dims()[axis];
        let output = output_for(&context, DType::I64, reduced_len(x.layout(), axis))?;
        for start in (0..count).step_by(segment) {
            let part = start..count.min(start + segment);
            self.arg_reduce_part(&context, op, x, axis, &output, part)?;
            if count > segment {
                commit_open(&context, &mut lock(&context.submission));
            }
        }
        Ok(Storage::Metal(output))
    }

    /// One dispatch of an arg-reduction, over the positions `part`. Unless that is
    /// the first, `output` holds the best position before it.
    fn arg_reduce_part(
        &self,
        context: &Context,
        op: ArgReduceOp,
        x: View<'_>,
        axis: usize,
        output: &MetalStorage,
        part: std::ops::Range<usize>,
    ) -> Result<()> {
        let input = metal_storage("arg_reduce", self.ordinal, x)?;
        let pipe = pipeline_typed(context, "arg_reduce", x.dtype())?;
        let len = output.len;
        encode(context, &pipe, len, &[input], &[output], |encoder| {
            encoder.set_buffer(0, Some(&input.buffer), 0);
            encoder.set_buffer(1, Some(&output.buffer), 0);
            layout_args(encoder, 2, x.layout());
            set_bytes(encoder, 6, &[len as u64]);
            set_bytes(encoder, 7, &[axis as u32]);
            set_bytes(encoder, 8, &[u32::from(matches!(op, ArgReduceOp::ArgMin))]);
            set_words(encoder, 9, &[part.start, part.end]);
        })
    }

    /// `x` narrowed along `axis`. A result that takes several command buffers is
    /// accumulated in F32 and rounded once, so its F16 operands are `widen`ed.
    fn part(
        &self,
        x: View<'_>,
        axis: usize,
        start: usize,
        len: usize,
        widen: bool,
    ) -> Result<Part> {
        let layout = x.layout().narrow(axis, start, len)?;
        if !widen {
            let storage = x.storage().clone();
            return Ok(Part { storage, layout });
        }
        let storage = self.cast(View::new(x.storage(), &layout), DType::F32)?;
        let layout = Layout::contiguous(layout.dims())?;
        Ok(Part { storage, layout })
    }

    /// The dense `x`, rounded to F16 if the operands had been.
    fn narrowed(&self, x: MetalStorage, half: bool) -> Result<Storage> {
        let (dense, x) = (Layout::contiguous([x.len])?, Storage::Metal(x));
        if half {
            self.cast(View::new(&x, &dense), DType::F16)
        } else {
            Ok(x)
        }
    }

    /// A matrix product too deep for one command buffer: every `segment` columns
    /// of `lhs` and rows of `rhs` get their own, which adds on to the sums so far.
    /// The segment is a multiple of 16, so the shaders see the blocks they would
    /// in a single dispatch, and the result has its bits.
    fn long_matmul(
        &self,
        lhs: View<'_>,
        rhs: View<'_>,
        simdgroup_matrix: bool,
        segment: usize,
    ) -> Result<Storage> {
        debug_assert_eq!(segment % 16, 0);
        let context = context(self.ordinal)?;
        let half = lhs.dtype() == DType::F16;
        let dtype = if half { DType::F32 } else { lhs.dtype() };
        let len = matmul_plan(lhs.layout(), rhs.layout())?.len;
        let output = output_for(&context, dtype, len)?;
        let (left, right) = (lhs.layout().rank() - 1, rhs.layout().rank() - 2);
        let depth = lhs.layout().dims()[left];
        for start in (0..depth).step_by(segment) {
            let part = segment.min(depth - start);
            let lhs = self.part(lhs, left, start, part, half)?;
            let rhs = self.part(rhs, right, start, part, half)?;
            let sum = (&output, start != 0);
            self.matmul_into(lhs.view(), rhs.view(), simdgroup_matrix, depth, sum)?;
            commit_open(&context, &mut lock(&context.submission));
        }
        self.narrowed(output, half)
    }

    /// `simdgroup_matrix` allows the `gemm` shader, which needs GPU support.
    fn matmul_with(&self, lhs: View<'_>, rhs: View<'_>, simdgroup_matrix: bool) -> Result<Storage> {
        let dtype = same_dtype("matmul", &[lhs, rhs])?;
        if dtype == DType::Bool {
            return Err(unsupported("matmul", lhs));
        }
        let plan = matmul_plan(lhs.layout(), rhs.layout())?;
        let context = context(self.ordinal)?;
        check_context("matmul", &context, &[lhs, rhs])?;
        let depth = plan.params[1] as usize;
        let gemm = simdgroup_matrix && dtype != DType::I64;
        let work = if gemm { GEMM_WORK } else { MATMUL_WORK };
        let segment = (work / plan.len.max(1) / 16 * 16).clamp(16, LINE_SEGMENT);
        if depth > segment {
            return self.long_matmul(lhs, rhs, simdgroup_matrix, segment);
        }
        let output = output_for(&context, dtype, plan.len)?;
        self.matmul_into(lhs, rhs, simdgroup_matrix, depth, (&output, false))?;
        Ok(Storage::Metal(output))
    }

    /// One dispatch of a matrix product that is `depth` deep in all, into `output`
    /// or, if the flag with it is set, added on to what that holds.
    fn matmul_into(
        &self,
        lhs: View<'_>,
        rhs: View<'_>,
        simdgroup_matrix: bool,
        depth: usize,
        (output, resume): (&MetalStorage, bool),
    ) -> Result<()> {
        let dtype = lhs.dtype();
        let plan = matmul_plan(lhs.layout(), rhs.layout())?;
        let context = context(self.ordinal)?;
        let a = metal_storage("matmul", self.ordinal, lhs)?;
        let b = metal_storage("matmul", self.ordinal, rhs)?;
        let float = matches!(dtype, DType::F16 | DType::F32);
        // Every segment of a deep product has to pick the same shader.
        let sizes = [plan.params[0], depth as u64, plan.params[2]];
        // The blocked shaders, with the square of output and the threads one
        // group works on. `gemm` counts rows, columns, and depth in 32 bits;
        // the tiled one costs more than it saves on a partial tile.
        let blocked = if !float || plan.len == 0 {
            None
        } else if simdgroup_matrix && sizes.iter().all(|&size| size <= i32::MAX as u64) {
            Some(("gemm", 32, [128, 1]))
        } else if sizes.iter().all(|&size| size >= 16) {
            Some(("matmul_tiled", 16, [16, 16]))
        } else {
            None
        };
        let set_args = |encoder: &MetalEncoderRef| {
            encoder.set_buffer(0, Some(&a.buffer), 0);
            encoder.set_buffer(1, Some(&b.buffer), 0);
            encoder.set_buffer(2, Some(&output.buffer), 0);
            set_bytes(encoder, 3, &plan.batch);
            set_bytes(encoder, 4, &plan.lhs_batch);
            set_bytes(encoder, 5, &plan.rhs_batch);
            set_bytes(encoder, 6, &[plan.batch.len() as u32]);
            set_bytes(encoder, 7, &plan.params);
            set_bytes(encoder, 8, &[plan.len as u64]);
            set_bytes(encoder, 9, &[u32::from(resume)]);
        };
        if let Some((name, block, [width, height])) = blocked {
            encode_threadgroups(
                &context,
                &*pipeline_typed(&context, name, dtype)?,
                MTLSize {
                    width: (plan.params[2] as usize).div_ceil(block),
                    height: (plan.params[0] as usize).div_ceil(block),
                    depth: plan.batches,
                },
                MTLSize {
                    width,
                    height,
                    depth: 1,
                },
                &[a, b],
                &[output],
                set_args,
            )?;
        } else {
            let pipe = pipeline_typed(&context, "matmul", dtype)?;
            encode(&context, &pipe, plan.len, &[a, b], &[output], set_args)?;
        }
        Ok(())
    }

    /// `product` forces a convolution onto the `conv_gemm` shader or off it,
    /// where either can compute it, instead of picking the faster one.
    fn conv_with(
        &self,
        op: ConvOp,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        product: Option<bool>,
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
        let (geometry, kernel_name, output_len, first, second, pool_code) = match (op, inputs) {
            (ConvOp::Conv2d, [x, weight]) => {
                let geometry = Conv2dGeometry::conv2d(
                    "conv2d",
                    x.layout().dims(),
                    weight.layout().dims(),
                    params,
                )?;
                let len = checked_product("conv2d", geometry.output_dims())?;
                (geometry, "conv2d", len, *x, Some(*weight), None)
            }
            (ConvOp::MaxPool2d | ConvOp::AvgPool2d, [x]) => {
                let geometry = Conv2dGeometry::pool("pool2d", x.layout().dims(), params)?;
                let len = checked_product("pool2d", geometry.output_dims())?;
                (
                    geometry,
                    "pool",
                    len,
                    *x,
                    None,
                    Some(u32::from(matches!(op, ConvOp::AvgPool2d))),
                )
            }
            (ConvOp::Conv2dInputGrad, [grad, weight, original_input]) => {
                let geometry = Conv2dGeometry::conv2d(
                    "conv2d_backward_input",
                    original_input.layout().dims(),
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
                (
                    geometry,
                    "conv_input_grad",
                    original_input.layout().num_elements(),
                    *grad,
                    Some(*weight),
                    None,
                )
            }
            (ConvOp::Conv2dWeightGrad, [grad, original_input, original_weight]) => {
                let geometry = Conv2dGeometry::conv2d(
                    "conv2d_backward_weight",
                    original_input.layout().dims(),
                    original_weight.layout().dims(),
                    params,
                )?;
                if grad.layout().dims() != geometry.output_dims()
                    || original_input.layout().dims() != geometry.input_dims()
                {
                    return Err(Error::ShapeMismatch {
                        op: "conv2d_backward_weight",
                        lhs: grad.layout().shape().clone(),
                        rhs: crate::shape::Shape::from(geometry.output_dims()),
                    });
                }
                (
                    geometry,
                    "conv_weight_grad",
                    original_weight.layout().num_elements(),
                    *grad,
                    Some(*original_input),
                    None,
                )
            }
            (ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward, [grad, original_input]) => {
                let geometry = Conv2dGeometry::pool(
                    "pool2d_backward",
                    original_input.layout().dims(),
                    params,
                )?;
                if grad.layout().dims() != geometry.output_dims() {
                    return Err(Error::ShapeMismatch {
                        op: "pool2d_backward",
                        lhs: grad.layout().shape().clone(),
                        rhs: crate::shape::Shape::from(geometry.output_dims()),
                    });
                }
                (
                    geometry,
                    "pool_backward",
                    original_input.layout().num_elements(),
                    *grad,
                    Some(*original_input),
                    Some(u32::from(matches!(op, ConvOp::AvgPool2dBackward))),
                )
            }
            _ => {
                return Err(Error::InvalidArg {
                    op: "conv",
                    msg: format!("invalid {op:?} operand encoding"),
                });
            }
        };
        let context = context(self.ordinal)?;
        check_context("conv", &context, inputs)?;
        let a = metal_storage("conv", self.ordinal, first)?;
        let b = second
            .map(|view| metal_storage("conv", self.ordinal, view))
            .transpose()?;
        let empty = inputs.iter().any(|view| view.layout().num_elements() == 0);
        let product = match (op, second) {
            _ if empty || !context.simdgroup_matrix || dtype == DType::I64 => None,
            _ if !product.unwrap_or_else(|| product_pays_off(op, &geometry, params)) => None,
            (ConvOp::Conv2d | ConvOp::Conv2dInputGrad, Some(weight)) => {
                self.conv_product(op, weight, first, &geometry, params)?
            }
            (ConvOp::Conv2dWeightGrad, Some(input)) => {
                self.conv_product(op, first, input, &geometry, params)?
            }
            _ => None,
        };
        let repair = product.is_some();
        let output = product.map_or_else(|| output_for(&context, dtype, output_len), Ok)?;
        // The product also multiplies by the zeros around the image, and so turns
        // a non-finite factor into NaN where the definition skips it. Any element
        // that is NaN is therefore computed again, from its own terms alone.
        if repair && op != ConvOp::Conv2dInputGrad && params.padding == (0, 0) {
            return Ok(Storage::Metal(output));
        }
        let pipe = pipeline_typed(&context, kernel_name, dtype)?;
        let packed = conv_params(&geometry, params);
        let reads: Vec<_> = std::iter::once(a).chain(b).collect();
        encode(&context, &pipe, output_len, &reads, &[&output], |encoder| {
            encoder.set_buffer(0, Some(&a.buffer), 0);
            if let Some(value) = b {
                encoder.set_buffer(1, Some(&value.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                set_bytes(
                    encoder,
                    3,
                    &first
                        .layout()
                        .strides()
                        .iter()
                        .map(|&v| v as u64)
                        .collect::<Vec<_>>(),
                );
                set_bytes(encoder, 4, &[first.layout().offset() as u64]);
                set_bytes(
                    encoder,
                    5,
                    &second
                        .unwrap()
                        .layout()
                        .strides()
                        .iter()
                        .map(|&v| v as u64)
                        .collect::<Vec<_>>(),
                );
                set_bytes(encoder, 6, &[second.unwrap().layout().offset() as u64]);
                set_bytes(encoder, 7, &packed);
                set_bytes(encoder, 8, &[output_len as u64]);
                if let Some(code) = pool_code {
                    set_bytes(encoder, 9, &[code]);
                } else {
                    set_bytes(encoder, 9, &[u32::from(repair)]);
                }
            } else {
                encoder.set_buffer(1, Some(&output.buffer), 0);
                set_bytes(
                    encoder,
                    2,
                    &first
                        .layout()
                        .strides()
                        .iter()
                        .map(|&v| v as u64)
                        .collect::<Vec<_>>(),
                );
                set_bytes(encoder, 3, &[first.layout().offset() as u64]);
                set_bytes(encoder, 4, &packed);
                set_bytes(encoder, 5, &[output_len as u64]);
                set_bytes(encoder, 6, &[pool_code.unwrap_or(0)]);
            }
        })?;
        Ok(Storage::Metal(output))
    }

    /// A convolution as a [`ConvProduct`], or `None` if the shader cannot address
    /// it. `lhs` and `rhs` are the factors named there.
    fn conv_product(
        &self,
        op: ConvOp,
        lhs: View<'_>,
        rhs: View<'_>,
        geometry: &Conv2dGeometry,
        params: &Conv2dParams,
    ) -> Result<Option<MetalStorage>> {
        // The shader steps through the last two axes of `lhs` as one.
        let (dims, strides) = (lhs.layout().dims(), lhs.layout().strides());
        if (dims[3] != 1 && strides[3] != 1) || (dims[2] != 1 && strides[2] != dims[3]) {
            let (packed, dense) = (self.copy_strided(lhs)?, Layout::contiguous(dims)?);
            return self.conv_product(op, View::new(&packed, &dense), rhs, geometry, params);
        }
        let Some(mut plan) = ConvProduct::new(op, geometry, params, lhs.layout(), rhs.layout())
        else {
            return Ok(None);
        };
        let context = context(self.ordinal)?;
        let a = metal_storage("conv", self.ordinal, lhs)?;
        let b = metal_storage("conv", self.ordinal, rhs)?;
        let dtype = lhs.dtype();
        let tiles = [plan.n, plan.m].map(|size| (size as usize).div_ceil(32));
        let len = plan.m as usize * plan.n as usize;
        let mut layers = geometry.batch;
        if op == ConvOp::Conv2dWeightGrad {
            let parts =
                (PARTIAL_GROUPS / (tiles[0] * tiles[1])).min(plan.k as usize / PARTIAL_DEPTH);
            plan.split = plan.k.div_ceil(parts.max(1) as u32).next_multiple_of(16);
            layers = plan.k.div_ceil(plan.split) as usize;
        }
        let split = layers > 1 && op == ConvOp::Conv2dWeightGrad;
        // Partial sums stay in F32, so that F16 is rounded once.
        let (key, accumulated) = if split && dtype == DType::F16 {
            (PipelineKey::Named("conv_gemm_f16_to_f32"), DType::F32)
        } else {
            (PipelineKey::Typed("conv_gemm", dtype), dtype)
        };
        let output = output_for(&context, accumulated, layers * len)?;
        encode_threadgroups(
            &context,
            &*pipeline(&context, key)?,
            MTLSize {
                width: tiles[0],
                height: tiles[1],
                depth: layers,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
            &[a, b],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&a.buffer), 0);
                encoder.set_buffer(1, Some(&b.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                set_bytes(encoder, 3, &[plan]);
            },
        )?;
        if !split {
            return Ok(Some(output));
        }
        let partials = Layout::contiguous([layers, len])?;
        let mut sum = self.reduce(
            ReduceOp::Sum,
            View::new(&Storage::Metal(output), &partials),
            0,
        )?;
        if dtype == DType::F16 {
            sum = self.cast(View::new(&sum, &Layout::contiguous([len])?), dtype)?;
        }
        match sum {
            Storage::Metal(sum) => Ok(Some(sum)),
            _ => unreachable!("Metal kernels return Metal storage"),
        }
    }

    /// The shared body of `index_add` and `scatter_add`: copy `x`, then let one
    /// thread per element of the index grid `dims` add its `src` value into the
    /// slot its index names. `F16` accumulates in an `F32` copy and narrows once.
    ///
    /// The additions are atomic but unordered, so when several indices name one
    /// slot the last bits of a float sum can differ between runs. That is the
    /// bargain CUDA's `index_add_axis0_atomic` already makes; the alternative,
    /// scanning every index once per output row, costs `rows * indices`.
    #[allow(clippy::too_many_arguments)]
    fn accumulate(
        &self,
        op: &'static str,
        x: View<'_>,
        axis: usize,
        dims: &[usize],
        indices: View<'_>,
        idx_strides: &[usize],
        src: View<'_>,
    ) -> Result<Storage> {
        #[repr(C)]
        struct ScatterParams {
            idx_offset: u64,
            src_offset: u64,
            bound: u64,
            len: u64,
            rank: u32,
            axis: u32,
        }
        let context = context(self.ordinal)?;
        let dtype = x.dtype();
        let wide = if dtype == DType::F16 {
            self.cast(x, DType::F32)?
        } else {
            self.copy_strided(x)?
        };
        let dense = Layout::contiguous(x.layout().shape().clone())?;
        let output = metal_storage(op, self.ordinal, View::new(&wide, &dense))?;
        let index = metal_storage(op, self.ordinal, indices)?;
        let source = metal_storage(op, self.ordinal, src)?;
        let verdict = validate_indices(op, self.ordinal, indices, axis, x.layout().dims()[axis])?;
        let len = checked_product(op, dims.iter().copied())?;
        encode(
            &context,
            &*pipeline_typed(&context, "scatter_add", dtype)?,
            len,
            &[index, source],
            &[output],
            |encoder| {
                encoder.set_buffer(0, Some(&index.buffer), 0);
                encoder.set_buffer(1, Some(&source.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                set_words(encoder, 3, dims);
                set_words(encoder, 4, idx_strides);
                set_words(encoder, 5, src.layout().strides());
                set_words(encoder, 6, dense.strides());
                set_bytes(
                    encoder,
                    7,
                    &[ScatterParams {
                        idx_offset: indices.layout().offset() as u64,
                        src_offset: src.layout().offset() as u64,
                        bound: x.layout().dims()[axis] as u64,
                        len: len as u64,
                        rank: dims.len() as u32,
                        axis: axis as u32,
                    }],
                );
            },
        )?;
        context.link([(&verdict, &output.health)]);
        if dtype == DType::F16 {
            self.cast(View::new(&wide, &dense), DType::F16)
        } else {
            Ok(wide)
        }
    }
}

impl BackendOps for MetalBackend {
    fn transfer_in(&self, host: CpuStorage) -> Result<Storage> {
        let context = context(self.ordinal)?;
        #[cfg(test)]
        context.counters.transfer_in.fetch_add(1, Ordering::Relaxed);
        let dtype = host.dtype();
        supported_dtype("from_vec", dtype, Device::Metal(self.ordinal))?;
        let storage = allocate(&context, dtype, host.len())?;
        // SAFETY: `storage` holds `host.len()` elements of `dtype`, which is
        // `host`'s own dtype, in a `StorageModeShared` (CPU-writable) buffer.
        // Each arm below casts `contents()` to the matching element type and
        // copies exactly `values.len() == host.len()` elements, so the write
        // stays in bounds and correctly aligned. Source and destination are
        // distinct allocations, so `copy_nonoverlapping` is satisfied.
        unsafe {
            match host {
                CpuStorage::F16(values) => std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    storage.buffer.contents().cast::<half::f16>().as_ptr(),
                    values.len(),
                ),
                CpuStorage::F32(values) => std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    storage.buffer.contents().cast::<f32>().as_ptr(),
                    values.len(),
                ),
                CpuStorage::I64(values) => std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    storage.buffer.contents().cast::<i64>().as_ptr(),
                    values.len(),
                ),
                CpuStorage::Bool(values) => {
                    let dst = storage.buffer.contents().cast::<u8>().as_ptr();
                    for (index, value) in values.iter().enumerate() {
                        dst.add(index).write(u8::from(*value));
                    }
                }
                CpuStorage::BF16(_) | CpuStorage::F64(_) => unreachable!("dtype validated"),
            }
        }
        Ok(Storage::Metal(storage))
    }

    fn transfer_out(&self, x: View<'_>) -> Result<CpuStorage> {
        metal_storage("transfer_out", self.ordinal, x)?;
        let context = context(self.ordinal)?;
        #[cfg(test)]
        context
            .counters
            .transfer_out
            .fetch_add(1, Ordering::Relaxed);
        check_context("transfer_out", &context, &[x])?;
        let dense = if x.layout().is_contiguous() {
            None
        } else {
            Some(self.copy_strided(x)?)
        };
        let storage = match &dense {
            Some(Storage::Metal(storage)) => storage,
            Some(Storage::Cpu(_)) | Some(Storage::Pending(_)) => unreachable!(),
            #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
            Some(Storage::Wgpu(_)) => unreachable!(),
            None => metal_storage("transfer_out", self.ordinal, x)?,
        };
        storage.check(drain(&context))?;
        let len = x.layout().num_elements();
        // SAFETY: `storage` is either the contiguous input or the dense copy
        // produced above, so its first `len` elements are initialized values of
        // `storage.dtype` in a `StorageModeShared` buffer. The matched arm casts
        // to that same element type. `drain` returned, so the GPU is no
        // longer writing, and each slice is copied before `storage` is dropped.
        unsafe {
            Ok(match storage.dtype {
                DType::F16 => CpuStorage::F16(Arc::new(
                    std::slice::from_raw_parts(
                        storage.buffer.contents().cast::<half::f16>().as_ptr(),
                        len,
                    )
                    .to_vec(),
                )),
                DType::F32 => CpuStorage::F32(Arc::new(
                    std::slice::from_raw_parts(
                        storage.buffer.contents().cast::<f32>().as_ptr(),
                        len,
                    )
                    .to_vec(),
                )),
                DType::I64 => CpuStorage::I64(Arc::new(
                    std::slice::from_raw_parts(
                        storage.buffer.contents().cast::<i64>().as_ptr(),
                        len,
                    )
                    .to_vec(),
                )),
                DType::Bool => CpuStorage::Bool(Arc::new(
                    std::slice::from_raw_parts(
                        storage.buffer.contents().cast::<u8>().as_ptr(),
                        len,
                    )
                    .iter()
                    .map(|&value| value != 0)
                    .collect(),
                )),
                DType::BF16 | DType::F64 => unreachable!("unsupported storage cannot exist"),
            })
        }
    }

    /// Commit the open command buffer and wait for every submitted one, which
    /// is the only way to observe work this backend has batched up to
    /// [`COMMIT_THRESHOLD`] dispatches deep.
    fn synchronize(&self) -> Result<()> {
        drain(&*context(self.ordinal)?).failures.report_first()
    }

    fn settle(&self, x: &Storage) -> Result<()> {
        let Storage::Metal(x) = x else {
            return self.synchronize();
        };
        x.check(drain(&x.context))
    }

    fn known_failure(&self, x: &Storage) -> Option<Arc<dyn Deferred>> {
        let Storage::Metal(x) = x else { return None };
        let failure = x.health.known()?;
        Some(Arc::clone(failure) as Arc<dyn Deferred>)
    }

    fn inherit_checks(&self, value: &Storage, source: &Storage) -> Result<Option<Storage>> {
        let (Storage::Metal(source), Storage::Metal(value)) = (source.ready()?, value.ready()?)
        else {
            return Ok(None);
        };
        // What another device got wrong was reported when the data left it.
        if Arc::ptr_eq(&value.health, &source.health)
            || !Arc::ptr_eq(&value.context, &source.context)
        {
            return Ok(None);
        }
        // Most gradients were computed from the cotangent just now, and so
        // depend on it already.
        if value.context.just_linked(&source.health, &value.health) {
            return Ok(None);
        }
        // A handle of its own: others may hold `value` for what it is.
        let health = Health::default();
        value
            .context
            .link([(&source.health, &health), (&value.health, &health)]);
        Ok(Some(Storage::Metal(MetalStorage {
            health,
            ..value.clone()
        })))
    }

    fn copy_strided(&self, x: View<'_>) -> Result<Storage> {
        let input = metal_storage("copy_strided", self.ordinal, x)?;
        supported_dtype("copy_strided", x.dtype(), x.device())?;
        let context = context(self.ordinal)?;
        check_context("copy_strided", &context, &[x])?;
        let output = allocate(&context, x.dtype(), x.layout().num_elements())?;
        let pipe = pipeline(&context, PipelineKey::Named(copy_name(x.dtype(), false)))?;
        encode(
            &context,
            &pipe,
            output.len,
            &[input],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&output.buffer), 0);
                layout_args(encoder, 2, x.layout());
                set_bytes(encoder, 6, &[output.len as u64]);
                set_bytes(encoder, 7, &[u32::from(is_row_major(x.layout()))]);
            },
        )?;
        Ok(Storage::Metal(output))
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
        let input = metal_storage("copy_into", self.ordinal, src)?;
        let Storage::Metal(output) = dst else {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: src.device(),
                got: dst.device(),
            });
        };
        if input.dtype != output.dtype {
            // The destination's dtype is likewise the requirement, matching
            // the CPU, CUDA and WGPU backends.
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
        let pipe = pipeline(
            &input.context,
            PipelineKey::Named(copy_name(input.dtype, true)),
        )?;
        encode(
            &input.context,
            &pipe,
            src.layout().num_elements(),
            &[input],
            &[output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&output.buffer), 0);
                layout_args(encoder, 2, src.layout());
                layout_args(encoder, 6, dst_layout);
                set_bytes(encoder, 10, &[src.layout().num_elements() as u64]);
                set_bytes(
                    encoder,
                    11,
                    &[u32::from(
                        is_row_major(src.layout()) && is_row_major(dst_layout),
                    )],
                );
            },
        )
    }

    fn full(&self, len: usize, dtype: DType, value: f64) -> Result<Storage> {
        let context = context(self.ordinal)?;
        supported_dtype("full", dtype, Device::Metal(self.ordinal))?;
        let storage = allocate(&context, dtype, len)?;
        // SAFETY: `storage` holds `len` elements of `dtype` in a
        // `StorageModeShared` (CPU-writable) buffer, and each arm casts
        // `contents()` to the element type matching the `dtype` it matched on,
        // then fills exactly `len` of them. Nothing has been enqueued against
        // this freshly allocated buffer, so no GPU work races the fill.
        unsafe {
            match dtype {
                DType::F16 => std::slice::from_raw_parts_mut(
                    storage.buffer.contents().cast::<half::f16>().as_ptr(),
                    len,
                )
                .fill(half::f16::from_f64(value)),
                DType::F32 => std::slice::from_raw_parts_mut(
                    storage.buffer.contents().cast::<f32>().as_ptr(),
                    len,
                )
                .fill(value as f32),
                DType::I64 => std::slice::from_raw_parts_mut(
                    storage.buffer.contents().cast::<i64>().as_ptr(),
                    len,
                )
                .fill(value as i64),
                DType::Bool => std::slice::from_raw_parts_mut(
                    storage.buffer.contents().cast::<u8>().as_ptr(),
                    len,
                )
                .fill(u8::from(value != 0.0)),
                DType::BF16 | DType::F64 => unreachable!("dtype validated"),
            }
        }
        Ok(Storage::Metal(storage))
    }

    fn cast(&self, x: View<'_>, to: DType) -> Result<Storage> {
        supported_dtype("to_dtype", x.dtype(), x.device())?;
        supported_dtype("to_dtype", to, x.device())?;
        if x.dtype() == to {
            return self.copy_strided(x);
        }
        let context = context(self.ordinal)?;
        check_context("to_dtype", &context, &[x])?;
        let input = metal_storage("to_dtype", self.ordinal, x)?;
        let output = output_for(&context, to, x.layout().num_elements())?;
        let pipe = pipeline(&context, PipelineKey::Cast(x.dtype(), to))?;
        encode(
            &context,
            &pipe,
            output.len,
            &[input],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&output.buffer), 0);
                layout_args(encoder, 2, x.layout());
                set_bytes(encoder, 6, &[output.len as u64]);
                set_bytes(encoder, 7, &[u32::from(x.layout().is_contiguous())]);
            },
        )?;
        Ok(Storage::Metal(output))
    }
    fn binary(&self, op: BinaryOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        // `Bool` has no arithmetic — comparisons live in `compare`, which
        // shares `encode_binary` and *does* have a `bool` kernel. Declining
        // here rather than falling through is what keeps the decline an
        // `Unsupported`: without it the shared path looks up `binary_bool`,
        // which does not exist, and reports a shader-lookup `Backend` error.
        // Every sibling entry point (`binary_scalar`, `unary`, `matmul`,
        // `conv`, `index_add`, `scatter_add`) already guards the same way.
        // Integer `Pow` is out of contract on every backend.
        if lhs.dtype() == DType::Bool || (lhs.dtype() == DType::I64 && matches!(op, BinaryOp::Pow))
        {
            return Err(unsupported("binary", lhs));
        }
        encode_binary(self, "binary", lhs, rhs, lhs.dtype(), op_code_binary(op))
    }
    fn binary_scalar(&self, op: BinaryOp, x: View<'_>, scalar: f64) -> Result<Storage> {
        supported_dtype("binary_scalar", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool || (x.dtype() == DType::I64 && matches!(op, BinaryOp::Pow)) {
            return Err(unsupported("binary_scalar", x));
        }
        let context = context(self.ordinal)?;
        check_context("binary_scalar", &context, &[x])?;
        let input = metal_storage("binary_scalar", self.ordinal, x)?;
        let output = output_for(&context, x.dtype(), x.layout().num_elements())?;
        let pipe = pipeline_typed(&context, "scalar", x.dtype())?;
        encode(
            &context,
            &pipe,
            output.len,
            &[input],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&output.buffer), 0);
                layout_args(encoder, 2, x.layout());
                set_bytes(encoder, 6, &[output.len as u64]);
                if x.dtype() == DType::I64 {
                    set_bytes(encoder, 7, &[scalar as i64]);
                } else {
                    set_bytes(encoder, 7, &[scalar as f32]);
                }
                set_bytes(encoder, 8, &[op_code_binary(op)]);
                set_bytes(encoder, 9, &[u32::from(x.layout().is_contiguous())]);
            },
        )?;
        Ok(Storage::Metal(output))
    }
    fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
        supported_dtype("unary", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool
            || (x.dtype() == DType::I64 && !matches!(op, UnaryOp::Neg | UnaryOp::Abs))
            // The op layer composes this one from other ops off the CPU.
            || op == UnaryOp::Softplus
        {
            return Err(unsupported("unary", x));
        }
        let context = context(self.ordinal)?;
        check_context("unary", &context, &[x])?;
        let input = metal_storage("unary", self.ordinal, x)?;
        let output = output_for(&context, x.dtype(), x.layout().num_elements())?;
        let pipe = pipeline_typed(&context, "unary", x.dtype())?;
        encode(
            &context,
            &pipe,
            output.len,
            &[input],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&output.buffer), 0);
                layout_args(encoder, 2, x.layout());
                set_bytes(encoder, 6, &[output.len as u64]);
                set_bytes(encoder, 7, &[op_code_unary(op)]);
                set_bytes(encoder, 8, &[u32::from(x.layout().is_contiguous())]);
            },
        )?;
        Ok(Storage::Metal(output))
    }
    fn compare(&self, op: CmpOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        encode_binary(self, "compare", lhs, rhs, DType::Bool, op_code_cmp(op))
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
        let context = context(self.ordinal)?;
        check_context("where", &context, &[cond, on_true, on_false])?;
        let c = metal_storage("where", self.ordinal, cond)?;
        let t = metal_storage("where", self.ordinal, on_true)?;
        let f = metal_storage("where", self.ordinal, on_false)?;
        let output = output_for(&context, dtype, cond.layout().num_elements())?;
        let pipe = pipeline_typed(&context, "where", dtype)?;
        encode(
            &context,
            &pipe,
            output.len,
            &[c, t, f],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&c.buffer), 0);
                encoder.set_buffer(1, Some(&t.buffer), 0);
                encoder.set_buffer(2, Some(&f.buffer), 0);
                encoder.set_buffer(3, Some(&output.buffer), 0);
                layout_args(encoder, 4, cond.layout());
                layout_args(encoder, 8, on_true.layout());
                layout_args(encoder, 12, on_false.layout());
                set_bytes(encoder, 16, &[output.len as u64]);
                set_bytes(
                    encoder,
                    17,
                    &[u32::from(
                        cond.layout().is_contiguous()
                            && on_true.layout().is_contiguous()
                            && on_false.layout().is_contiguous(),
                    )],
                );
            },
        )?;
        Ok(Storage::Metal(output))
    }
    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f64) -> Result<Storage> {
        supported_dtype("masked_fill", x.dtype(), x.device())?;
        if mask.dtype() != DType::Bool {
            return Err(Error::DTypeMismatch {
                op: "masked_fill",
                expected: DType::Bool,
                got: mask.dtype(),
            });
        }
        let context = context(self.ordinal)?;
        check_context("masked_fill", &context, &[x, mask])?;
        let input = metal_storage("masked_fill", self.ordinal, x)?;
        let mask_storage = metal_storage("masked_fill", self.ordinal, mask)?;
        let output = output_for(&context, x.dtype(), x.layout().num_elements())?;
        let pipe = pipeline_typed(&context, "masked", x.dtype())?;
        encode(
            &context,
            &pipe,
            output.len,
            &[input, mask_storage],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&mask_storage.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                layout_args(encoder, 3, x.layout());
                layout_args(encoder, 7, mask.layout());
                set_bytes(encoder, 11, &[output.len as u64]);
                if x.dtype() == DType::Bool {
                    set_bytes(encoder, 12, &[f32::from(value != 0.0)]);
                } else if x.dtype() == DType::I64 {
                    set_bytes(encoder, 12, &[value as i64]);
                } else {
                    set_bytes(encoder, 12, &[value as f32]);
                }
                set_bytes(
                    encoder,
                    13,
                    &[u32::from(
                        x.layout().is_contiguous() && mask.layout().is_contiguous(),
                    )],
                );
            },
        )?;
        Ok(Storage::Metal(output))
    }
    fn reduce(&self, op: ReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        supported_dtype("reduce", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("reduce", x));
        }
        if runs_in_order(op, x.dtype()) && x.layout().dims()[axis] > LINE_SEGMENT {
            return self.long_reduce(op, x, axis, LINE_SEGMENT);
        }
        let len = reduced_len(x.layout(), axis);
        let output = output_for(&context(self.ordinal)?, x.dtype(), len)?;
        self.reduce_into(op, x, axis, &output, false)?;
        Ok(Storage::Metal(output))
    }
    fn arg_reduce(&self, op: ArgReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        supported_dtype("arg_reduce", x.dtype(), x.device())?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("arg_reduce", x));
        }
        self.arg_reduce_by(op, x, axis, LINE_SEGMENT)
    }
    fn matmul(&self, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        let gemm = context(self.ordinal)?.simdgroup_matrix;
        self.matmul_with(lhs, rhs, gemm)
    }
    fn index_select(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        supported_dtype("index_select", x.dtype(), x.device())?;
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
        let context = context(self.ordinal)?;
        check_context("index_select", &context, &[x, indices])?;
        let verdict = validate_indices(
            "index_select",
            self.ordinal,
            indices,
            axis,
            x.layout().dims()[axis],
        )?;
        let input = metal_storage("index_select", self.ordinal, x)?;
        let index = metal_storage("index_select", self.ordinal, indices)?;
        let mut dims = x.layout().dims().to_vec();
        dims[axis] = indices.layout().num_elements();
        let len = checked_product("index_select", dims.iter().copied())?;
        let out_dims: Vec<u64> = dims.iter().map(|&v| v as u64).collect();
        let output = output_for(&context, x.dtype(), len)?;
        let contiguous_axis0 =
            axis == 0 && x.layout().is_contiguous() && indices.layout().is_contiguous();
        let pipe = pipeline_typed(
            &context,
            if contiguous_axis0 {
                "index_select_axis0"
            } else {
                "index_select"
            },
            x.dtype(),
        )?;
        encode(
            &context,
            &pipe,
            len,
            &[input, index],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&index.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                if contiguous_axis0 {
                    set_bytes(encoder, 3, &[len as u64]);
                    let inner: usize = x.layout().dims()[1..].iter().product();
                    set_bytes(encoder, 4, &[inner as u64]);
                    set_bytes(encoder, 5, &[x.layout().dims()[0] as u64]);
                } else {
                    layout_args(encoder, 3, x.layout());
                    layout_args(encoder, 7, indices.layout());
                    set_bytes(encoder, 11, &out_dims);
                    set_bytes(encoder, 12, &[axis as u32]);
                    set_bytes(encoder, 13, &[len as u64]);
                }
            },
        )?;
        context.link([(&verdict, &output.health)]);
        Ok(Storage::Metal(output))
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
        let context = context(self.ordinal)?;
        check_context("index_add", &context, &[x, indices, src])?;
        let mut idx_strides = vec![0; x.layout().rank()];
        idx_strides[axis] = indices.layout().strides()[0];
        self.accumulate(
            "index_add",
            x,
            axis,
            src.layout().dims(),
            indices,
            &idx_strides,
            src,
        )
    }
    fn gather(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        supported_dtype("gather", x.dtype(), x.device())?;
        check_axis("gather", x, axis)?;
        if indices.dtype() != DType::I64 {
            return Err(Error::DTypeMismatch {
                op: "gather",
                expected: DType::I64,
                got: indices.dtype(),
            });
        }
        if indices.layout().rank() != x.layout().rank() {
            return Err(Error::RankMismatch {
                op: "gather",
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
                    op: "gather",
                    lhs: x.layout().shape().clone(),
                    rhs: indices.layout().shape().clone(),
                });
            }
        }
        let context = context(self.ordinal)?;
        check_context("gather", &context, &[x, indices])?;
        let verdict = validate_indices(
            "gather",
            self.ordinal,
            indices,
            axis,
            x.layout().dims()[axis],
        )?;
        let xv = metal_storage("gather", self.ordinal, x)?;
        let iv = metal_storage("gather", self.ordinal, indices)?;
        let output = output_for(&context, x.dtype(), indices.layout().num_elements())?;
        // The fast shader takes row `r` of the index grid from row `r` of `x`,
        // so past the leading axis the two have to have the same rows.
        let contiguous_last = axis + 1 == x.layout().rank()
            && x.layout().is_contiguous()
            && indices.layout().is_contiguous()
            && x.layout().dims()[..axis]
                .iter()
                .skip(1)
                .eq(indices.layout().dims()[..axis].iter().skip(1));
        let pipe = pipeline_typed(
            &context,
            if contiguous_last {
                "gather_last"
            } else {
                "gather"
            },
            x.dtype(),
        )?;
        encode(
            &context,
            &pipe,
            output.len,
            &[xv, iv],
            &[&output],
            |encoder| {
                encoder.set_buffer(0, Some(&xv.buffer), 0);
                encoder.set_buffer(1, Some(&iv.buffer), 0);
                encoder.set_buffer(2, Some(&output.buffer), 0);
                if contiguous_last {
                    set_bytes(encoder, 3, &[output.len as u64]);
                    set_bytes(encoder, 4, &[x.layout().dims()[axis] as u64]);
                    set_bytes(encoder, 5, &[indices.layout().dims()[axis] as u64]);
                } else {
                    layout_args(encoder, 3, x.layout());
                    layout_args(encoder, 7, indices.layout());
                    set_bytes(encoder, 11, &[axis as u32]);
                    set_bytes(encoder, 12, &[output.len as u64]);
                }
            },
        )?;
        context.link([(&verdict, &output.health)]);
        Ok(Storage::Metal(output))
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
        if indices.dtype() != DType::I64 {
            return Err(Error::DTypeMismatch {
                op: "scatter_add",
                expected: DType::I64,
                got: indices.dtype(),
            });
        }
        if indices.layout().rank() != x.layout().rank() {
            return Err(Error::RankMismatch {
                op: "scatter_add",
                expected: x.layout().rank(),
                got: indices.layout().rank(),
            });
        }
        if src.layout().rank() != x.layout().rank() {
            return Err(Error::RankMismatch {
                op: "scatter_add",
                expected: x.layout().rank(),
                got: src.layout().rank(),
            });
        }
        for (&index_dim, &src_dim) in indices.layout().dims().iter().zip(src.layout().dims()) {
            if index_dim > src_dim {
                return Err(Error::ShapeMismatch {
                    op: "scatter_add",
                    lhs: src.layout().shape().clone(),
                    rhs: indices.layout().shape().clone(),
                });
            }
        }
        for (other, (&index_dim, &output_dim)) in indices
            .layout()
            .dims()
            .iter()
            .zip(x.layout().dims())
            .enumerate()
        {
            if other != axis && index_dim > output_dim {
                return Err(Error::ShapeMismatch {
                    op: "scatter_add",
                    lhs: x.layout().shape().clone(),
                    rhs: indices.layout().shape().clone(),
                });
            }
        }
        let context = context(self.ordinal)?;
        check_context("scatter_add", &context, &[x, indices, src])?;
        self.accumulate(
            "scatter_add",
            x,
            axis,
            indices.layout().dims(),
            indices,
            indices.layout().strides(),
            src,
        )
    }
    fn arg_sort(&self, x: View<'_>, axis: usize, descending: bool) -> Result<Storage> {
        #[repr(C)]
        struct SortParams {
            offset: u64,
            stride: u64,
            len: u32,
            axis_len: u32,
            out_stride: u32,
            rank: u32,
            axis: u32,
            width: u32,
            descending: u32,
        }
        supported_dtype("arg_sort", x.dtype(), x.device())?;
        check_axis("arg_sort", x, axis)?;
        if x.dtype() == DType::Bool {
            return Err(unsupported("arg_sort", x));
        }
        let context = context(self.ordinal)?;
        check_context("arg_sort", &context, &[x])?;
        let input = metal_storage("arg_sort", self.ordinal, x)?;
        let dims = x.layout().dims();
        let len = x.layout().num_elements();
        let output = output_for(&context, DType::I64, len)?;
        let pipe = pipeline_typed(&context, "arg_sort", x.dtype())?;
        // A line of one element still needs a pass to write its position.
        let passes = dims[axis].max(2).next_power_of_two().ilog2();
        let scratch = output_for(&context, DType::I64, if passes > 1 { len } else { 1 })?;
        for pass in 0..passes {
            // Alternate buffers so that the last pass lands in `output`.
            let (from, to) = if (passes - pass) % 2 == 1 {
                (&scratch, &output)
            } else {
                (&output, &scratch)
            };
            encode(&context, &pipe, len, &[input, from], &[to], |encoder| {
                encoder.set_buffer(0, Some(&input.buffer), 0);
                encoder.set_buffer(1, Some(&from.buffer), 0);
                encoder.set_buffer(2, Some(&to.buffer), 0);
                set_words(encoder, 3, dims);
                set_words(encoder, 4, x.layout().strides());
                // `encode` has refused any `len` past `u32::MAX` by now,
                // and every other count divides it.
                set_bytes(
                    encoder,
                    5,
                    &[SortParams {
                        offset: x.layout().offset() as u64,
                        stride: x.layout().strides()[axis] as u64,
                        len: len as u32,
                        axis_len: dims[axis] as u32,
                        out_stride: dims[axis + 1..].iter().product::<usize>() as u32,
                        rank: dims.len() as u32,
                        axis: axis as u32,
                        width: 1 << pass,
                        descending: u32::from(descending),
                    }],
                );
            })?;
        }
        Ok(Storage::Metal(output))
    }
    fn conv(&self, op: ConvOp, inputs: &[View<'_>], params: &Conv2dParams) -> Result<Storage> {
        self.conv_with(op, inputs, params, None)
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
                let dtype = input.dtype();
                if !matches!(dtype, DType::F16 | DType::F32) {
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
                let rows = rows_of("fused_softmax", input.layout(), width)?;
                let context = context(self.ordinal)?;
                check_context("fused_softmax", &context, inputs)?;
                let x = metal_storage("fused_softmax", self.ordinal, *input)?;
                let output = output_for(&context, dtype, input.layout().num_elements())?;
                let parallel = width >= 64;
                let pipe = pipeline_typed(
                    &context,
                    if parallel {
                        "softmax_parallel"
                    } else {
                        "softmax"
                    },
                    dtype,
                )?;
                let set_args = |encoder: &MetalEncoderRef| {
                    encoder.set_buffer(0, Some(&x.buffer), 0);
                    encoder.set_buffer(1, Some(&output.buffer), 0);
                    layout_args(encoder, 2, input.layout());
                    set_bytes(encoder, 6, &[rows as u64]);
                    set_bytes(encoder, 7, &[width as u64]);
                };
                if parallel && rows != 0 {
                    encode_threadgroups(
                        &context,
                        &pipe,
                        MTLSize {
                            width: rows,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: PARALLEL_REDUCTION_WIDTH,
                            height: 1,
                            depth: 1,
                        },
                        &[x],
                        &[&output],
                        set_args,
                    )?;
                } else {
                    encode(&context, &pipe, rows, &[x], &[&output], set_args)?;
                }
                Ok(vec![Storage::Metal(output)])
            }
            FusedOp::LayerNorm => self.fused_layer_norm(inputs, scalars),
            FusedOp::SgdStep => self.fused_sgd(inputs, scalars),
            FusedOp::AdamStep => self.fused_adam(inputs, scalars),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
