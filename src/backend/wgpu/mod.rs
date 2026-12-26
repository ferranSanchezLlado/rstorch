//! Portable native WebGPU backend.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, mpsc};
use std::time::Duration;

#[cfg(test)]
use crate::backend::faults::Fault;
use crate::backend::{
    ArgReduceOp, BackendOps, BinaryOp, CmpOp, Conv2dParams, ConvOp, FusedOp, ReduceOp, UnaryOp,
    View,
    conv_geometry::Conv2dGeometry,
    deferred::{Deferred, Publishing},
    validation::{self, merge_validations},
};
use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::layout::Layout;
use crate::storage::{CpuStorage, Storage};

const SOURCE: &str = include_str!("kernels.wgsl");
/// Appended to `SOURCE` and `F16_SOURCE`.
const MATH_SOURCE: &str = include_str!("math.wgsl");
const F16_SOURCE: &str = include_str!("f16_kernels.wgsl");
const F16_MIXED_SOURCE: &str = include_str!("f16_mixed.wgsl");
const F16_OUTPUT_SOURCE: &str = include_str!("f16_output.wgsl");
const F16_INPUT_SOURCE: &str = include_str!("f16_input.wgsl");
const MAX_RANK: usize = 8;
const WORKGROUP: u32 = 256;
const STATUS_BYTES: usize = 16;
/// Most memory kept in idle staging buffers.
const STAGING_POOL_BYTES: u64 = 64 << 20;
const PARAM_WORDS: usize = 64;
/// Dispatches recorded before a batch is submitted without being waited for.
const BATCH_DISPATCHES: usize = 64;
/// Estimated inner-loop iterations one submission may hold. Drivers kill a
/// command buffer that runs for too long (two seconds on Windows). This much
/// takes about a tenth of a second on an Apple M4 Pro, which leaves room for a
/// far slower adapter; a single dispatch above it still runs, but alone.
const BATCH_WORK: u64 = 1 << 31;
/// How many ordinary iterations one step of an in-order loop counts for. Its
/// steps wait for each other, so a single line takes as long as this many side
/// by side: about 0.1 microseconds an element on an Apple M4 Pro.
const SERIAL_STEP: u64 = 4096;
/// How long the callback of a finished mapping may take to arrive. It only takes
/// any time at all if another thread is the one delivering it.
const CALLBACK_TIMEOUT: Duration = Duration::from_secs(60);
/// Most workgroups one dispatch dimension may hold.
const MAX_GROUPS: u32 = 65_535;

pub(crate) struct WgpuBackend {
    ordinal: usize,
}

#[derive(Clone)]
pub(crate) struct WgpuStorage {
    buffer: Arc<::wgpu::Buffer>,
    dtype: DType,
    len: usize,
    context: Arc<Context>,
    validations: Validations,
}

/// Reading a tensor only reports its own failures. Version 1 has never promised
/// more for this backend.
const READS_REPORT_FOR_THE_DEVICE: bool = false;

type Validation = validation::Validation<::wgpu::Buffer>;
type Validations = validation::Validations<::wgpu::Buffer>;
type Ledger = validation::Ledger<::wgpu::Buffer>;

struct Context {
    ordinal: usize,
    device: ::wgpu::Device,
    serial_row_kernels: bool,
    queue: ::wgpu::Queue,
    shader: ::wgpu::ShaderModule,
    f16_shaders: Option<F16Shaders>,
    bind_layout: ::wgpu::BindGroupLayout,
    pipeline_layout: ::wgpu::PipelineLayout,
    pipelines: Mutex<HashMap<&'static str, ::wgpu::ComputePipeline>>,
    buffers: Mutex<HashMap<u64, Vec<Arc<::wgpu::Buffer>>>>,
    readbacks: Mutex<Vec<::wgpu::Buffer>>,
    batch: Mutex<Option<Batch>>,
    batch_work: u64,
    #[cfg(test)]
    dispatches: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    submissions: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    polls: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    allocation_fault: Fault,
    params: ::wgpu::Buffer,
    /// Every kernel binds whole buffers, so one binding bounds a tensor. The
    /// name of the limit that is reached first comes with it.
    max_tensor_bytes: (u64, &'static str),
    ledger: Ledger,
    /// Why the device can no longer compute, once it cannot.
    lost: Arc<OnceLock<String>>,
    dummy: Arc<::wgpu::Buffer>,
    status: Arc<::wgpu::Buffer>,
}

/// Dispatches recorded but not yet submitted, in one open compute pass.
///
/// Reusing a pooled buffer while earlier dispatches on it are still recorded or
/// running is sound because the queue executes them in order. A *host* write is
/// not part of that order: it lands before the open batch. So the host only
/// ever writes fresh buffers and `Context::params`, whose slots are written by
/// the submission that reads them.
struct Batch {
    pass: ::wgpu::ComputePass<'static>,
    encoder: ::wgpu::CommandEncoder,
    params: Vec<u32>,
    work: u64,
}

struct F16Shaders {
    pure: ::wgpu::ShaderModule,
    mixed: ::wgpu::ShaderModule,
    output: ::wgpu::ShaderModule,
    input: ::wgpu::ShaderModule,
}

thread_local! {
    /// Whether this thread's buffer creation ran out of memory, or `None`
    /// outside of one. wgpu reports errors on the thread that causes them.
    static OUT_OF_MEMORY: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Record the errors of `device` instead of panicking, as wgpu does otherwise.
///
/// Running out of memory while creating a buffer costs that buffer. After any
/// other error, commands are missing from a batch or the device is gone, and
/// there is no telling which tensors are affected: all of them are lost.
fn record_errors(device: &::wgpu::Device) -> Arc<OnceLock<String>> {
    let lost = Arc::new(OnceLock::new());
    let on_error = Arc::clone(&lost);
    device.on_uncaptured_error(Box::new(move |error| {
        let creating = OUT_OF_MEMORY.get().is_some();
        if creating && matches!(error, ::wgpu::Error::OutOfMemory { .. }) {
            OUT_OF_MEMORY.set(Some(true));
        } else {
            let _ = on_error.set(format!("the wgpu device failed: {error}"));
        }
    }));
    let on_loss = Arc::clone(&lost);
    device.set_device_lost_callback(move |reason, message| {
        let _ = on_loss.set(format!("the wgpu device was lost ({reason:?}): {message}"));
    });
    lost
}

type ContextResult = std::result::Result<Arc<Context>, String>;

pub(crate) fn best_adapter_ordinal() -> Option<usize> {
    adapters()
        .iter()
        .enumerate()
        .filter(|(ordinal, adapter)| {
            adapter.get_info().device_type != ::wgpu::DeviceType::Cpu && context(*ordinal).is_ok()
        })
        .min_by_key(|(ordinal, adapter)| adapter_rank(*ordinal, &adapter.get_info()))
        .map(|(ordinal, _)| ordinal)
}

fn adapter_rank(ordinal: usize, info: &::wgpu::AdapterInfo) -> (u8, u8, usize) {
    let device = match info.device_type {
        ::wgpu::DeviceType::DiscreteGpu => 0,
        ::wgpu::DeviceType::IntegratedGpu => 1,
        ::wgpu::DeviceType::VirtualGpu => 2,
        ::wgpu::DeviceType::Other => 3,
        ::wgpu::DeviceType::Cpu => 4,
    };
    #[cfg(target_os = "windows")]
    let backend = match info.backend {
        ::wgpu::Backend::Dx12 => 0,
        ::wgpu::Backend::Vulkan => 1,
        ::wgpu::Backend::Gl => 2,
        _ => 3,
    };
    #[cfg(target_os = "macos")]
    let backend = match info.backend {
        ::wgpu::Backend::Metal => 0,
        ::wgpu::Backend::Vulkan => 1,
        ::wgpu::Backend::Gl => 2,
        _ => 3,
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let backend = match info.backend {
        ::wgpu::Backend::Vulkan => 0,
        ::wgpu::Backend::Gl => 1,
        _ => 2,
    };
    (device, backend, ordinal)
}

fn required_limits() -> ::wgpu::Limits {
    let mut limits = ::wgpu::Limits::downlevel_defaults();
    limits.max_storage_buffers_per_shader_stage = 6;
    limits
}

/// The portable minimum, except for the sizes a tensor may reach: those are
/// whatever the adapter offers.
fn device_limits(adapter: &::wgpu::Limits) -> ::wgpu::Limits {
    ::wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        // A storage binding is a whole number of words.
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size / 4 * 4,
        ..required_limits()
    }
}

pub(crate) fn supports_f16(device: Device) -> bool {
    match device {
        Device::Wgpu(ordinal) => adapter(ordinal)
            .is_some_and(|adapter| adapter.features().contains(::wgpu::Features::SHADER_F16)),
        _ => false,
    }
}

fn adapters() -> &'static Vec<::wgpu::Adapter> {
    static ADAPTERS: OnceLock<Vec<::wgpu::Adapter>> = OnceLock::new();
    ADAPTERS.get_or_init(|| {
        let instance = ::wgpu::Instance::new(&::wgpu::InstanceDescriptor::default());
        let mut adapters = instance.enumerate_adapters(::wgpu::Backends::all());
        let required = required_limits();
        adapters.retain(|adapter| required.check_limits(&adapter.limits()));
        adapters.sort_by_key(|adapter| {
            let info = adapter.get_info();
            (
                format!("{:?}", info.backend),
                info.vendor,
                info.device,
                format!("{:?}", info.device_type),
                info.name,
            )
        });
        adapters
    })
}

fn adapter(ordinal: usize) -> Option<&'static ::wgpu::Adapter> {
    #[cfg(test)]
    let ordinal = crate::backend::faults::physical_ordinal(ordinal);
    adapters().get(ordinal)
}

pub(crate) fn backend(ordinal: usize) -> &'static dyn BackendOps {
    static BACKENDS: OnceLock<Mutex<HashMap<usize, &'static WgpuBackend>>> = OnceLock::new();
    *lock_cache(BACKENDS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| Box::leak(Box::new(WgpuBackend { ordinal })))
}

fn context(ordinal: usize) -> Result<Arc<Context>> {
    static CONTEXTS: OnceLock<Mutex<HashMap<usize, ContextResult>>> = OnceLock::new();
    lock_cache(CONTEXTS.get_or_init(|| Mutex::new(HashMap::new())))
        .entry(ordinal)
        .or_insert_with(|| create_context(ordinal))
        .clone()
        .map_err(|msg| Error::Backend {
            op: "wgpu_device",
            msg,
        })
}

fn create_context(ordinal: usize) -> std::result::Result<Arc<Context>, String> {
    let adapter =
        adapter(ordinal).ok_or_else(|| format!("adapter ordinal {ordinal} is unavailable"))?;
    let limits = device_limits(&adapter.limits());
    let max_tensor_bytes = [
        (
            u64::from(limits.max_storage_buffer_binding_size),
            "max_storage_buffer_binding_size",
        ),
        (limits.max_buffer_size, "max_buffer_size"),
    ]
    .into_iter()
    .min_by_key(|&(bytes, _)| bytes)
    .expect("there are two limits");
    let shader_f16 = adapter.features().contains(::wgpu::Features::SHADER_F16);
    let adapter_info = adapter.get_info();
    let serial_row_kernels = std::env::var_os("RSTORCH_WGPU_SERIAL_ROWS").is_some()
        || adapter_info.device_type == ::wgpu::DeviceType::Cpu
        || adapter_info.vendor == 0x10005;
    let required_features = if shader_f16 {
        ::wgpu::Features::SHADER_F16
    } else {
        ::wgpu::Features::empty()
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&::wgpu::DeviceDescriptor {
        label: Some("rstorch-wgpu"),
        required_features,
        required_limits: limits,
        memory_hints: ::wgpu::MemoryHints::MemoryUsage,
        trace: ::wgpu::Trace::Off,
    }))
    .map_err(|error| error.to_string())?;
    let lost = record_errors(&device);
    let shader = shader_module(&device, "rstorch kernels", &[SOURCE, MATH_SOURCE].concat());
    let f16_shaders = shader_f16.then(|| F16Shaders {
        pure: shader_module(
            &device,
            "rstorch f16 kernels",
            &[F16_SOURCE, MATH_SOURCE].concat(),
        ),
        mixed: shader_module(&device, "rstorch f16 mixed kernels", F16_MIXED_SOURCE),
        output: shader_module(&device, "rstorch f16 output kernels", F16_OUTPUT_SOURCE),
        input: shader_module(&device, "rstorch f16 input kernels", F16_INPUT_SOURCE),
    });
    let bind_layout = device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
        label: Some("rstorch storage layout"),
        entries: &[
            binding_layout(0, true),
            binding_layout(1, true),
            binding_layout(2, true),
            binding_layout(3, false),
            ::wgpu::BindGroupLayoutEntry {
                ty: ::wgpu::BindingType::Buffer {
                    ty: ::wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                ..binding_layout(4, true)
            },
            binding_layout(5, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
        label: Some("rstorch pipeline layout"),
        bind_group_layouts: &[&bind_layout],
        push_constant_ranges: &[],
    });
    // WebGPU zero-initializes buffers.
    let buffer = |label, size: usize, usage| {
        device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some(label),
            size: size as u64,
            usage: ::wgpu::BufferUsages::STORAGE | usage,
            mapped_at_creation: false,
        })
    };
    let dummy = buffer("rstorch dummy", 16, ::wgpu::BufferUsages::COPY_SRC);
    let status = buffer("rstorch dummy status", 16, ::wgpu::BufferUsages::empty());
    let params = buffer(
        "rstorch params",
        BATCH_DISPATCHES * PARAM_WORDS * 4,
        ::wgpu::BufferUsages::COPY_DST,
    );
    if let Some(reason) = lost.get() {
        return Err(reason.clone());
    }
    Ok(Arc::new(Context {
        ordinal,
        device,
        serial_row_kernels,
        queue,
        shader,
        f16_shaders,
        bind_layout,
        pipeline_layout,
        pipelines: Mutex::new(HashMap::new()),
        buffers: Mutex::new(HashMap::new()),
        readbacks: Mutex::new(Vec::new()),
        batch: Mutex::new(None),
        batch_work: BATCH_WORK,
        #[cfg(test)]
        dispatches: std::sync::atomic::AtomicUsize::new(0),
        #[cfg(test)]
        submissions: std::sync::atomic::AtomicUsize::new(0),
        #[cfg(test)]
        polls: std::sync::atomic::AtomicUsize::new(0),
        #[cfg(test)]
        allocation_fault: Fault::default(),
        params,
        max_tensor_bytes,
        ledger: Ledger::default(),
        lost,
        dummy: Arc::new(dummy),
        status: Arc::new(status),
    }))
}

fn shader_module(
    device: &::wgpu::Device,
    label: &'static str,
    source: &str,
) -> ::wgpu::ShaderModule {
    device.create_shader_module(::wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: ::wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn binding_layout(binding: u32, read_only: bool) -> ::wgpu::BindGroupLayoutEntry {
    ::wgpu::BindGroupLayoutEntry {
        binding,
        visibility: ::wgpu::ShaderStages::COMPUTE,
        ty: ::wgpu::BindingType::Buffer {
            ty: ::wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl WgpuStorage {
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn device(&self) -> Device {
        Device::Wgpu(self.context.ordinal)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Report what was found out by a read of this storage: the first bounds
    /// check behind it that failed.
    fn check(&self) -> Result<()> {
        validation::report(&self.validations)?;
        if READS_REPORT_FOR_THE_DEVICE {
            return self.context.ledger.report_first();
        }
        Ok(())
    }
}

fn words(dtype: DType) -> Option<usize> {
    match dtype {
        DType::F32 | DType::Bool => Some(1),
        DType::I64 => Some(2),
        DType::F16 | DType::BF16 | DType::F64 => None,
    }
}

fn element_bytes(dtype: DType) -> Option<usize> {
    match dtype {
        DType::F16 => Some(2),
        DType::F32 | DType::Bool => Some(4),
        DType::I64 => Some(8),
        DType::BF16 | DType::F64 => None,
    }
}

fn bytes_of_words(values: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding, and the byte slice has the same lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 4) }
}

fn bytes_of_f16(values: &[half::f16]) -> &[u8] {
    // SAFETY: f16 has no padding, and the byte slice has the same lifetime.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 2) }
}

/// `value` narrowed to `dtype`, as the storage words a kernel writes.
fn scalar_words(dtype: DType, value: f64) -> [u32; 2] {
    let bits = match dtype {
        DType::I64 => (value as i64) as u64,
        DType::Bool => u64::from(value != 0.0),
        _ => u64::from((value as f32).to_bits()),
    };
    [bits as u32, (bits >> 32) as u32]
}

/// `groups` workgroups as a two-dimensional grid; the kernels skip the unused
/// tail of the last row.
fn grid(groups: u32) -> [u32; 2] {
    [groups.min(MAX_GROUPS), groups.div_ceil(MAX_GROUPS)]
}

fn u32_checked(value: usize, op: &'static str) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::InvalidArg {
        op,
        msg: format!("wgpu address {value} exceeds the portable u32 kernel limit"),
    })
}

fn descriptor(
    params: &mut [u32; PARAM_WORDS],
    base: usize,
    layout: &Layout,
    op: &'static str,
) -> Result<()> {
    if layout.rank() > MAX_RANK {
        return Err(Error::InvalidArg {
            op,
            msg: format!("wgpu kernels support rank at most {MAX_RANK}"),
        });
    }
    params[base] = u32_checked(layout.offset(), op)?;
    params[base + 1] = layout.rank() as u32;
    for (i, (&dim, &stride)) in layout.dims().iter().zip(layout.strides()).enumerate() {
        params[base + 2 + i] = u32_checked(dim, op)?;
        params[base + 10 + i] = u32_checked(stride, op)?;
    }
    Ok(())
}

fn virtual_descriptor(
    params: &mut [u32; PARAM_WORDS],
    base: usize,
    layout: &Layout,
    dims: &[usize],
    strides: &[usize],
    op: &'static str,
) -> Result<()> {
    params[base] = u32_checked(layout.offset(), op)?;
    params[base + 1] = dims.len() as u32;
    for (i, (&dim, &stride)) in dims.iter().zip(strides).enumerate() {
        params[base + 2 + i] = u32_checked(dim, op)?;
        params[base + 10 + i] = u32_checked(stride, op)?;
    }
    Ok(())
}

/// `ordinal` is the WGPU device the caller is running on, and is what a
/// non-WGPU view is reported against: `view.device()` describes the storage
/// that is *present*, so using it on both sides of the mismatch would print
/// "expected cpu, got cpu" and never name the backend actually asked for.
fn storage<'a>(view: View<'a>, op: &'static str, ordinal: usize) -> Result<&'a WgpuStorage> {
    match view.storage() {
        Storage::Wgpu(value) => Ok(value),
        other => Err(Error::device_mismatch(
            op,
            Device::Wgpu(ordinal),
            other.device(),
        )),
    }
}

/// Locks a cache even if a panic poisoned it: entries are added only once
/// complete, so what it holds is always usable.
fn lock_cache<T>(cache: &Mutex<T>) -> MutexGuard<'_, T> {
    cache.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Context {
    fn pipeline(&self, entry: &'static str) -> ::wgpu::ComputePipeline {
        let mut pipelines = lock_cache(&self.pipelines);
        pipelines
            .entry(entry)
            .or_insert_with(|| {
                let module = if entry.starts_with("f16_") {
                    let shaders = self
                        .f16_shaders
                        .as_ref()
                        .expect("F16 pipeline requested without SHADER_F16");
                    if matches!(
                        entry,
                        "f16_where"
                            | "f16_masked_fill"
                            | "f16_index_select"
                            | "f16_gather"
                            | "f16_index_add"
                            | "f16_scatter_add"
                    ) {
                        &shaders.mixed
                    } else if matches!(entry, "f16_compare" | "f16_cast_out" | "f16_arg_reduce") {
                        &shaders.output
                    } else if entry == "f16_cast_in" {
                        &shaders.input
                    } else {
                        &shaders.pure
                    }
                } else {
                    &self.shader
                };
                self.device
                    .create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&self.pipeline_layout),
                        module,
                        entry_point: Some(entry),
                        compilation_options: ::wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
            })
            .clone()
    }

    /// The storage size of `len` elements, if one binding can hold it.
    fn tensor_bytes(&self, op: &'static str, len: usize, dtype: DType) -> Result<usize> {
        let width = element_bytes(dtype)
            .ok_or_else(|| Error::unsupported(op, Device::Wgpu(self.ordinal), dtype))?;
        let (limit, name) = self.max_tensor_bytes;
        len.checked_mul(width)
            .filter(|&bytes| bytes as u64 <= limit)
            .ok_or_else(|| Error::InvalidArg {
                op,
                msg: format!(
                    "{len} {dtype} elements exceed the {limit} bytes one tensor may occupy on \
                     this wgpu adapter ({name})"
                ),
            })
    }

    /// A buffer for `len` elements of `dtype`, reused if one is idle.
    fn allocate(&self, op: &'static str, len: usize, dtype: DType) -> Result<Arc<::wgpu::Buffer>> {
        let requested = self.tensor_bytes(op, len, dtype)?.max(4) as u64;
        let alignment = if requested <= 1 << 20 { 256 } else { 4096 };
        let size = requested
            .next_multiple_of(alignment)
            .min(self.max_tensor_bytes.0);
        // Held across the allocation below on purpose: releasing it early
        // would let two callers race past the reuse check and each allocate
        // a fresh buffer instead of one reusing the other's.
        let mut buffers = lock_cache(&self.buffers);
        let entries = buffers.entry(size).or_default();
        if let Some(buffer) = entries.iter().find(|buffer| Arc::strong_count(buffer) == 1) {
            return Ok(Arc::clone(buffer));
        }
        let usage = ::wgpu::BufferUsages::STORAGE
            | ::wgpu::BufferUsages::COPY_SRC
            | ::wgpu::BufferUsages::COPY_DST;
        let mut buffer = self.create_buffer(op, size, usage)?;
        if buffer.is_none() {
            drop(buffers);
            buffer = Some(self.reclaim_for(op, size, usage)?);
            buffers = lock_cache(&self.buffers);
        }
        let buffer = Arc::new(buffer.expect("reclaiming fails without one"));
        buffers.entry(size).or_default().push(Arc::clone(&buffer));
        Ok(buffer)
    }

    /// A buffer outside the pool. The caller holds none of the context's locks.
    fn new_buffer(
        &self,
        op: &'static str,
        size: u64,
        usage: ::wgpu::BufferUsages,
    ) -> Result<::wgpu::Buffer> {
        match self.create_buffer(op, size, usage)? {
            Some(buffer) => Ok(buffer),
            None => self.reclaim_for(op, size, usage),
        }
    }

    /// Try again after running out of memory. What is cached but idle may be all
    /// that is missing, and work in flight holds on to buffers until it is done.
    fn reclaim_for(
        &self,
        op: &'static str,
        size: u64,
        usage: ::wgpu::BufferUsages,
    ) -> Result<::wgpu::Buffer> {
        for entries in lock_cache(&self.buffers).values_mut() {
            entries.retain(|buffer| Arc::strong_count(buffer) > 1);
        }
        lock_cache(&self.readbacks).clear();
        self.wait(op)?;
        self.create_buffer(op, size, usage)?
            .ok_or_else(|| Error::Backend {
                op,
                msg: format!("the wgpu device could not allocate a buffer of {size} bytes"),
            })
    }

    /// `None` if the device is out of memory.
    fn create_buffer(
        &self,
        label: &'static str,
        size: u64,
        usage: ::wgpu::BufferUsages,
    ) -> Result<Option<::wgpu::Buffer>> {
        self.check_device()?;
        #[cfg(test)]
        if self.allocation_fault.strikes() {
            return Ok(None);
        }
        OUT_OF_MEMORY.set(Some(false));
        let buffer = self.device.create_buffer(&::wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        let failed = OUT_OF_MEMORY.replace(None) == Some(true);
        self.check_device()?;
        Ok((!failed).then_some(buffer))
    }

    /// A fresh buffer holding `contents`, padded to whole words. The host writes
    /// into a mapping of wgpu's own, which does not exist if the device failed.
    fn upload(&self, contents: &[u8]) -> Result<::wgpu::Buffer> {
        let size = (contents.len() as u64).next_multiple_of(4);
        let usage = ::wgpu::BufferUsages::STORAGE
            | ::wgpu::BufferUsages::COPY_SRC
            | ::wgpu::BufferUsages::COPY_DST;
        let buffer = self.new_buffer("transfer_in", size, usage)?;
        let Some(mut view) = ::wgpu::BufferSize::new(size)
            .and_then(|size| self.queue.write_buffer_with(&buffer, 0, size))
        else {
            self.check_device()?;
            return Err(Error::Backend {
                op: "transfer_in",
                msg: format!("the wgpu device could not receive {size} bytes"),
            });
        };
        let (data, padding) = view.split_at_mut(contents.len());
        data.copy_from_slice(contents);
        padding.fill(0);
        drop(view);
        self.check_device()?;
        Ok(buffer)
    }

    /// Steps of an in-order loop that one dispatch may run for each of `outputs`
    /// elements.
    fn segment(&self, outputs: usize) -> usize {
        (self.batch_work / SERIAL_STEP.max(outputs as u64)).max(1) as usize
    }

    /// An error once the device can no longer compute, the same one every time.
    fn check_device(&self) -> Result<()> {
        self.lost.get().map_or(Ok(()), |reason| {
            Err(Error::Backend {
                op: "wgpu_device",
                msg: reason.clone(),
            })
        })
    }

    // Keep this submission boundary flat: each argument maps directly to one
    // WebGPU binding or dispatch property, and bundling them would obscure the
    // low-level call sites.
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        self: &Arc<Self>,
        entry: &'static str,
        inputs: &[&WgpuStorage],
        output: Arc<::wgpu::Buffer>,
        output_len: usize,
        dispatch_len: usize,
        output_dtype: DType,
        params: &[u32; PARAM_WORDS],
        validate_indices: bool,
        workgroups: Option<u32>,
    ) -> Result<WgpuStorage> {
        self.check_device()?;
        let slot = validate_indices.then(|| self.reserve_check()).transpose()?;
        let validation = validate_indices
            .then(|| {
                // WebGPU zero-initializes buffers, and zero means "no bad index".
                let usage = ::wgpu::BufferUsages::STORAGE | ::wgpu::BufferUsages::COPY_SRC;
                self.new_buffer(entry, STATUS_BYTES as u64, usage)
            })
            .transpose()?;
        let buffers = [
            inputs
                .first()
                .map_or_else(|| self.dummy.as_ref(), |v| v.buffer.as_ref()),
            inputs
                .get(1)
                .map_or_else(|| self.dummy.as_ref(), |v| v.buffer.as_ref()),
            inputs
                .get(2)
                .map_or_else(|| self.dummy.as_ref(), |v| v.buffer.as_ref()),
        ];
        let bind_group = self.device.create_bind_group(&::wgpu::BindGroupDescriptor {
            label: Some("rstorch bind group"),
            layout: &self.bind_layout,
            entries: &[
                ::wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffers[0].as_entire_binding(),
                },
                ::wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffers[1].as_entire_binding(),
                },
                ::wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffers[2].as_entire_binding(),
                },
                ::wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
                ::wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ::wgpu::BindingResource::Buffer(::wgpu::BufferBinding {
                        buffer: &self.params,
                        offset: 0,
                        size: ::wgpu::BufferSize::new((PARAM_WORDS * 4) as u64),
                    }),
                },
                ::wgpu::BindGroupEntry {
                    binding: 5,
                    resource: validation
                        .as_ref()
                        .unwrap_or(&self.status)
                        .as_entire_binding(),
                },
            ],
        });
        // Index kernels reserve p[1] for their logical index count. If the
        // output is empty, run only this validation pass so no index is skipped.
        let indexed = validate_indices && params[1] != 0;
        if indexed && dispatch_len == 0 {
            let groups = params[1].div_ceil(WORKGROUP);
            self.record("validate_indices", &bind_group, params, groups)?;
        } else if dispatch_len != 0 {
            let groups = match workgroups {
                Some(groups) => groups,
                None => u32_checked(dispatch_len, entry)?.div_ceil(WORKGROUP),
            };
            self.record(entry, &bind_group, params, groups)?;
        }
        if indexed {
            self.record("first_bad_index", &bind_group, params, 1)?;
        }
        let sources: Vec<&Validations> = inputs.iter().map(|v| &v.validations).collect();
        let mut validations = merge_validations(&sources);
        if let (Some(buffer), Some(slot)) = (validation, slot) {
            // The kernel's name without its dtype is the operation's.
            let op = entry
                .strip_prefix("f16_")
                .or_else(|| entry.strip_prefix("i64_"))
                .unwrap_or(entry);
            let (axis, bound) = (params[2] as usize, params[3] as usize);
            let own = Validation::new(buffer, op, axis, bound, &validations);
            slot.watch(&own);
            validations = merge_validations(&[&validations, &Arc::new(vec![own])]);
        }
        Ok(WgpuStorage {
            buffer: output,
            dtype: output_dtype,
            len: output_len,
            context: Arc::clone(self),
            validations,
        })
    }

    /// Room for one more bounds check, by reading back the others if need be.
    fn reserve_check(&self) -> Result<validation::Slot<'_, ::wgpu::Buffer>> {
        loop {
            if let Some(slot) = self.ledger.reserve() {
                return Ok(slot);
            }
            self.read(&self.dummy, 0)?;
        }
    }

    /// Adds one dispatch to the open batch, submitting the batch once full and
    /// before anything that would take it past its work budget.
    fn record(
        &self,
        entry: &'static str,
        bind_group: &::wgpu::BindGroup,
        params: &[u32; PARAM_WORDS],
        groups: u32,
    ) -> Result<()> {
        #[cfg(test)]
        crate::backend::conformance::coverage::note(|| entry.to_owned());
        let pipeline = self.pipeline(entry);
        let [x, y] = grid(groups);
        // Held through the submission: a batch's parameters and commands must
        // reach the queue together.
        #[allow(clippy::significant_drop_tightening)]
        let mut open = self.open_batch(entry)?;
        let work = estimated_work(entry, params);
        if let Some(batch) = &*open
            && batch.work.saturating_add(work) > self.batch_work
        {
            self.submit(&mut open, |_| {});
        }
        let batch = open.get_or_insert_with(|| {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let pass = encoder.begin_compute_pass(&Default::default());
            Batch {
                pass: pass.forget_lifetime(),
                encoder,
                params: Vec::with_capacity(BATCH_DISPATCHES * PARAM_WORDS),
                work: 0,
            }
        });
        let offset = std::mem::size_of_val(batch.params.as_slice()) as u32;
        batch.params.extend_from_slice(params);
        batch.pass.set_pipeline(&pipeline);
        batch.pass.set_bind_group(0, bind_group, &[offset]);
        batch.pass.dispatch_workgroups(x, y, 1);
        #[cfg(test)]
        self.dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        batch.work = batch.work.saturating_add(work);
        if batch.work >= self.batch_work || batch.params.len() == BATCH_DISPATCHES * PARAM_WORDS {
            self.submit(&mut open, |_| {});
        }
        Ok(())
    }

    /// A panic while recording or submitting loses the open batch. Tensors
    /// computed in it can never be read, so every later use of the device reports
    /// that instead.
    fn open_batch(&self, op: &'static str) -> Result<MutexGuard<'_, Option<Batch>>> {
        self.batch.lock().map_err(|_| Error::Backend {
            op,
            msg: "an earlier submission to this wgpu device failed".to_owned(),
        })
    }

    /// Submits the open batch, if any, followed by what `finish` encodes.
    fn submit(&self, open: &mut Option<Batch>, finish: impl FnOnce(&mut ::wgpu::CommandEncoder)) {
        let mut encoder = match open.take() {
            Some(batch) => {
                drop(batch.pass);
                // Applied when this submission starts, so after every earlier
                // batch has finished with the slots.
                self.queue
                    .write_buffer(&self.params, 0, bytes_of_words(&batch.params));
                batch.encoder
            }
            None => self.device.create_command_encoder(&Default::default()),
        };
        finish(&mut encoder);
        self.queue.submit([encoder.finish()]);
        #[cfg(test)]
        self.submissions
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Settles every verdict that is still unread and returns the first `bytes`
    /// bytes of `source`, all in one round trip.
    fn read(&self, source: &::wgpu::Buffer, bytes: usize) -> Result<Vec<u8>> {
        let unread = self.ledger.unread();
        let data_at = unread.len() * STATUS_BYTES;
        let requested = (data_at + bytes).next_multiple_of(4) as u64;
        if requested == 0 {
            // Still a host boundary, with nothing to copy.
            self.wait("transfer_out")?;
            return Ok(Vec::new());
        }
        if requested > self.device.limits().max_buffer_size && !unread.is_empty() && bytes != 0 {
            self.read(source, 0)?;
            return self.read(source, bytes);
        }
        // Out of the pool for the whole read and back only once unmapped: after
        // a failure it may still be mapped, so then it is dropped.
        let staging = self.take_staging(requested)?;
        let mut open = self.open_batch("transfer_out")?;
        self.submit(&mut open, |encoder| {
            for (slot, validation) in unread.iter().enumerate() {
                let at = (slot * STATUS_BYTES) as u64;
                let status = &validation.status;
                encoder.copy_buffer_to_buffer(status, 0, &staging, at, STATUS_BYTES as u64);
            }
            if bytes != 0 {
                let at = data_at as u64;
                encoder.copy_buffer_to_buffer(source, 0, &staging, at, requested - at);
            }
        });
        drop(open);
        let (send, recv) = mpsc::sync_channel(1);
        staging
            .slice(..requested)
            .map_async(::wgpu::MapMode::Read, move |result| {
                let _ = send.send(result);
            });
        self.poll("transfer_out")?;
        recv.recv_timeout(CALLBACK_TIMEOUT)
            .map_err(|error| Error::Backend {
                op: "transfer_out",
                msg: error.to_string(),
            })?
            .map_err(|error| Error::Backend {
                op: "transfer_out",
                msg: error.to_string(),
            })?;
        let result = {
            let mapped = staging.slice(..requested).get_mapped_range();
            let (statuses, _) = mapped[..data_at].as_chunks::<STATUS_BYTES>();
            let failed = statuses
                .iter()
                .any(|status| status[..4].iter().any(|&byte| byte != 0));
            let _publishing = failed.then(Publishing::begin);
            for (validation, status) in unread.iter().zip(statuses) {
                let word = |at: usize| u32::from_ne_bytes(status[at..at + 4].try_into().unwrap());
                let index = (u64::from(word(4)) | (u64::from(word(8)) << 32)) as i64;
                // Another reader may have settled it first, to the same value.
                let _ = validation.verdict.set((word(0) != 0).then_some(index));
            }
            mapped[data_at..data_at + bytes].to_vec()
        };
        self.ledger.settle();
        staging.unmap();
        self.return_staging(staging);
        Ok(result)
    }

    /// The smallest idle staging buffer that holds `bytes`, or a new one.
    fn take_staging(&self, bytes: u64) -> Result<::wgpu::Buffer> {
        let mut idle = lock_cache(&self.readbacks);
        let fitting = (0..idle.len())
            .filter(|&at| idle[at].size() >= bytes)
            .min_by_key(|&at| idle[at].size());
        if let Some(at) = fitting {
            return Ok(idle.remove(at));
        }
        drop(idle);
        // Sizes that will be pooled are rounded up generously, so that results
        // of similar size, or with a few more verdicts, share a buffer.
        let size = if bytes <= STAGING_POOL_BYTES {
            bytes.next_power_of_two().max(4096)
        } else {
            bytes
        };
        let usage = ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST;
        self.new_buffer("transfer_out", size, usage)
    }

    /// Keeps an unmapped staging buffer for reuse, dropping the least recently
    /// used ones beyond [`STAGING_POOL_BYTES`].
    fn return_staging(&self, staging: ::wgpu::Buffer) {
        let mut idle = lock_cache(&self.readbacks);
        idle.push(staging);
        while idle.iter().map(::wgpu::Buffer::size).sum::<u64>() > STAGING_POOL_BYTES {
            idle.remove(0);
        }
    }

    /// Submits the open batch and blocks until the queue is empty.
    fn wait(&self, op: &'static str) -> Result<()> {
        self.submit(&mut *self.open_batch(op)?, |_| {});
        self.poll(op)
    }

    /// Blocks until the submitted work is done, for at most the minute wgpu
    /// allows it. A command buffer that a Metal driver gives up on is only
    /// noticed through that, if at all: wgpu does not look at its status.
    fn poll(&self, op: &'static str) -> Result<()> {
        #[cfg(test)]
        self.polls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.check_device()?;
        // wgpu panics if the device is lost during the wait. It holds none of
        // its locks by then. Nothing can be done about it under `panic = "abort"`.
        let polled = catch_unwind(AssertUnwindSafe(|| {
            self.device.poll(::wgpu::PollType::Wait)
        }));
        if polled.is_err() {
            let _ = self.lost.set("the wgpu device was lost".to_owned());
        }
        self.check_device()?;
        match polled {
            Ok(Err(error)) => Err(Error::Backend {
                op,
                msg: format!("the wgpu device did not finish its work: {error:?}"),
            }),
            _ => Ok(()),
        }
    }
}

/// The code of `ReduceOp::Prod` in the shaders.
const PRODUCT: u32 = 4;

/// Inner-loop iterations of one dispatch, from the parameters its kernel reads:
/// output elements times the loop each of them runs.
fn estimated_work(entry: &str, params: &[u32; PARAM_WORDS]) -> u64 {
    let product = |slots: &[usize]| {
        slots.iter().fold(1u64, |product, &slot| {
            product.saturating_mul(u64::from(params[slot]))
        })
    };
    let serial = |steps: u64| u64::from(params[0]).max(SERIAL_STEP).saturating_mul(steps);
    match entry.strip_prefix("f16_").unwrap_or(entry) {
        "reduce" if params[2] == PRODUCT => serial(u64::from(params[4])),
        "arg_reduce" => serial(u64::from(params[4] - params[6])),
        "matmul" | "index_add" | "scatter_add" => serial(u64::from(params[4])),
        "reduce" => product(&[0, 4]),
        // Long division, a bit at a time.
        "i64_binary" | "i64_binary_scalar" if params[2] == 3 => product(&[0]).saturating_mul(64),
        // Slots: 3 batch, 4 input channels, 7 output channels, 14-15 kernel
        // size, 16-17 output size, 22-23 stride.
        "conv" => match params[2] {
            _ if params[1] != 0 => {
                let mut whole = *params;
                whole[0] -= std::mem::take(&mut whole[1]);
                estimated_work(entry, &whole)
            }
            0 => product(&[0, 4, 14, 15]),
            1 | 2 => product(&[0, 14, 15]),
            3 => product(&[0, 7, 14, 15]),
            4 => product(&[0, 3, 16, 17]),
            // Every window over an element, and all of each.
            _ => [(14, 22), (15, 23)]
                .iter()
                .map(|&(kernel, stride)| u64::from(params[kernel].div_ceil(params[stride].max(1))))
                .fold(product(&[0, 14, 15]), u64::saturating_mul),
        },
        "validate_indices" => product(&[1]),
        "first_bad_index" => 1,
        _ => product(&[0]),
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
        // Declined by the caller; the op layer composes it.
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

/// The batch shape that the leading axes of two `matmul` operands broadcast to.
fn matmul_batch(lhs: &Layout, rhs: &Layout) -> Result<crate::shape::Shape> {
    let batch = |layout: &Layout| {
        let dims = layout.dims();
        crate::shape::Shape::from(dims[..dims.len() - 2].to_vec())
    };
    batch(lhs).broadcast_with(&batch(rhs), "matmul")
}

impl WgpuBackend {
    fn compute(
        &self,
        entry: &'static str,
        inputs: &[View<'_>],
        dtype: DType,
        len: usize,
        mut params: [u32; PARAM_WORDS],
        validate: bool,
    ) -> Result<Storage> {
        params[0] = u32_checked(len, entry)?;
        self.compute_into(None, entry, inputs, dtype, len, params, validate)
            .map(Storage::Wgpu)
    }

    /// [`compute`](Self::compute) into `output`, if there is one already. The
    /// caller has set `params[0]`.
    #[allow(clippy::too_many_arguments)]
    fn compute_into(
        &self,
        output: Option<WgpuStorage>,
        entry: &'static str,
        inputs: &[View<'_>],
        dtype: DType,
        len: usize,
        mut params: [u32; PARAM_WORDS],
        validate: bool,
    ) -> Result<WgpuStorage> {
        let context = context(self.ordinal)?;
        if dtype == DType::F16 && context.f16_shaders.is_none() {
            return Err(Error::unsupported(entry, Device::Wgpu(self.ordinal), dtype));
        }
        let values = inputs
            .iter()
            .map(|view| storage(*view, entry, self.ordinal))
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !Arc::ptr_eq(&value.context, &context))
        {
            return Err(Error::DeviceMismatch {
                op: entry,
                expected: Device::Wgpu(self.ordinal),
                got: inputs[0].device(),
            });
        }
        for (view, base) in inputs.iter().zip([8usize, 26, 44]) {
            descriptor(&mut params, base, view.layout(), entry)?;
        }
        let output = match output {
            Some(output) => output.buffer,
            None => context.allocate(entry, len, dtype)?,
        };
        // A convolution may be asked for a part of its output only.
        let first = if validate { 0 } else { params[1] };
        let threads = (params[0] - first) as usize;
        context.dispatch(
            entry, &values, output, len, threads, dtype, &params, validate, None,
        )
    }

    /// One reduction dispatch. With `resume`, a product carries on from what
    /// `output` holds.
    fn reduce_into(
        &self,
        op: ReduceOp,
        x: View<'_>,
        axis: usize,
        output: Arc<::wgpu::Buffer>,
        resume: bool,
    ) -> Result<Storage> {
        let layout = x.layout();
        let count = layout.dims()[axis];
        let len = layout.num_elements() / count;
        let mut p = [0; 64];
        p[2] = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Max => 2,
            ReduceOp::Min => 3,
            ReduceOp::Prod => PRODUCT,
        };
        p[3] = axis as u32;
        p[4] = u32_checked(count, "reduce")?;
        p[5] = u32::from(axis + 1 == layout.rank() && layout.is_contiguous());
        p[6] = u32::from(resume);
        p[0] = u32_checked(len, "reduce")?;
        descriptor(&mut p, 8, layout, "reduce")?;
        let context = context(self.ordinal)?;
        let input = storage(x, "reduce", self.ordinal)?;
        if !Arc::ptr_eq(&input.context, &context) {
            return Err(Error::DeviceMismatch {
                op: "reduce",
                expected: Device::Wgpu(self.ordinal),
                got: input.device(),
            });
        }
        context
            .dispatch(
                if x.dtype() == DType::F16 {
                    "f16_reduce"
                } else {
                    "reduce"
                },
                &[input],
                output,
                len,
                len,
                x.dtype(),
                &p,
                false,
                Some(p[0]),
            )
            .map(Storage::Wgpu)
    }

    /// `prod` along an axis too long for one dispatch: every `segment` elements
    /// get their own, which multiplies on from the last one's result. The factors
    /// keep their order, so the result has the bits a single dispatch would give.
    fn long_product(&self, x: View<'_>, axis: usize, segment: usize) -> Result<Storage> {
        let layout = x.layout();
        let count = layout.dims()[axis];
        let len = layout.num_elements() / count;
        let half = x.dtype() == DType::F16;
        let output = context(self.ordinal)?.allocate("reduce", len, DType::F32)?;
        let mut product = None;
        for start in (0..count).step_by(segment) {
            let part = self.part(x, axis, start, segment.min(count - start), half)?;
            let output = Arc::clone(&output);
            product =
                Some(self.reduce_into(ReduceOp::Prod, part.view(), axis, output, start != 0)?);
        }
        let product = product.expect("an axis too long for one dispatch is not empty");
        self.narrowed(product, half)
    }

    /// `argmax` or `argmin` in dispatches of at most `segment` positions, each of
    /// which goes on from the best position of those before.
    fn arg_reduce_by(
        &self,
        op: ArgReduceOp,
        x: View<'_>,
        axis: usize,
        segment: usize,
    ) -> Result<Storage> {
        let dtype = self.float_dtype("arg_reduce", &[x])?;
        let entry = if dtype == DType::F16 {
            "f16_arg_reduce"
        } else {
            "arg_reduce"
        };
        let count = x.layout().dims()[axis];
        let len = x.layout().num_elements() / count;
        let mut p = [0; 64];
        p[0] = u32_checked(len, "arg_reduce")?;
        p[2] = u32::from(op == ArgReduceOp::ArgMin);
        p[3] = axis as u32;
        let mut best = None;
        for start in (0..count).step_by(segment) {
            p[4] = u32_checked((start + segment).min(count), "arg_reduce")?;
            p[6] = start as u32;
            best = Some(self.compute_into(best, entry, &[x], DType::I64, len, p, false)?);
        }
        let best = best.expect("the op layer refuses an empty axis");
        Ok(Storage::Wgpu(best))
    }

    /// One dispatch of a matrix product, added on to `sum` if there is one.
    fn matmul_into(
        &self,
        sum: Option<WgpuStorage>,
        lhs: View<'_>,
        rhs: View<'_>,
    ) -> Result<WgpuStorage> {
        let dtype = self.float_dtype("matmul", &[lhs, rhs])?;
        let ld = lhs.layout().dims();
        let rd = rhs.layout().dims();
        let (m, k, n) = (ld[ld.len() - 2], ld[ld.len() - 1], rd[rd.len() - 1]);
        let batch_dims = matmul_batch(lhs.layout(), rhs.layout())?;
        let batch = batch_dims.num_elements();
        let rank = batch_dims.rank() + 2;
        if rank > MAX_RANK {
            return Err(Error::unsupported("matmul", lhs.device(), lhs.dtype()));
        }
        let expand = |layout: &Layout, dims: &[usize], batch: &[usize]| {
            let prefix = &dims[..dims.len() - 2];
            let pad = batch.len() - prefix.len();
            let mut vd = batch.to_vec();
            vd.extend_from_slice(&dims[dims.len() - 2..]);
            let mut vs = vec![0; pad];
            for (i, &d) in prefix.iter().enumerate() {
                vs.push(if d == 1 && batch[pad + i] != 1 {
                    0
                } else {
                    layout.strides()[i]
                });
            }
            vs.extend_from_slice(&layout.strides()[dims.len() - 2..]);
            (vd, vs)
        };
        let (av, as_) = expand(lhs.layout(), ld, batch_dims.dims());
        let (bv, bs) = expand(rhs.layout(), rd, batch_dims.dims());
        let mut p = [0; 64];
        p[0] = u32_checked(batch * m * n, "matmul")?;
        p[2] = m as u32;
        p[3] = n as u32;
        p[4] = k as u32;
        virtual_descriptor(&mut p, 8, lhs.layout(), &av, &as_, "matmul")?;
        virtual_descriptor(&mut p, 26, rhs.layout(), &bv, &bs, "matmul")?;
        let context = context(self.ordinal)?;
        let a = storage(lhs, "matmul", self.ordinal)?;
        let b = storage(rhs, "matmul", self.ordinal)?;
        p[6] = u32::from(sum.is_some());
        let output = match sum {
            Some(sum) => sum.buffer,
            None => context.allocate("matmul", batch * m * n, dtype)?,
        };
        context.dispatch(
            if dtype == DType::F16 {
                "f16_matmul"
            } else {
                "matmul"
            },
            &[a, b],
            output,
            batch * m * n,
            batch * m * n,
            dtype,
            &p,
            false,
            None,
        )
    }

    /// A matrix product too deep for one dispatch: every `segment` columns of
    /// `lhs` and rows of `rhs` get their own, which adds on to the sums so far.
    /// The terms keep their order, so the result has the bits a single dispatch
    /// would give.
    fn long_matmul(&self, lhs: View<'_>, rhs: View<'_>, segment: usize) -> Result<Storage> {
        let half = lhs.dtype() == DType::F16;
        let (left, right) = (lhs.layout().rank() - 1, rhs.layout().rank() - 2);
        let depth = lhs.layout().dims()[left];
        let mut sum = None;
        for start in (0..depth).step_by(segment) {
            let part = segment.min(depth - start);
            let lhs = self.part(lhs, left, start, part, half)?;
            let rhs = self.part(rhs, right, start, part, half)?;
            sum = Some(self.matmul_into(sum, lhs.view(), rhs.view())?);
        }
        let sum = sum.expect("a product too deep for one dispatch is not empty");
        self.narrowed(Storage::Wgpu(sum), half)
    }

    /// `index_add` (`by_slice`) or `scatter_add` of more indices than one dispatch
    /// may compare every element of `x` with: each `segment` of them adds to the
    /// result of those before, in the order a single dispatch would.
    fn long_add(
        &self,
        by_slice: bool,
        x: View<'_>,
        axis: usize,
        indices: View<'_>,
        src: View<'_>,
        segment: usize,
    ) -> Result<Storage> {
        let half = x.dtype() == DType::F16;
        let index_axis = if by_slice { 0 } else { axis };
        let count = indices.layout().dims()[index_axis];
        let mut sum = self.part(x, 0, 0, x.layout().dims()[0], half)?;
        for start in (0..count).step_by(segment) {
            let part = segment.min(count - start);
            let indices = self.part(indices, index_axis, start, part, false)?;
            let src = self.part(src, axis, start, part, half)?;
            let (so_far, indices, src) = (sum.view(), indices.view(), src.view());
            let next = if by_slice {
                self.index_add(so_far, axis, indices, src)
            } else {
                self.scatter_add(so_far, axis, indices, src)
            }?;
            let layout = Layout::contiguous(x.layout().dims())?;
            sum = Part {
                storage: next,
                layout,
            };
        }
        self.narrowed(sum.storage, half)
    }

    /// A convolution or pooling in dispatches of at most `part` output elements,
    /// or as many as one may compute.
    fn conv_with(
        &self,
        op: ConvOp,
        inputs: &[View<'_>],
        params: &Conv2dParams,
        part: Option<usize>,
    ) -> Result<Storage> {
        let dtype = self.float_dtype("conv", inputs)?;
        let geo = match op {
            ConvOp::Conv2d => Conv2dGeometry::conv2d(
                "conv2d",
                inputs[0].layout().dims(),
                inputs[1].layout().dims(),
                params,
            )?,
            ConvOp::MaxPool2d | ConvOp::AvgPool2d => {
                Conv2dGeometry::pool("pool2d", inputs[0].layout().dims(), params)?
            }
            ConvOp::Conv2dInputGrad => Conv2dGeometry::conv2d(
                "conv2d_backward",
                inputs[2].layout().dims(),
                inputs[1].layout().dims(),
                params,
            )?,
            ConvOp::Conv2dWeightGrad => Conv2dGeometry::conv2d(
                "conv2d_backward",
                inputs[1].layout().dims(),
                inputs[2].layout().dims(),
                params,
            )?,
            ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward => {
                Conv2dGeometry::pool("pool2d_backward", inputs[1].layout().dims(), params)?
            }
        };
        let output_dims = match op {
            ConvOp::Conv2d | ConvOp::MaxPool2d | ConvOp::AvgPool2d => geo.output_dims(),
            ConvOp::Conv2dInputGrad | ConvOp::MaxPool2dBackward | ConvOp::AvgPool2dBackward => {
                geo.input_dims()
            }
            ConvOp::Conv2dWeightGrad => geo.weight_dims(),
        };
        let d = geo.input_dims();
        let w = geo.weight_dims();
        let o = geo.output_dims();
        let mut p = [0; 64];
        p[2] = match op {
            ConvOp::Conv2d => 0,
            ConvOp::MaxPool2d => 1,
            ConvOp::AvgPool2d => 2,
            ConvOp::Conv2dInputGrad => 3,
            ConvOp::Conv2dWeightGrad => 4,
            ConvOp::MaxPool2dBackward => 5,
            ConvOp::AvgPool2dBackward => 6,
        };
        p[3..8].copy_from_slice(&[
            d[0] as u32,
            d[1] as u32,
            d[2] as u32,
            d[3] as u32,
            w[0] as u32,
        ]);
        p[14..18].copy_from_slice(&[w[2] as u32, w[3] as u32, o[2] as u32, o[3] as u32]);
        p[22..26].copy_from_slice(&[
            params.stride.0 as u32,
            params.stride.1 as u32,
            params.padding.0 as u32,
            params.padding.1 as u32,
        ]);
        let pool = matches!(
            op,
            ConvOp::MaxPool2d
                | ConvOp::AvgPool2d
                | ConvOp::MaxPool2dBackward
                | ConvOp::AvgPool2dBackward
        );
        p[32] = if pool { 1 } else { params.dilation.0 as u32 };
        p[33] = if pool { 1 } else { params.dilation.1 as u32 };
        let entry = if dtype == DType::F16 {
            "f16_conv"
        } else {
            "conv"
        };
        let len: usize = output_dims.into_iter().product();
        // What one element takes. The elements of a dispatch run side by side,
        // down to where fewer of them would not be any faster.
        p[0] = 1;
        let work = estimated_work(entry, &p).max(1);
        let most = (context(self.ordinal)?.batch_work / work).max(SERIAL_STEP) as usize;
        let part = part.unwrap_or(most);
        let mut output = None;
        for first in (0..len.max(1)).step_by(part) {
            p[1] = u32_checked(first, entry)?;
            p[0] = u32_checked((first + part).min(len), entry)?;
            output = Some(self.compute_into(output, entry, inputs, dtype, len, p, false)?);
        }
        Ok(Storage::Wgpu(output.expect("there is at least one part")))
    }

    /// `x` narrowed along `axis`. A result that takes several dispatches is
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
    fn narrowed(&self, x: Storage, half: bool) -> Result<Storage> {
        if !half {
            return Ok(x);
        }
        let dense = Layout::contiguous([x.len()])?;
        self.cast(View::new(&x, &dense), DType::F16)
    }

    /// The dtype all `views` share, if it is one of `allowed` and this adapter
    /// can compute in it.
    fn shared_dtype(
        &self,
        op: &'static str,
        views: &[View<'_>],
        allowed: &[DType],
    ) -> Result<DType> {
        let dtype = views.first().map_or(DType::F32, View::dtype);
        if !allowed.contains(&dtype)
            || views.iter().any(|view| view.dtype() != dtype)
            || (dtype == DType::F16 && !supports_f16(Device::Wgpu(self.ordinal)))
        {
            return Err(Error::unsupported(op, Device::Wgpu(self.ordinal), dtype));
        }
        Ok(dtype)
    }

    fn float_dtype(&self, op: &'static str, views: &[View<'_>]) -> Result<DType> {
        self.shared_dtype(op, views, &[DType::F16, DType::F32])
    }

    fn numeric_dtype(&self, op: &'static str, views: &[View<'_>]) -> Result<DType> {
        self.shared_dtype(op, views, &[DType::F16, DType::F32, DType::I64])
    }

    fn stored_dtype(&self, op: &'static str, views: &[View<'_>]) -> Result<DType> {
        self.shared_dtype(
            op,
            views,
            &[DType::F16, DType::F32, DType::I64, DType::Bool],
        )
    }
}

impl BackendOps for WgpuBackend {
    fn transfer_in(&self, host: CpuStorage) -> Result<Storage> {
        let dtype = host.dtype();
        let context = context(self.ordinal)?;
        context.tensor_bytes("transfer_in", host.len(), dtype)?;
        if dtype == DType::F16 && context.f16_shaders.is_none() {
            return Err(Error::unsupported(
                "transfer_in",
                Device::Wgpu(self.ordinal),
                dtype,
            ));
        }
        let len = host.len();
        let f16_data = match &host {
            CpuStorage::F16(values) => Some(bytes_of_f16(values).to_vec()),
            _ => None,
        };
        let data: Vec<u32> = match host {
            CpuStorage::F32(values) => values.iter().map(|v| v.to_bits()).collect(),
            CpuStorage::I64(values) => values
                .iter()
                .flat_map(|v| {
                    let bits = *v as u64;
                    [bits as u32, (bits >> 32) as u32]
                })
                .collect(),
            CpuStorage::Bool(values) => values.iter().map(|v| u32::from(*v)).collect(),
            CpuStorage::F16(_) => Vec::new(),
            CpuStorage::BF16(_) | CpuStorage::F64(_) => unreachable!(),
        };
        let contents = f16_data.as_deref().unwrap_or_else(|| bytes_of_words(&data));
        let buffer = if contents.is_empty() {
            context.allocate("transfer_in", 0, dtype)?
        } else {
            Arc::new(context.upload(contents)?)
        };
        Ok(Storage::Wgpu(WgpuStorage {
            buffer,
            dtype,
            len,
            context,
            validations: Validations::default(),
        }))
    }

    fn transfer_out(&self, x: View<'_>) -> Result<CpuStorage> {
        let source = storage(x, "transfer_out", self.ordinal)?;
        let dense = if x.layout().is_contiguous()
            && x.layout().offset() == 0
            && x.layout().num_elements() == source.len
        {
            source.clone()
        } else {
            match self.copy_strided(x)? {
                Storage::Wgpu(v) => v,
                _ => unreachable!(),
            }
        };
        let bytes = dense.context.read(
            &dense.buffer,
            dense.len * element_bytes(dense.dtype).unwrap(),
        )?;
        dense.check()?;
        if dense.dtype == DType::F16 {
            return Ok(CpuStorage::F16(Arc::new(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&v| half::f16::from_bits(u16::from_ne_bytes(v)))
                    .collect(),
            )));
        }
        let raw: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| u32::from_ne_bytes(v))
            .collect();
        Ok(match dense.dtype {
            DType::F32 => CpuStorage::F32(Arc::new(raw.into_iter().map(f32::from_bits).collect())),
            DType::Bool => CpuStorage::Bool(Arc::new(raw.into_iter().map(|v| v != 0).collect())),
            DType::I64 => CpuStorage::I64(Arc::new(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| (u64::from(v[0]) | (u64::from(v[1]) << 32)) as i64)
                    .collect(),
            )),
            _ => unreachable!(),
        })
    }

    /// Submit the open batch and wait for the adapter's queue to empty.
    fn synchronize(&self) -> Result<()> {
        let context = context(self.ordinal)?;
        context.read(&context.dummy, 0)?;
        context.ledger.report_first()
    }

    fn settle(&self, x: &Storage) -> Result<()> {
        let Storage::Wgpu(x) = x else {
            return self.synchronize();
        };
        x.context.read(&x.context.dummy, 0)?;
        x.check()
    }

    fn known_failure(&self, x: &Storage) -> Option<Arc<dyn Deferred>> {
        let Storage::Wgpu(x) = x else { return None };
        let failure = validation::known_failure(&x.validations)?;
        Some(Arc::clone(failure) as Arc<dyn Deferred>)
    }

    fn copy_strided(&self, x: View<'_>) -> Result<Storage> {
        if x.dtype() == DType::F16 {
            if !supports_f16(x.device()) {
                return Err(Error::unsupported("copy", x.device(), x.dtype()));
            }
            let mut params = [0; 64];
            let output = Layout::contiguous(x.layout().dims())?;
            params[3] = u32::from(x.layout().is_contiguous());
            params[4] = 1;
            descriptor(&mut params, 26, &output, "copy")?;
            return self.compute(
                "f16_copy",
                &[x],
                DType::F16,
                x.layout().num_elements(),
                params,
                false,
            );
        }
        let word_count =
            words(x.dtype()).ok_or_else(|| Error::unsupported("copy", x.device(), x.dtype()))?;
        let mut params = [0; 64];
        params[2] = word_count as u32;
        let output = Layout::contiguous(x.layout().dims())?;
        params[3] = u32::from(x.layout().is_contiguous());
        params[4] = 1;
        descriptor(&mut params, 26, &output, "copy")?;
        self.compute(
            "copy_words",
            &[x],
            x.dtype(),
            x.layout().num_elements(),
            params,
            false,
        )
    }

    fn inherit_checks(&self, value: &Storage, source: &Storage) -> Result<Option<Storage>> {
        // A deferred expression has no checks of its own until it has run.
        // Nothing fuses on this backend, so running `source` now costs what it
        // would later; `value` stays deferred unless there is a check to add.
        let Storage::Wgpu(source) = source.ready()? else {
            return Ok(None);
        };
        if source.validations.is_empty() {
            return Ok(None);
        }
        let Storage::Wgpu(value) = value.ready()? else {
            return Ok(None);
        };
        // Another adapter's checks were settled when the data left it.
        if Arc::ptr_eq(&value.validations, &source.validations)
            || !Arc::ptr_eq(&value.context, &source.context)
        {
            return Ok(None);
        }
        let checks = [&source.validations, &value.validations];
        Ok(Some(Storage::Wgpu(WgpuStorage {
            validations: merge_validations(&checks),
            ..value.clone()
        })))
    }

    fn copy_into(&self, src: View<'_>, dst: &mut Storage, dst_layout: &Layout) -> Result<()> {
        let Storage::Wgpu(target) = dst else {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: src.device(),
                got: dst.device(),
            });
        };
        if src.dtype() != target.dtype {
            return Err(Error::DTypeMismatch {
                op: "copy_into",
                expected: target.dtype,
                got: src.dtype(),
            });
        }
        let source = storage(src, "copy_into", self.ordinal)?;
        let context = context(self.ordinal)?;
        if !Arc::ptr_eq(&source.context, &context) || !Arc::ptr_eq(&target.context, &context) {
            return Err(Error::DeviceMismatch {
                op: "copy_into",
                expected: Device::Wgpu(self.ordinal),
                got: if !Arc::ptr_eq(&source.context, &context) {
                    source.device()
                } else {
                    target.device()
                },
            });
        }
        let mut params = [0; 64];
        params[0] = u32_checked(src.layout().num_elements(), "copy_into")?;
        params[2] = if src.dtype() == DType::F16 {
            if !supports_f16(src.device()) {
                return Err(Error::unsupported("copy_into", src.device(), src.dtype()));
            }
            1
        } else {
            words(src.dtype())
                .ok_or_else(|| Error::unsupported("copy_into", src.device(), src.dtype()))?
                as u32
        };
        params[3] = u32::from(src.layout().is_contiguous());
        params[4] = u32::from(dst_layout.is_contiguous());
        descriptor(&mut params, 8, src.layout(), "copy_into")?;
        descriptor(&mut params, 26, dst_layout, "copy_into")?;
        let updated = context.dispatch(
            if src.dtype() == DType::F16 {
                "f16_copy"
            } else {
                "copy_words"
            },
            &[source],
            Arc::clone(&target.buffer),
            target.len,
            src.layout().num_elements(),
            target.dtype,
            &params,
            false,
            None,
        )?;
        // The rest of the destination still depends on what was written before.
        target.validations = merge_validations(&[&target.validations, &updated.validations]);
        Ok(())
    }

    fn full(&self, len: usize, dtype: DType, value: f64) -> Result<Storage> {
        if dtype == DType::F16 {
            if !supports_f16(Device::Wgpu(self.ordinal)) {
                return Err(Error::unsupported(
                    "full",
                    Device::Wgpu(self.ordinal),
                    dtype,
                ));
            }
            let mut params = [0; 64];
            params[3] = (value as f32).to_bits();
            return self.compute("f16_full", &[], dtype, len, params, false);
        }
        let count = words(dtype)
            .ok_or_else(|| Error::unsupported("full", Device::Wgpu(self.ordinal), dtype))?;
        let mut params = [0; 64];
        params[2] = count as u32;
        params[3..5].copy_from_slice(&scalar_words(dtype, value));
        self.compute("full", &[], dtype, len, params, false)
    }

    fn cast(&self, x: View<'_>, to: DType) -> Result<Storage> {
        if x.dtype() == to {
            return self.copy_strided(x);
        }
        if x.dtype() == DType::F16 {
            if !supports_f16(x.device()) || !matches!(to, DType::F32 | DType::I64 | DType::Bool) {
                return Err(Error::unsupported("cast", x.device(), x.dtype()));
            }
            let mut params = [0; 64];
            params[2] = match to {
                DType::F32 => 0,
                DType::Bool => 1,
                DType::I64 => 2,
                _ => unreachable!(),
            };
            params[3] = u32::from(x.layout().is_contiguous());
            return self.compute(
                "f16_cast_out",
                &[x],
                to,
                x.layout().num_elements(),
                params,
                false,
            );
        }
        if to == DType::F16 {
            if !supports_f16(x.device())
                || !matches!(x.dtype(), DType::F32 | DType::I64 | DType::Bool)
            {
                return Err(Error::unsupported("cast", x.device(), x.dtype()));
            }
            let mut params = [0; 64];
            params[2] = match x.dtype() {
                DType::F32 => 0,
                DType::Bool => 1,
                DType::I64 => 2,
                _ => unreachable!(),
            };
            params[3] = u32::from(x.layout().is_contiguous());
            return self.compute(
                "f16_cast_in",
                &[x],
                DType::F16,
                x.layout().num_elements(),
                params,
                false,
            );
        }
        let code = |dtype| match dtype {
            DType::F32 => Ok(0),
            DType::Bool => Ok(1),
            DType::I64 => Ok(2),
            _ => Err(Error::unsupported("cast", x.device(), x.dtype())),
        };
        let mut params = [0; 64];
        params[2] = code(x.dtype())?;
        params[4] = code(to)?;
        params[3] = u32::from(x.layout().is_contiguous());
        self.compute(
            "cast_kernel",
            &[x],
            to,
            x.layout().num_elements(),
            params,
            false,
        )
    }

    fn binary(&self, op: BinaryOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        let dtype = self.numeric_dtype("binary", &[lhs, rhs])?;
        if dtype == DType::I64 && op == BinaryOp::Pow {
            return Err(Error::unsupported("binary", lhs.device(), dtype));
        }
        let mut p = [0; 64];
        p[2] = op_code_binary(op);
        p[5] = u32::from(lhs.layout().is_contiguous() && rhs.layout().is_contiguous());
        self.compute(
            match dtype {
                DType::F16 => "f16_binary",
                DType::I64 => "i64_binary",
                _ => "binary",
            },
            &[lhs, rhs],
            dtype,
            lhs.layout().num_elements(),
            p,
            false,
        )
    }
    fn binary_scalar(&self, op: BinaryOp, x: View<'_>, scalar: f64) -> Result<Storage> {
        let dtype = self.numeric_dtype("binary_scalar", &[x])?;
        if dtype == DType::I64 && op == BinaryOp::Pow {
            return Err(Error::unsupported("binary_scalar", x.device(), dtype));
        }
        let mut p = [0; 64];
        p[2] = op_code_binary(op);
        p[3..5].copy_from_slice(&scalar_words(dtype, scalar));
        p[5] = u32::from(x.layout().is_contiguous());
        self.compute(
            match dtype {
                DType::F16 => "f16_binary_scalar",
                DType::I64 => "i64_binary_scalar",
                _ => "binary_scalar",
            },
            &[x],
            dtype,
            x.layout().num_elements(),
            p,
            false,
        )
    }
    fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
        let dtype = self.numeric_dtype("unary", &[x])?;
        let composed = op == UnaryOp::Softplus;
        if composed || (dtype == DType::I64 && !matches!(op, UnaryOp::Neg | UnaryOp::Abs)) {
            return Err(Error::unsupported("unary", x.device(), dtype));
        }
        let mut p = [0; 64];
        p[2] = op_code_unary(op);
        p[5] = u32::from(x.layout().is_contiguous());
        self.compute(
            match dtype {
                DType::F16 => "f16_unary",
                DType::I64 => "i64_unary",
                _ => "unary",
            },
            &[x],
            dtype,
            x.layout().num_elements(),
            p,
            false,
        )
    }
    fn compare(&self, op: CmpOp, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        let dtype = self.stored_dtype("compare", &[lhs, rhs])?;
        let mut p = [0; 64];
        p[2] = op_code_cmp(op);
        p[3] = words(dtype).unwrap_or(1) as u32;
        p[5] = u32::from(lhs.layout().is_contiguous() && rhs.layout().is_contiguous());
        self.compute(
            match dtype {
                DType::F16 => "f16_compare",
                DType::F32 => "compare",
                _ => "compare_words",
            },
            &[lhs, rhs],
            DType::Bool,
            lhs.layout().num_elements(),
            p,
            false,
        )
    }
    fn where_cond(&self, cond: View<'_>, on_true: View<'_>, on_false: View<'_>) -> Result<Storage> {
        let dtype = self.stored_dtype("where", &[on_true, on_false])?;
        if cond.dtype() != DType::Bool {
            return Err(Error::unsupported("where", cond.device(), cond.dtype()));
        }
        let mut p = [0; 64];
        p[2] = words(dtype).unwrap_or(1) as u32;
        p[5] = u32::from(
            cond.layout().is_contiguous()
                && on_true.layout().is_contiguous()
                && on_false.layout().is_contiguous(),
        );
        let (entry, inputs) = if dtype == DType::F16 {
            ("f16_where", [on_true, cond, on_false])
        } else {
            ("where_cond", [cond, on_true, on_false])
        };
        let mut result = self.compute(
            entry,
            &inputs,
            dtype,
            cond.layout().num_elements(),
            p,
            false,
        )?;
        // The F16 bindings are not in operand order, and that order decides
        // which of several failed checks is reported.
        if let Storage::Wgpu(value) = &mut result {
            let checks = |view| storage(view, "where", self.ordinal).map(|v| &v.validations);
            value.validations =
                merge_validations(&[checks(cond)?, checks(on_true)?, checks(on_false)?]);
        }
        Ok(result)
    }
    fn masked_fill(&self, x: View<'_>, mask: View<'_>, value: f64) -> Result<Storage> {
        let dtype = self.stored_dtype("masked_fill", &[x])?;
        if mask.dtype() != DType::Bool {
            return Err(Error::unsupported(
                "masked_fill",
                mask.device(),
                mask.dtype(),
            ));
        }
        let mut p = [0; 64];
        p[2..4].copy_from_slice(&scalar_words(dtype, value));
        p[4] = words(dtype).unwrap_or(1) as u32;
        p[5] = u32::from(x.layout().is_contiguous() && mask.layout().is_contiguous());
        self.compute(
            if dtype == DType::F16 {
                "f16_masked_fill"
            } else {
                "masked_fill"
            },
            &[x, mask],
            dtype,
            x.layout().num_elements(),
            p,
            false,
        )
    }

    fn reduce(&self, op: ReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        let dtype = self.float_dtype("reduce", &[x])?;
        let count = x.layout().dims()[axis];
        let len = x
            .layout()
            .dims()
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != axis)
            .map(|(_, v)| v)
            .product();
        if count == 0 {
            let identity = f64::from(u8::from(op == ReduceOp::Prod));
            let filled = self.full(len, dtype, identity)?;
            // The values do not depend on the input, but whether they are a
            // valid result does.
            let checked = self.inherit_checks(&filled, x.storage())?;
            return Ok(checked.unwrap_or(filled));
        }
        let context = context(self.ordinal)?;
        if op == ReduceOp::Prod {
            let segment = context.segment(len);
            if count > segment {
                return self.long_product(x, axis, segment);
            }
        }
        let output = context.allocate("reduce", len, dtype)?;
        self.reduce_into(op, x, axis, output, false)
    }
    fn arg_reduce(&self, op: ArgReduceOp, x: View<'_>, axis: usize) -> Result<Storage> {
        let len = x.layout().num_elements() / x.layout().dims()[axis];
        self.arg_reduce_by(op, x, axis, context(self.ordinal)?.segment(len))
    }

    fn matmul(&self, lhs: View<'_>, rhs: View<'_>) -> Result<Storage> {
        self.float_dtype("matmul", &[lhs, rhs])?;
        let (l, r) = (lhs.layout().dims(), rhs.layout().dims());
        let outputs = matmul_batch(lhs.layout(), rhs.layout())?.num_elements()
            * l[l.len() - 2]
            * r[r.len() - 1];
        let segment = context(self.ordinal)?.segment(outputs);
        if l[l.len() - 1] > segment {
            return self.long_matmul(lhs, rhs, segment);
        }
        self.matmul_into(None, lhs, rhs).map(Storage::Wgpu)
    }

    fn index_select(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        let dtype = x.dtype();
        if !matches!(dtype, DType::F16 | DType::F32 | DType::I64 | DType::Bool)
            || (dtype == DType::F16 && !supports_f16(Device::Wgpu(self.ordinal)))
        {
            return Err(Error::unsupported("index_select", x.device(), dtype));
        }
        if indices.dtype() != DType::I64 {
            return Err(Error::unsupported(
                "index_select",
                indices.device(),
                indices.dtype(),
            ));
        }
        let mut dims = x.layout().dims().to_vec();
        dims[axis] = indices.layout().num_elements();
        let out = Layout::contiguous(dims)?;
        let mut p = [0; 64];
        p[2] = axis as u32;
        p[3] = u32_checked(x.layout().dims()[axis], "index_select")?;
        p[1] = u32_checked(indices.layout().num_elements(), "index_select")?;
        descriptor(&mut p, 44, &out, "index_select")?;
        self.compute(
            match dtype {
                DType::F16 => "f16_index_select",
                DType::I64 => "i64_index_select",
                DType::F32 | DType::Bool => "index_select",
                _ => unreachable!(),
            },
            &[x, indices],
            dtype,
            out.num_elements(),
            p,
            true,
        )
    }
    fn index_add(
        &self,
        x: View<'_>,
        axis: usize,
        indices: View<'_>,
        src: View<'_>,
    ) -> Result<Storage> {
        let dtype = self.float_dtype("index_add", &[x, src])?;
        if indices.dtype() != DType::I64 {
            return Err(Error::unsupported(
                "index_add",
                indices.device(),
                indices.dtype(),
            ));
        }
        let segment = context(self.ordinal)?.segment(x.layout().num_elements());
        if indices.layout().num_elements() > segment {
            return self.long_add(true, x, axis, indices, src, segment);
        }
        let mut p = [0; 64];
        p[2] = axis as u32;
        p[3] = x.layout().dims()[axis] as u32;
        p[4] = u32_checked(indices.layout().num_elements(), "index_add")?;
        p[1] = p[4];
        self.compute(
            if dtype == DType::F16 {
                "f16_index_add"
            } else {
                "index_add"
            },
            &[x, indices, src],
            dtype,
            x.layout().num_elements(),
            p,
            true,
        )
    }
    fn gather(&self, x: View<'_>, axis: usize, indices: View<'_>) -> Result<Storage> {
        let dtype = self.float_dtype("gather", &[x])?;
        if indices.dtype() != DType::I64 {
            return Err(Error::unsupported(
                "gather",
                indices.device(),
                indices.dtype(),
            ));
        }
        let mut p = [0; 64];
        p[2] = axis as u32;
        p[3] = x.layout().dims()[axis] as u32;
        p[1] = u32_checked(indices.layout().num_elements(), "gather")?;
        self.compute(
            if dtype == DType::F16 {
                "f16_gather"
            } else {
                "gather"
            },
            &[x, indices],
            dtype,
            indices.layout().num_elements(),
            p,
            true,
        )
    }
    fn scatter_add(
        &self,
        x: View<'_>,
        axis: usize,
        indices: View<'_>,
        src: View<'_>,
    ) -> Result<Storage> {
        let dtype = self.float_dtype("scatter_add", &[x, src])?;
        if indices.dtype() != DType::I64 {
            return Err(Error::unsupported(
                "scatter_add",
                indices.device(),
                indices.dtype(),
            ));
        }
        let context = context(self.ordinal)?;
        let segment = context.segment(x.layout().num_elements());
        if indices.layout().dims()[axis] > segment {
            return self.long_add(false, x, axis, indices, src, segment);
        }
        let mut p = [0; 64];
        p[0] = x.layout().num_elements() as u32;
        p[2] = axis as u32;
        p[3] = x.layout().dims()[axis] as u32;
        p[4] = u32_checked(indices.layout().dims()[axis], "scatter_add")?;
        p[1] = u32_checked(indices.layout().num_elements(), "scatter_add")?;
        descriptor(&mut p, 8, x.layout(), "scatter_add")?;
        descriptor(&mut p, 26, indices.layout(), "scatter_add")?;
        virtual_descriptor(
            &mut p,
            44,
            src.layout(),
            indices.layout().dims(),
            src.layout().strides(),
            "scatter_add",
        )?;
        let values = [
            storage(x, "scatter_add", self.ordinal)?,
            storage(indices, "scatter_add", self.ordinal)?,
            storage(src, "scatter_add", self.ordinal)?,
        ];
        let output = context.allocate("scatter_add", x.layout().num_elements(), dtype)?;
        context
            .dispatch(
                if dtype == DType::F16 {
                    "f16_scatter_add"
                } else {
                    "scatter_add"
                },
                &values,
                output,
                x.layout().num_elements(),
                x.layout().num_elements(),
                dtype,
                &p,
                true,
                None,
            )
            .map(Storage::Wgpu)
    }

    /// No device sort kernel yet: loud
    /// [`Error::Unsupported`](crate::Error::Unsupported), never a host
    /// round-trip behind the caller's back.
    fn arg_sort(&self, x: View<'_>, _axis: usize, _descending: bool) -> Result<Storage> {
        Err(Error::unsupported("arg_sort", x.device(), x.dtype()))
    }

    fn conv(&self, op: ConvOp, inputs: &[View<'_>], params: &Conv2dParams) -> Result<Storage> {
        self.conv_with(op, inputs, params, None)
    }

    fn fused(&self, op: FusedOp, inputs: &[View<'_>], scalars: &[f64]) -> Result<Vec<Storage>> {
        let dtype = inputs.first().map_or(DType::F32, View::dtype);
        let mut entry = match (op, inputs, scalars) {
            (FusedOp::Softmax, [x], []) if x.dtype() == DType::F32 => "softmax",
            (FusedOp::Softmax, [x], [])
                if x.dtype() == DType::F16 && supports_f16(Device::Wgpu(self.ordinal)) =>
            {
                "f16_softmax"
            }
            (FusedOp::LayerNorm, [x, weight, bias], [_])
                if x.dtype() == DType::F32
                    && weight.dtype() == DType::F32
                    && bias.dtype() == DType::F32 =>
            {
                "layer_norm"
            }
            (FusedOp::LayerNorm, [x, weight, bias], [_])
                if x.dtype() == DType::F16
                    && weight.dtype() == DType::F16
                    && bias.dtype() == DType::F16
                    && supports_f16(Device::Wgpu(self.ordinal)) =>
            {
                "f16_layer_norm"
            }
            _ => {
                return Err(Error::unsupported(
                    match op {
                        FusedOp::Softmax => "softmax",
                        FusedOp::LayerNorm => "layer_norm",
                        FusedOp::SgdStep => "sgd_step",
                        FusedOp::AdamStep => "adam_step",
                    },
                    Device::Wgpu(self.ordinal),
                    dtype,
                ));
            }
        };
        let x = inputs[0];
        let width = *x.layout().dims().last().ok_or_else(|| Error::InvalidArg {
            op: entry,
            msg: "fused row operation requires rank at least one".to_owned(),
        })?;
        if width == 0 {
            return Err(Error::InvalidArg {
                op: entry,
                msg: "last-axis width must be non-zero".to_owned(),
            });
        }
        let rows = x.layout().num_elements() / width;
        let context = context(self.ordinal)?;
        if context.serial_row_kernels {
            entry = match entry {
                "softmax" => "softmax_serial",
                "layer_norm" => "layer_norm_serial",
                other => other,
            };
        }
        let values = inputs
            .iter()
            .map(|view| storage(*view, entry, self.ordinal))
            .collect::<Result<Vec<_>>>()?;
        if values
            .iter()
            .any(|value| !Arc::ptr_eq(&value.context, &context))
        {
            return Err(Error::DeviceMismatch {
                op: entry,
                expected: Device::Wgpu(self.ordinal),
                got: inputs[0].device(),
            });
        }
        let mut params = [0; 64];
        params[0] = u32_checked(x.layout().num_elements(), entry)?;
        params[2] = u32_checked(rows, entry)?;
        params[3] = u32_checked(width, entry)?;
        params[5] = u32::from(inputs.iter().all(|view| view.layout().is_contiguous()));
        if let Some(&eps) = scalars.first() {
            params[4] = (eps as f32).to_bits();
        }
        for (view, base) in inputs.iter().zip([8usize, 26, 44]) {
            descriptor(&mut params, base, view.layout(), entry)?;
        }
        let output = context.allocate(entry, x.layout().num_elements(), dtype)?;
        let result = context.dispatch(
            entry,
            &values,
            output,
            x.layout().num_elements(),
            rows,
            dtype,
            &params,
            false,
            Some(if context.serial_row_kernels && dtype == DType::F32 {
                u32_checked(rows, entry)?.div_ceil(WORKGROUP)
            } else {
                u32_checked(rows, entry)?
            }),
        )?;
        Ok(vec![Storage::Wgpu(result)])
    }
}

#[cfg(test)]
pub(crate) mod tests;
