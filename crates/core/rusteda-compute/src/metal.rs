// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 RustEDA contributors

//! Native Apple Silicon Metal GPU device layer (feature `metal`): zero-dependency Objective-C
//! runtime FFI over `Metal.framework`, UMA shared buffers (`MTLResourceStorageModeShared`),
//! cached MSL compute pipelines, and single-command-buffer batched dispatches.

// Backend glue over the Metal Objective-C runtime: every `unsafe` block carries its justification.
#![allow(unsafe_code)]

use std::fmt;

use crate::GpuError;

/// Hardware metadata reported by the system default Metal device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    /// Device name reported by Metal (for example `"Apple M6"`).
    pub name: String,
    /// True on Apple Silicon Unified Memory Architecture (zero-copy CPU/GPU buffers).
    pub unified_memory: bool,
    /// True when Metal marks the device as low-power / integrated.
    pub low_power: bool,
    /// Recommended maximum GPU working set in bytes (`recommendedMaxWorkingSetSize`).
    pub recommended_max_working_set_bytes: u64,
    /// Maximum total threads per threadgroup along X.
    pub max_threads_per_threadgroup: usize,
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{GpuError, MetalDeviceInfo};
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::fmt;
    use std::marker::PhantomData;
    use std::ptr;
    use std::sync::{Mutex, OnceLock};

    use bytemuck::{Pod, Zeroable};

    pub(crate) type Id = *mut c_void;
    type Sel = *mut c_void;

    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
    const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;

    /// Three-dimensional grid/threadgroup size matching `MTLSize`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct MtlSize {
        pub width: usize,
        pub height: usize,
        pub depth: usize,
    }

    impl MtlSize {
        pub const fn new(width: usize, height: usize, depth: usize) -> Self {
            Self {
                width,
                height,
                depth,
            }
        }
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[inline]
    unsafe fn sel(name: &'static [u8]) -> Sel {
        // SAFETY: callers pass NUL-terminated static ASCII selector strings.
        unsafe { sel_registerName(name.as_ptr().cast::<c_char>()) }
    }

    #[inline]
    unsafe fn cls(name: &'static [u8]) -> Id {
        // SAFETY: callers pass NUL-terminated static ASCII class names.
        unsafe { objc_getClass(name.as_ptr().cast::<c_char>()) }
    }

    #[inline]
    unsafe fn msg_id(obj: Id, s: Sel) -> Id {
        // SAFETY: ARM64/x86_64 objc_msgSend ABI for `(id, SEL) -> id`.
        let f: unsafe extern "C" fn(Id, Sel) -> Id =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_void(obj: Id, s: Sel) {
        // SAFETY: objc_msgSend ABI for `(id, SEL) -> void`.
        let f: unsafe extern "C" fn(Id, Sel) =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_bool(obj: Id, s: Sel) -> bool {
        // SAFETY: Objective-C `BOOL` is `u8` (0 or 1) on macOS arm64/x86_64.
        let f: unsafe extern "C" fn(Id, Sel) -> u8 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) != 0 }
    }

    #[inline]
    unsafe fn msg_u64(obj: Id, s: Sel) -> u64 {
        // SAFETY: objc_msgSend ABI for `(id, SEL) -> uint64_t`.
        let f: unsafe extern "C" fn(Id, Sel) -> u64 =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_usize(obj: Id, s: Sel) -> usize {
        // SAFETY: objc_msgSend ABI for `(id, SEL) -> NSUInteger`.
        let f: unsafe extern "C" fn(Id, Sel) -> usize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_mtl_size(obj: Id, s: Sel) -> MtlSize {
        // SAFETY: `MTLSize` is 24 bytes (3 `NSUInteger`), returned in registers on arm64.
        let f: unsafe extern "C" fn(Id, Sel) -> MtlSize =
            unsafe { std::mem::transmute(objc_msgSend as *const ()) };
        unsafe { f(obj, s) }
    }

    #[inline]
    unsafe fn msg_release(obj: Id) {
        if !obj.is_null() {
            // SAFETY: `obj` is an owned Objective-C object.
            unsafe { msg_void(obj, sel(b"release\0")) };
        }
    }

    #[inline]
    unsafe fn nsstring(text: &str) -> Result<Id, GpuError> {
        let c =
            CString::new(text).map_err(|e| GpuError(format!("NUL byte in Metal string: {e}")))?;
        // SAFETY: `NSString` class and `stringWithUTF8String:` exist in Foundation.
        unsafe {
            let ns_cls = cls(b"NSString\0");
            let f: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
                std::mem::transmute(objc_msgSend as *const ());
            let obj = f(ns_cls, sel(b"stringWithUTF8String:\0"), c.as_ptr());
            if obj.is_null() {
                return Err(GpuError(
                    "NSString stringWithUTF8String returned null".into(),
                ));
            }
            Ok(obj)
        }
    }

    unsafe fn nsstring_to_rust(obj: Id) -> String {
        if obj.is_null() {
            return String::new();
        }
        // SAFETY: `obj` is an `NSString*` whose `UTF8String` returns a NUL-terminated C string.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel) -> *const c_char =
                std::mem::transmute(objc_msgSend as *const ());
            let ptr = f(obj, sel(b"UTF8String\0"));
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }

    unsafe fn nserror_message(err: Id) -> String {
        if err.is_null() {
            return "unknown Metal error".into();
        }
        // SAFETY: `err` is a valid `NSError*`.
        unsafe {
            let desc = msg_id(err, sel(b"localizedDescription\0"));
            nsstring_to_rust(desc)
        }
    }

    struct AutoreleasePool(*mut c_void);

    impl AutoreleasePool {
        fn new() -> Self {
            // SAFETY: balanced with `objc_autoreleasePoolPop` in `Drop`.
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            // SAFETY: `self.0` came from `objc_autoreleasePoolPush`.
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    /// Cached compiled `MTLComputePipelineState` handle (immortal for the process lifetime).
    #[derive(Clone, Copy)]
    pub struct MetalPipeline {
        raw: Id,
        max_threads: usize,
    }

    // SAFETY: `MTLComputePipelineState` is immutable and thread-safe per Apple Metal documentation.
    unsafe impl Send for MetalPipeline {}
    unsafe impl Sync for MetalPipeline {}

    impl fmt::Debug for MetalPipeline {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MetalPipeline")
                .field("max_threads", &self.max_threads)
                .finish()
        }
    }

    impl MetalPipeline {
        pub fn max_total_threads_per_threadgroup(self) -> usize {
            self.max_threads
        }
    }

    /// Owned UMA shared `MTLBuffer` (`MTLResourceStorageModeShared`).
    pub struct MetalBuffer<T: Pod + Zeroable> {
        raw: Id,
        len: usize,
        byte_len: usize,
        _marker: PhantomData<T>,
    }

    // SAFETY: `MTLBuffer` can be transferred across threads; `&mut` enforces exclusive host writes.
    unsafe impl<T: Pod + Zeroable + Send> Send for MetalBuffer<T> {}
    unsafe impl<T: Pod + Zeroable + Sync> Sync for MetalBuffer<T> {}

    impl<T: Pod + Zeroable> fmt::Debug for MetalBuffer<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MetalBuffer")
                .field("len", &self.len)
                .field("byte_len", &self.byte_len)
                .finish()
        }
    }

    impl<T: Pod + Zeroable> MetalBuffer<T> {
        /// Number of logical `T` elements.
        pub fn len(&self) -> usize {
            self.len
        }

        /// True when the logical length is zero.
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// Byte length of the underlying Metal allocation.
        pub fn byte_len(&self) -> usize {
            self.byte_len
        }

        /// Zero-copy read view into UMA shared memory. Caller must ensure no GPU work is writing
        /// to this buffer concurrently.
        pub fn as_slice(&self) -> &[T] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.raw` is a valid shared `MTLBuffer` with at least `self.len * size_of::<T>()`
            // bytes, 16-byte aligned by Metal, and `T: Pod` permits any initialized bit pattern.
            unsafe {
                let ptr = msg_id(self.raw, sel(b"contents\0")).cast::<T>();
                std::slice::from_raw_parts(ptr, self.len)
            }
        }

        /// Zero-copy mutable view into UMA shared memory. Caller must ensure no GPU work is
        /// reading or writing this buffer concurrently.
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: `&mut self` guarantees exclusive Rust access; Metal shared buffers are
            // 16-byte aligned and sized for at least `self.len * size_of::<T>()` bytes.
            unsafe {
                let ptr = msg_id(self.raw, sel(b"contents\0")).cast::<T>();
                std::slice::from_raw_parts_mut(ptr, self.len)
            }
        }
    }

    impl<T: Pod + Zeroable> Drop for MetalBuffer<T> {
        fn drop(&mut self) {
            // SAFETY: `self.raw` is owned from `newBufferWithLength:options:`.
            unsafe { msg_release(self.raw) };
        }
    }

    /// Raw untyped buffer reference for binding heterogeneous buffers into a compute encoder.
    #[derive(Clone, Copy)]
    pub struct RawBuffer {
        raw: Id,
        offset: usize,
    }

    impl fmt::Debug for RawBuffer {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("RawBuffer")
                .field("offset", &self.offset)
                .finish()
        }
    }

    impl<T: Pod + Zeroable> MetalBuffer<T> {
        /// Untyped handle at byte offset 0 for encoder binding.
        pub fn as_raw(&self) -> RawBuffer {
            RawBuffer {
                raw: self.raw,
                offset: 0,
            }
        }

        /// Untyped handle at `byte_offset` for encoder binding.
        pub fn as_raw_at(&self, byte_offset: usize) -> RawBuffer {
            debug_assert!(byte_offset <= self.byte_len);
            RawBuffer {
                raw: self.raw,
                offset: byte_offset,
            }
        }
    }

    /// Process-singleton Metal device, command queue, and cached MSL pipelines.
    pub struct MetalDevice {
        raw: Id,
        queue: Id,
        info: MetalDeviceInfo,
        compile_lock: Mutex<()>,
        libraries: Mutex<HashMap<(&'static str, bool), Id>>,
        pipelines: Mutex<HashMap<(&'static str, &'static str, bool), MetalPipeline>>,
    }

    // SAFETY: `MTLDevice` and `MTLCommandQueue` are thread-safe per Apple Metal documentation;
    // caches are protected by `Mutex`.
    unsafe impl Send for MetalDevice {}
    unsafe impl Sync for MetalDevice {}

    impl fmt::Debug for MetalDevice {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MetalDevice")
                .field("info", &self.info)
                .finish()
        }
    }

    static DEVICE: OnceLock<Result<MetalDevice, GpuError>> = OnceLock::new();

    /// Returns the process-global default Metal device, opening it on first call.
    pub fn device() -> Result<&'static MetalDevice, GpuError> {
        DEVICE
            .get_or_init(MetalDevice::open)
            .as_ref()
            .map_err(Clone::clone)
    }

    /// True if the process-global Metal device is already initialized and ready.
    pub fn is_warm() -> bool {
        matches!(DEVICE.get(), Some(Ok(_)))
    }

    /// Fast hardware probe of the default Metal device (cached once per process).
    pub fn probe_info() -> Option<MetalDeviceInfo> {
        device().ok().map(|d| d.info.clone())
    }

    impl MetalDevice {
        fn open() -> Result<Self, GpuError> {
            let _pool = AutoreleasePool::new();
            // SAFETY: `MTLCreateSystemDefaultDevice` is the documented C entry point in Metal.framework.
            let raw = unsafe { MTLCreateSystemDefaultDevice() };
            if raw.is_null() {
                return Err(GpuError("no Metal GPU device available".into()));
            }
            // SAFETY: `raw` is a valid `id<MTLDevice>`.
            let queue = unsafe { msg_id(raw, sel(b"newCommandQueue\0")) };
            if queue.is_null() {
                unsafe { msg_release(raw) };
                return Err(GpuError("Metal failed to create MTLCommandQueue".into()));
            }
            // SAFETY: standard read-only `MTLDevice` properties.
            let info = unsafe {
                let name_ns = msg_id(raw, sel(b"name\0"));
                let name = nsstring_to_rust(name_ns);
                let unified_memory = msg_bool(raw, sel(b"hasUnifiedMemory\0"));
                let low_power = msg_bool(raw, sel(b"isLowPower\0"));
                let recommended_max_working_set_bytes =
                    msg_u64(raw, sel(b"recommendedMaxWorkingSetSize\0"));
                let max_tg = msg_mtl_size(raw, sel(b"maxThreadsPerThreadgroup\0"));
                MetalDeviceInfo {
                    name,
                    unified_memory,
                    low_power,
                    recommended_max_working_set_bytes,
                    max_threads_per_threadgroup: max_tg.width.max(256),
                }
            };
            Ok(Self {
                raw,
                queue,
                info,
                compile_lock: Mutex::new(()),
                libraries: Mutex::new(HashMap::new()),
                pipelines: Mutex::new(HashMap::new()),
            })
        }

        /// Hardware metadata of this device.
        pub fn info(&self) -> &MetalDeviceInfo {
            &self.info
        }

        /// Human-readable device description.
        pub fn describe(&self) -> String {
            let mem_gib =
                self.info.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let arch = if self.info.unified_memory {
                "UMA"
            } else {
                "discrete"
            };
            format!(
                "{} (Metal, {}, {:.1} GiB budget)",
                self.info.name, arch, mem_gib
            )
        }

        /// Allocates a zero-initialized UMA shared buffer of `len` elements.
        pub fn alloc_zeros<T: Pod + Zeroable>(
            &self,
            len: usize,
        ) -> Result<MetalBuffer<T>, GpuError> {
            let elem_size = size_of::<T>().max(1);
            let byte_len = len
                .checked_mul(elem_size)
                .ok_or_else(|| GpuError("Metal buffer size overflow".into()))?;
            let alloc_bytes = byte_len.max(16);
            // SAFETY: `newBufferWithLength:options:` on valid `MTLDevice`.
            let raw = unsafe {
                let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                f(
                    self.raw,
                    sel(b"newBufferWithLength:options:\0"),
                    alloc_bytes,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            };
            if raw.is_null() {
                return Err(GpuError(format!(
                    "Metal failed to allocate {alloc_bytes} bytes shared buffer"
                )));
            }
            // Zero memory explicitly (Metal shared buffers are usually zeroed, but be deterministic).
            // SAFETY: `raw` points to `alloc_bytes` writable shared memory.
            unsafe {
                let ptr = msg_id(raw, sel(b"contents\0")).cast::<u8>();
                ptr::write_bytes(ptr, 0, alloc_bytes);
            }
            Ok(MetalBuffer {
                raw,
                len,
                byte_len: alloc_bytes,
                _marker: PhantomData,
            })
        }

        /// Allocates a UMA shared buffer initialized from `data`.
        pub fn from_slice<T: Pod + Zeroable>(
            &self,
            data: &[T],
        ) -> Result<MetalBuffer<T>, GpuError> {
            let mut buf = self.alloc_zeros::<T>(data.len())?;
            if !data.is_empty() {
                buf.as_mut_slice().copy_from_slice(data);
            }
            Ok(buf)
        }

        /// Compiles (or fetches from cache) an MSL compute kernel pipeline with fast math enabled.
        pub fn pipeline(
            &self,
            source: &'static str,
            fn_name: &'static str,
        ) -> Result<MetalPipeline, GpuError> {
            self.pipeline_with_fast_math(source, fn_name, true)
        }

        /// Compiles (or fetches from cache) an MSL compute kernel pipeline with strict IEEE math
        /// (`fastMathEnabled = NO`), required for error-free DF64 (`TwoSum`/`TwoProd`) arithmetic.
        pub fn pipeline_precise(
            &self,
            source: &'static str,
            fn_name: &'static str,
        ) -> Result<MetalPipeline, GpuError> {
            self.pipeline_with_fast_math(source, fn_name, false)
        }

        fn pipeline_with_fast_math(
            &self,
            source: &'static str,
            fn_name: &'static str,
            fast_math: bool,
        ) -> Result<MetalPipeline, GpuError> {
            if let Some(&p) = self
                .pipelines
                .lock()
                .expect("metal pipeline cache poisoned")
                .get(&(source, fn_name, fast_math))
            {
                return Ok(p);
            }
            let _compile_guard = self
                .compile_lock
                .lock()
                .expect("metal compile lock poisoned");
            if let Some(&p) = self
                .pipelines
                .lock()
                .expect("metal pipeline cache poisoned")
                .get(&(source, fn_name, fast_math))
            {
                return Ok(p);
            }
            let _pool = AutoreleasePool::new();
            let lib = {
                let mut libs = self.libraries.lock().expect("metal library cache poisoned");
                if let Some(&existing) = libs.get(&(source, fast_math)) {
                    existing
                } else {
                    let ns_src = unsafe { nsstring(source)? };
                    let opts: Id = if fast_math {
                        ptr::null_mut()
                    } else {
                        // SAFETY: `MTLCompileOptions` is a standard Metal class; disable fastMath
                        // so IEEE-754 rounding and Knuth TwoSum/TwoProd are preserved verbatim.
                        unsafe {
                            let c = cls(b"MTLCompileOptions\0");
                            let o = msg_id(msg_id(c, sel(b"alloc\0")), sel(b"init\0"));
                            if !o.is_null() {
                                let set_bool: unsafe extern "C" fn(Id, Sel, u8) =
                                    std::mem::transmute(objc_msgSend as *const ());
                                set_bool(o, sel(b"setFastMathEnabled:\0"), 0u8);
                            }
                            o
                        }
                    };
                    let mut err: Id = ptr::null_mut();
                    // SAFETY: `newLibraryWithSource:options:error:` on valid `MTLDevice`.
                    let lib = unsafe {
                        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                            std::mem::transmute(objc_msgSend as *const ());
                        f(
                            self.raw,
                            sel(b"newLibraryWithSource:options:error:\0"),
                            ns_src,
                            opts,
                            &mut err,
                        )
                    };
                    if !opts.is_null() {
                        // SAFETY: `opts` was created with `alloc`/`init`.
                        unsafe { msg_release(opts) };
                    }
                    if lib.is_null() {
                        let msg = unsafe { nserror_message(err) };
                        return Err(GpuError(format!("MSL compile error: {msg}")));
                    }
                    libs.insert((source, fast_math), lib);
                    lib
                }
            };

            let ns_name = unsafe { nsstring(fn_name)? };
            // SAFETY: `newFunctionWithName:` on valid `MTLLibrary`.
            let func = unsafe {
                let f: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                f(lib, sel(b"newFunctionWithName:\0"), ns_name)
            };
            if func.is_null() {
                return Err(GpuError(format!(
                    "Metal kernel function '{fn_name}' not found in MSL library"
                )));
            }
            let mut err: Id = ptr::null_mut();
            // SAFETY: `newComputePipelineStateWithFunction:error:` on valid `MTLDevice`.
            let pso = unsafe {
                let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                    std::mem::transmute(objc_msgSend as *const ());
                f(
                    self.raw,
                    sel(b"newComputePipelineStateWithFunction:error:\0"),
                    func,
                    &mut err,
                )
            };
            // SAFETY: `func` was returned by `newFunctionWithName:` (owned).
            unsafe { msg_release(func) };
            if pso.is_null() {
                let msg = unsafe { nserror_message(err) };
                return Err(GpuError(format!(
                    "Metal pipeline creation failed for '{fn_name}': {msg}"
                )));
            }
            // SAFETY: `maxTotalThreadsPerThreadgroup` returns `NSUInteger`.
            let max_threads = unsafe { msg_usize(pso, sel(b"maxTotalThreadsPerThreadgroup\0")) };
            let handle = MetalPipeline {
                raw: pso,
                max_threads: max_threads.max(1),
            };
            self.pipelines
                .lock()
                .expect("metal pipeline cache poisoned")
                .insert((source, fn_name, fast_math), handle);
            Ok(handle)
        }

        /// Starts a single `MTLCommandBuffer` + serial `MTLComputeCommandEncoder` batch.
        ///
        /// Multiple dependent kernel dispatches can be encoded into one batch with near-zero
        /// submission latency; call [`MetalBatch::commit_and_wait`] once at the end.
        pub fn begin_batch(&self) -> Result<MetalBatch, GpuError> {
            let pool = AutoreleasePool::new();
            // SAFETY: `commandBuffer` and `computeCommandEncoder` return autoreleased handles
            // owned by `pool` for the duration of `MetalBatch`.
            let cmd = unsafe { msg_id(self.queue, sel(b"commandBuffer\0")) };
            if cmd.is_null() {
                return Err(GpuError("Metal failed to create MTLCommandBuffer".into()));
            }
            let enc = unsafe { msg_id(cmd, sel(b"computeCommandEncoder\0")) };
            if enc.is_null() {
                return Err(GpuError(
                    "Metal failed to create MTLComputeCommandEncoder".into(),
                ));
            }
            Ok(MetalBatch {
                _pool: pool,
                cmd,
                enc,
                ended: false,
            })
        }
    }

    /// A single command buffer + serial compute encoder for encoding multiple Metal dispatches.
    pub struct MetalBatch {
        _pool: AutoreleasePool,
        cmd: Id,
        enc: Id,
        ended: bool,
    }

    impl fmt::Debug for MetalBatch {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("MetalBatch")
                .field("ended", &self.ended)
                .finish()
        }
    }

    impl MetalBatch {
        /// Encodes a compute dispatch with explicit threadgroup count and threadgroup size.
        ///
        /// `buffers` are bound at indices `0..buffers.len()`; `bytes_args` are bound immediately
        /// after at `buffers.len()..buffers.len() + bytes_args.len()` via `setBytes:length:atIndex:`.
        pub fn dispatch_threadgroups(
            &mut self,
            pipeline: MetalPipeline,
            buffers: &[RawBuffer],
            bytes_args: &[&[u8]],
            grid_groups: MtlSize,
            threads_per_group: MtlSize,
        ) {
            if grid_groups.width == 0 || grid_groups.height == 0 || grid_groups.depth == 0 {
                return;
            }
            // SAFETY: `self.enc` is an active `MTLComputeCommandEncoder`, `pipeline.raw` is a
            // valid `MTLComputePipelineState`, and every `RawBuffer` is live until `commit_and_wait`.
            unsafe {
                let set_pso: unsafe extern "C" fn(Id, Sel, Id) =
                    std::mem::transmute(objc_msgSend as *const ());
                set_pso(self.enc, sel(b"setComputePipelineState:\0"), pipeline.raw);

                let set_buf: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                for (i, buf) in buffers.iter().enumerate() {
                    set_buf(
                        self.enc,
                        sel(b"setBuffer:offset:atIndex:\0"),
                        buf.raw,
                        buf.offset,
                        i,
                    );
                }

                let set_bytes: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                let base = buffers.len();
                for (j, bytes) in bytes_args.iter().enumerate() {
                    debug_assert!(bytes.len() <= 4096, "Metal setBytes limit is 4096 bytes");
                    set_bytes(
                        self.enc,
                        sel(b"setBytes:length:atIndex:\0"),
                        bytes.as_ptr().cast::<c_void>(),
                        bytes.len(),
                        base + j,
                    );
                }

                let dispatch: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
                    std::mem::transmute(objc_msgSend as *const ());
                dispatch(
                    self.enc,
                    sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                    grid_groups,
                    threads_per_group,
                );
            }
        }

        /// Convenience 1D dispatch covering `total_threads` with threadgroups of size `block`.
        pub fn dispatch_1d(
            &mut self,
            pipeline: MetalPipeline,
            buffers: &[RawBuffer],
            bytes_args: &[&[u8]],
            total_threads: usize,
            block: usize,
        ) {
            if total_threads == 0 {
                return;
            }
            let tg = block.clamp(1, pipeline.max_threads);
            let groups = total_threads.div_ceil(tg);
            self.dispatch_threadgroups(
                pipeline,
                buffers,
                bytes_args,
                MtlSize::new(groups, 1, 1),
                MtlSize::new(tg, 1, 1),
            );
        }

        /// Inserts an explicit buffer memory barrier inside the active compute encoder.
        pub fn memory_barrier_buffers(&mut self) {
            // SAFETY: `memoryBarrierWithScope:` is available on macOS 10.14+ Metal devices.
            unsafe {
                let f: unsafe extern "C" fn(Id, Sel, usize) =
                    std::mem::transmute(objc_msgSend as *const ());
                f(
                    self.enc,
                    sel(b"memoryBarrierWithScope:\0"),
                    MTL_BARRIER_SCOPE_BUFFERS,
                );
            }
        }

        /// Ends encoding, commits the command buffer, waits until GPU completion, and checks status.
        pub fn commit_and_wait(mut self) -> Result<(), GpuError> {
            // SAFETY: `self.enc` and `self.cmd` are valid handles from `begin_batch`.
            unsafe {
                msg_void(self.enc, sel(b"endEncoding\0"));
                self.ended = true;
                msg_void(self.cmd, sel(b"commit\0"));
                msg_void(self.cmd, sel(b"waitUntilCompleted\0"));
                let status = msg_usize(self.cmd, sel(b"status\0"));
                if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
                    let err = msg_id(self.cmd, sel(b"error\0"));
                    let msg = nserror_message(err);
                    return Err(GpuError(format!(
                        "Metal command buffer failed (status={status}): {msg}"
                    )));
                }
            }
            Ok(())
        }
    }

    impl Drop for MetalBatch {
        fn drop(&mut self) {
            if !self.ended {
                // SAFETY: Metal requires `endEncoding` before releasing a command encoder.
                unsafe { msg_void(self.enc, sel(b"endEncoding\0")) };
            }
        }
    }

    const SELF_TEST_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
kernel void saxpy_test(
    device const float* x [[buffer(0)]],
    device float* y       [[buffer(1)]],
    constant uint& n      [[buffer(2)]],
    uint gid              [[thread_position_in_grid]]
) {
    if (gid < n) {
        y[gid] = 2.0f * x[gid] + 1.0f;
    }
}
"#;

    /// Verifies Metal shader compilation and kernel execution with exact value comparison
    /// (COMPUTE-REQ-0001).
    pub fn self_test(dev: &MetalDevice) -> Result<(), GpuError> {
        let pso = dev.pipeline(SELF_TEST_MSL, "saxpy_test")?;
        let n = 1000usize;
        let x_host: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let x_buf = dev.from_slice(&x_host)?;
        let y_buf = dev.alloc_zeros::<f32>(n)?;
        let n_u32 = n as u32;
        let mut batch = dev.begin_batch()?;
        batch.dispatch_1d(
            pso,
            &[x_buf.as_raw(), y_buf.as_raw()],
            &[bytemuck::bytes_of(&n_u32)],
            n,
            128,
        );
        batch.commit_and_wait()?;
        let y = y_buf.as_slice();
        for (i, &got) in y.iter().enumerate() {
            let want = 2.0f32 * i as f32 + 1.0f32;
            if got.to_bits() != want.to_bits() {
                return Err(GpuError(format!(
                    "Metal self-test mismatch at {i}: got {got}, expected {want}"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{GpuError, MetalDeviceInfo};

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct MtlSize {
        pub width: usize,
        pub height: usize,
        pub depth: usize,
    }

    impl MtlSize {
        pub const fn new(width: usize, height: usize, depth: usize) -> Self {
            Self {
                width,
                height,
                depth,
            }
        }
    }

    #[derive(Debug)]
    pub struct MetalDevice;

    pub fn device() -> Result<&'static MetalDevice, GpuError> {
        Err(GpuError(
            "metal runtime is only available on macOS Apple Silicon".into(),
        ))
    }

    pub fn is_warm() -> bool {
        false
    }

    pub fn probe_info() -> Option<MetalDeviceInfo> {
        None
    }

    pub fn self_test(_dev: &MetalDevice) -> Result<(), GpuError> {
        Err(GpuError(
            "metal runtime is only available on macOS Apple Silicon".into(),
        ))
    }
}

pub use imp::*;

impl fmt::Display for MetalDeviceInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arch = if self.unified_memory {
            "UMA"
        } else {
            "discrete"
        };
        let gib = self.recommended_max_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        write!(f, "{} (Metal, {}, {:.1} GiB)", self.name, arch, gib)
    }
}
