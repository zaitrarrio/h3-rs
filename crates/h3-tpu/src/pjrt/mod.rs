//! A small safe layer over the PJRT C API: load a plugin (`libtpu.so`, or any
//! other `GetPjrtApi` library such as XLA's CPU plugin), create a client,
//! compile StableHLO text, move buffers, execute.
//!
//! Only what the backend needs is wrapped. Every call goes through
//! [`Api::check`], which turns a `PJRT_Error*` into a message and frees it.
#![allow(non_upper_case_globals)]

pub mod sys;

use std::ffi::c_void;
use std::ptr;
use std::rc::Rc;
use sys::*;

/// Serialized `xla.CompileOptionsProto { executable_build_options {
/// num_replicas: 1, num_partitions: 1 } }` (fields 3 → 4, 5).
const COMPILE_OPTIONS: [u8; 6] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];
/// The same with `compile_portable_executable: true` (field 4): the device is
/// chosen at execution, which is how a device other than the first is used.
const COMPILE_OPTIONS_PORTABLE: [u8; 8] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01, 0x20, 0x01];

macro_rules! args {
    ($t:ident { $($f:ident : $v:expr),* $(,)? }) => {{
        let mut a = <$t>::default();
        a.struct_size = std::mem::size_of::<$t>();
        $(a.$f = $v;)*
        a
    }};
}

pub struct Api {
    api: *const PJRT_Api,
    /// Keeps the plugin mapped for as long as anything uses its table.
    _lib: libloading::Library,
    pub path: String,
}

impl Api {
    /// `dlopen` a plugin and initialize it.
    pub fn load(path: &str) -> Result<Rc<Api>, String> {
        let api = Self::open(path)?;
        api.initialize()?;
        Ok(api)
    }

    /// `dlopen` a plugin and read its API table, without initializing it
    /// (libtpu's initialization looks for the TPU and, off a TPU VM, spends
    /// minutes on the GCE metadata server before failing).
    pub fn open(path: &str) -> Result<Rc<Api>, String> {
        // SAFETY: loading a shared library runs its initializers; the caller
        // names a PJRT plugin.
        let lib = unsafe { libloading::Library::new(path) }
            .map_err(|e| format!("cannot load PJRT plugin {path}: {e}"))?;
        let api = unsafe {
            let get: libloading::Symbol<unsafe extern "C" fn() -> *const PJRT_Api> = lib
                .get(b"GetPjrtApi\0")
                .map_err(|e| format!("{path} is not a PJRT plugin (no GetPjrtApi): {e}"))?;
            get()
        };
        if api.is_null() {
            return Err(format!("{path}: GetPjrtApi returned null"));
        }
        let me = Rc::new(Api {
            api,
            _lib: lib,
            path: path.to_string(),
        });
        let (major, minor) = me.version();
        if major != PJRT_API_MAJOR as i32 {
            return Err(format!(
                "{path} speaks PJRT C API {major}.{minor}; this build speaks major {PJRT_API_MAJOR}"
            ));
        }
        Ok(me)
    }

    pub fn initialize(&self) -> Result<(), String> {
        let mut a = args!(PJRT_Plugin_Initialize_Args {});
        self.check(unsafe {
            self.t()
                .PJRT_Plugin_Initialize
                .ok_or("no Plugin_Initialize")?(&mut a)
        })
    }

    fn t(&self) -> &PJRT_Api {
        // SAFETY: the table lives as long as the library, which `self` owns.
        unsafe { &*self.api }
    }

    pub fn version(&self) -> (i32, i32) {
        let v = self.t().pjrt_api_version;
        (v.major_version, v.minor_version)
    }

    /// Consume an error pointer.
    fn check(&self, e: *mut PJRT_Error) -> Result<(), String> {
        if e.is_null() {
            return Ok(());
        }
        let mut m = args!(PJRT_Error_Message_Args { error: e });
        let msg = unsafe {
            if let Some(f) = self.t().PJRT_Error_Message {
                f(&mut m);
            }
            let s = if m.message.is_null() {
                "PJRT error without a message".to_string()
            } else {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    m.message as *const u8,
                    m.message_size,
                ))
                .into_owned()
            };
            let mut d = args!(PJRT_Error_Destroy_Args { error: e });
            if let Some(f) = self.t().PJRT_Error_Destroy {
                f(&mut d);
            }
            s
        };
        Err(msg)
    }

    /// Block on an event, report its error, destroy it.
    fn await_event(&self, ev: *mut PJRT_Event) -> Result<(), String> {
        if ev.is_null() {
            return Ok(());
        }
        let mut a = args!(PJRT_Event_Await_Args { event: ev });
        let r = self.check(unsafe { self.t().PJRT_Event_Await.ok_or("no Event_Await")?(&mut a) });
        let mut d = args!(PJRT_Event_Destroy_Args { event: ev });
        self.check(unsafe { self.t().PJRT_Event_Destroy.ok_or("no Event_Destroy")?(&mut d) })?;
        r
    }

    /// The plugin's own attributes (`xla_version`, `stablehlo_current_version`, …)
    /// as `name=value` strings; integer lists are comma-joined.
    pub fn attributes(&self) -> Vec<String> {
        let mut a = args!(PJRT_Plugin_Attributes_Args {});
        let Some(f) = self.t().PJRT_Plugin_Attributes else {
            return Vec::new();
        };
        if self.check(unsafe { f(&mut a) }).is_err() || a.attributes.is_null() {
            return Vec::new();
        }
        let vals = unsafe { std::slice::from_raw_parts(a.attributes, a.num_attributes) };
        vals.iter()
            .map(|v| unsafe {
                let name = String::from_utf8_lossy(std::slice::from_raw_parts(
                    v.name as *const u8,
                    v.name_size,
                ));
                let val = match v.type_ {
                    PJRT_NamedValue_Type_PJRT_NamedValue_kString => {
                        String::from_utf8_lossy(std::slice::from_raw_parts(
                            v.__bindgen_anon_1.string_value as *const u8,
                            v.value_size,
                        ))
                        .into_owned()
                    }
                    PJRT_NamedValue_Type_PJRT_NamedValue_kInt64 => {
                        v.__bindgen_anon_1.int64_value.to_string()
                    }
                    PJRT_NamedValue_Type_PJRT_NamedValue_kInt64List => std::slice::from_raw_parts(
                        v.__bindgen_anon_1.int64_array_value,
                        v.value_size,
                    )
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                    PJRT_NamedValue_Type_PJRT_NamedValue_kFloat => {
                        v.__bindgen_anon_1.float_value.to_string()
                    }
                    PJRT_NamedValue_Type_PJRT_NamedValue_kBool => {
                        v.__bindgen_anon_1.bool_value.to_string()
                    }
                    _ => "?".to_string(),
                };
                format!("{name}={val}")
            })
            .collect()
    }
}

pub struct Client {
    pub api: Rc<Api>,
    client: *mut PJRT_Client,
    devices: Vec<*mut PJRT_Device>,
    /// The addressable device buffers live on and programs run on.
    device: usize,
    pub platform: String,
}

impl Client {
    /// A client on addressable device `device` (0 is the plugin's default).
    pub fn new(api: Rc<Api>, device: usize) -> Result<Rc<Client>, String> {
        let mut a = args!(PJRT_Client_Create_Args {});
        api.check(unsafe { api.t().PJRT_Client_Create.ok_or("no Client_Create")?(&mut a) })
            .map_err(|e| format!("PJRT client ({}): {e}", api.path))?;
        let client = a.client;
        let mut n = args!(PJRT_Client_PlatformName_Args { client: client });
        api.check(unsafe {
            api.t()
                .PJRT_Client_PlatformName
                .ok_or("no Client_PlatformName")?(&mut n)
        })?;
        let platform = unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                n.platform_name as *const u8,
                n.platform_name_size,
            ))
            .into_owned()
        };
        let mut d = args!(PJRT_Client_AddressableDevices_Args { client: client });
        api.check(unsafe {
            api.t()
                .PJRT_Client_AddressableDevices
                .ok_or("no Client_AddressableDevices")?(&mut d)
        })?;
        let devices =
            unsafe { std::slice::from_raw_parts(d.addressable_devices, d.num_addressable_devices) }
                .to_vec();
        if device >= devices.len() {
            return Err(format!(
                "{}: device {device} asked for, {} addressable {platform} device(s)",
                api.path,
                devices.len()
            ));
        }
        Ok(Rc::new(Client {
            api,
            client,
            devices,
            device,
            platform,
        }))
    }

    pub fn num_devices(&self) -> usize {
        self.devices.len()
    }

    pub fn device(&self) -> usize {
        self.device
    }

    /// Compile a StableHLO module (text or bytecode) for one device.
    pub fn compile(self: &Rc<Self>, mlir: &[u8]) -> Result<Executable, String> {
        let format = b"mlir";
        let program = args!(PJRT_Program {
            code: mlir.as_ptr() as *mut _,
            code_size: mlir.len(),
            format: format.as_ptr() as *const _,
            format_size: format.len(),
        });
        let options: &[u8] = if self.device == 0 {
            &COMPILE_OPTIONS
        } else {
            &COMPILE_OPTIONS_PORTABLE
        };
        let mut a = args!(PJRT_Client_Compile_Args {
            client: self.client,
            program: &program,
            compile_options: options.as_ptr() as *const _,
            compile_options_size: options.len(),
        });
        self.api.check(unsafe {
            self.api
                .t()
                .PJRT_Client_Compile
                .ok_or("no Client_Compile")?(&mut a)
        })?;
        Ok(Executable {
            client: self.clone(),
            exe: a.executable,
        })
    }

    /// Copy host bytes into a new device buffer (blocks until the copy is done,
    /// so the caller's slice may be dropped on return).
    pub fn buffer(
        self: &Rc<Self>,
        bytes: &[u8],
        ty: PJRT_Buffer_Type,
        dims: &[i64],
    ) -> Result<Buffer, String> {
        let mut a = args!(PJRT_Client_BufferFromHostBuffer_Args {
            client: self.client,
            data: bytes.as_ptr() as *const c_void,
            type_: ty,
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            host_buffer_semantics:
                PJRT_HostBufferSemantics_PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
            device: self.devices[self.device],
        });
        self.api.check(unsafe {
            self.api
                .t()
                .PJRT_Client_BufferFromHostBuffer
                .ok_or("no Client_BufferFromHostBuffer")?(&mut a)
        })?;
        let buf = Buffer {
            client: self.clone(),
            buf: a.buffer,
        };
        self.api.await_event(a.done_with_host_buffer)?;
        Ok(buf)
    }

    /// `(bytes in use, bytes limit)` of the client's device where the plugin reports them.
    pub fn memory(&self) -> Option<(usize, usize)> {
        let mut a = args!(PJRT_Device_MemoryStats_Args {
            device: self.devices[self.device]
        });
        let f = self.api.t().PJRT_Device_MemoryStats?;
        self.api.check(unsafe { f(&mut a) }).ok()?;
        a.bytes_limit_is_set.then_some((
            a.bytes_in_use.max(0) as usize,
            a.bytes_limit.max(0) as usize,
        ))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let mut a = args!(PJRT_Client_Destroy_Args {
            client: self.client
        });
        if let Some(f) = self.api.t().PJRT_Client_Destroy {
            let _ = self.api.check(unsafe { f(&mut a) });
        }
    }
}

pub struct Executable {
    client: Rc<Client>,
    exe: *mut PJRT_LoadedExecutable,
}

impl Executable {
    /// Run on device 0. `donate[i]` lets the runtime reuse input `i`'s storage
    /// for an output (the program marks which arguments may alias); a donated
    /// buffer must not be read again. Queued asynchronously unless `wait`.
    pub fn execute(
        &self,
        inputs: &[&Buffer],
        donate: &[bool],
        outputs: usize,
        wait: bool,
    ) -> Result<Vec<Buffer>, String> {
        let api = &self.client.api;
        let keep: Vec<i64> = (0..inputs.len() as i64)
            .filter(|&i| !donate[i as usize])
            .collect();
        let mut opts = args!(PJRT_ExecuteOptions {
            non_donatable_input_indices: keep.as_ptr(),
            num_non_donatable_input_indices: keep.len(),
        });
        let argv: Vec<*mut PJRT_Buffer> = inputs.iter().map(|b| b.buf).collect();
        let arg_lists = [argv.as_ptr()];
        let mut outv: Vec<*mut PJRT_Buffer> = vec![ptr::null_mut(); outputs];
        let out_lists = [outv.as_mut_ptr()];
        let mut event: [*mut PJRT_Event; 1] = [ptr::null_mut()];
        let mut a = args!(PJRT_LoadedExecutable_Execute_Args {
            executable: self.exe,
            options: &mut opts,
            argument_lists: arg_lists.as_ptr(),
            num_devices: 1,
            num_args: inputs.len(),
            output_lists: out_lists.as_ptr(),
            device_complete_events: if wait {
                event.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
        });
        api.check(unsafe {
            api.t()
                .PJRT_LoadedExecutable_Execute
                .ok_or("no LoadedExecutable_Execute")?(&mut a)
        })?;
        let out = outv
            .into_iter()
            .map(|buf| Buffer {
                client: self.client.clone(),
                buf,
            })
            .collect();
        if wait {
            api.await_event(event[0])?;
        }
        Ok(out)
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        let mut a = args!(PJRT_LoadedExecutable_Destroy_Args {
            executable: self.exe
        });
        if let Some(f) = self.client.api.t().PJRT_LoadedExecutable_Destroy {
            let _ = self.client.api.check(unsafe { f(&mut a) });
        }
    }
}

pub struct Buffer {
    client: Rc<Client>,
    buf: *mut PJRT_Buffer,
}

impl Buffer {
    /// Blocking copy to the host (dense, major-to-minor); reports any error of
    /// the executions that produced the buffer.
    pub fn to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        let api = &self.client.api;
        let mut a = args!(PJRT_Buffer_ToHostBuffer_Args {
            src: self.buf,
            dst: dst.as_mut_ptr() as *mut c_void,
            dst_size: dst.len(),
        });
        api.check(unsafe {
            api.t()
                .PJRT_Buffer_ToHostBuffer
                .ok_or("no Buffer_ToHostBuffer")?(&mut a)
        })?;
        api.await_event(a.event)
    }

    /// Block until the buffer's contents exist on the device.
    pub fn ready(&self) -> Result<(), String> {
        let api = &self.client.api;
        let mut a = args!(PJRT_Buffer_ReadyEvent_Args { buffer: self.buf });
        api.check(unsafe {
            api.t()
                .PJRT_Buffer_ReadyEvent
                .ok_or("no Buffer_ReadyEvent")?(&mut a)
        })?;
        api.await_event(a.event)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut a = args!(PJRT_Buffer_Destroy_Args { buffer: self.buf });
        if let Some(f) = self.client.api.t().PJRT_Buffer_Destroy {
            let _ = self.client.api.check(unsafe { f(&mut a) });
        }
    }
}

pub const F32: PJRT_Buffer_Type = PJRT_Buffer_Type_PJRT_Buffer_Type_F32;
pub const BF16: PJRT_Buffer_Type = PJRT_Buffer_Type_PJRT_Buffer_Type_BF16;
pub const S32: PJRT_Buffer_Type = PJRT_Buffer_Type_PJRT_Buffer_Type_S32;
