//! Runtime FFI bridge to the C++ engine (`libvkengine_bridge.so`).
//!
//! The library is loaded with `dlopen` so the editor still runs (with a
//! placeholder viewport) when the engine hasn't been built.

use std::ffi::c_void;

type CreateFn = unsafe extern "C" fn(i32) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type AddMeshFn = unsafe extern "C" fn(
    *mut c_void,
    *const std::os::raw::c_char,
    f32, f32, f32, // scale
    f32, f32, f32, // position
) -> i32;
type AttachScriptFn =
    unsafe extern "C" fn(*mut c_void, i32, *const std::os::raw::c_char) -> i32;
type LastErrorFn = unsafe extern "C" fn(*mut c_void) -> *const std::os::raw::c_char;
type SetLightFn = unsafe extern "C" fn(*mut c_void, f32, f32, f32);
type StepFn = unsafe extern "C" fn(
    *mut c_void,
    f32, // dt
    f32, // throttle
    f32, // steer
    f32, // orbit yaw delta
    f32, // orbit pitch delta
    f32, // orbit distance scale
    *mut i32,
    *mut i32,
) -> *const u8;

struct Syms {
    create: CreateFn,
    destroy: DestroyFn,
    add_mesh: AddMeshFn,
    attach_script: AttachScriptFn,
    last_error: LastErrorFn,
    set_light: SetLightFn,
    step: StepFn,
}

pub struct Engine {
    _lib: libloading::Library,
    handle: *mut c_void,
    destroy: DestroyFn,
    add_mesh: AddMeshFn,
    attach_script: AttachScriptFn,
    last_error: LastErrorFn,
    set_light: SetLightFn,
    step: StepFn,
    pub width: i32,
    pub height: i32,
}

unsafe fn open_library() -> Option<(libloading::Library, Syms)> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(path) = std::env::var("VKENGINE_BRIDGE_LIB") {
        candidates.push(path);
    }
    candidates.push("../build/libvkengine_bridge.so".into());
    candidates.push("../../build/libvkengine_bridge.so".into());
    candidates.push("libvkengine_bridge.so".into());

    for path in candidates {
        let lib = match unsafe { libloading::Library::new(&path) } {
            Ok(lib) => lib,
            Err(_) => continue,
        };
        let syms = unsafe {
            let create = match lib.get::<CreateFn>(b"vkengine_create\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let destroy = match lib.get::<DestroyFn>(b"vkengine_destroy\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let step = match lib.get::<StepFn>(b"vkengine_step\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let add_mesh = match lib.get::<AddMeshFn>(b"vkengine_add_mesh\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let attach_script = match lib.get::<AttachScriptFn>(b"vkengine_attach_script\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let last_error = match lib.get::<LastErrorFn>(b"vkengine_last_error\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            let set_light = match lib.get::<SetLightFn>(b"vkengine_set_light\0") {
                Ok(s) => *s,
                Err(_) => continue,
            };
            Syms { create, destroy, add_mesh, attach_script, last_error, set_light, step }
        };
        return Some((lib, syms));
    }
    None
}

impl Engine {
    /// Start the engine at the given quality preset (0 low, 1 medium, 2 high).
    pub fn new(quality: i32) -> Option<Engine> {
        let (lib, syms) = unsafe { open_library() }?;
        let handle = unsafe { (syms.create)(quality) };
        if handle.is_null() {
            return None;
        }
        Some(Engine {
            _lib: lib,
            handle,
            destroy: syms.destroy,
            add_mesh: syms.add_mesh,
            attach_script: syms.attach_script,
            last_error: syms.last_error,
            set_light: syms.set_light,
            step: syms.step,
            width: 0,
            height: 0,
        })
    }

    /// Advance simulation and render one frame. Returns (width, height, BGRA pixels).
    pub fn step(
        &mut self,
        dt: f32,
        throttle: f32,
        steer: f32,
        orbit_yaw_delta: f32,
        orbit_pitch_delta: f32,
        orbit_dist_scale: f32,
    ) -> Option<(i32, i32, Vec<u8>)> {
        let mut w = 0i32;
        let mut h = 0i32;
        let ptr = unsafe {
            (self.step)(
                self.handle,
                dt,
                throttle,
                steer,
                orbit_yaw_delta,
                orbit_pitch_delta,
                orbit_dist_scale,
                &mut w,
                &mut h,
            )
        };
        if ptr.is_null() || w <= 0 || h <= 0 {
            return None;
        }
        self.width = w;
        self.height = h;
        let len = (w as usize) * (h as usize) * 4;
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
        Some((w, h, bytes))
    }
}

impl Engine {
    /// Create a box mesh (the engine's dynamic mesh system). Returns the slot id.
    pub fn add_mesh(
        &mut self,
        name: &str,
        scale: (f32, f32, f32),
        pos: (f32, f32, f32),
    ) -> Option<i32> {
        let cname = std::ffi::CString::new(name).ok()?;
        let slot = unsafe {
            (self.add_mesh)(
                self.handle,
                cname.as_ptr(),
                scale.0,
                scale.1,
                scale.2,
                pos.0,
                pos.1,
                pos.2,
            )
        };
        (slot >= 0).then_some(slot)
    }

    /// Attach (or replace) a Unity-style Lua script on a mesh slot.
    pub fn attach_script(&mut self, slot: i32, source: &str) -> bool {
        let Ok(csrc) = std::ffi::CString::new(source) else {
            return false;
        };
        unsafe { (self.attach_script)(self.handle, slot, csrc.as_ptr()) != 0 }
    }

    /// Move the key area light (editor light gizmo).
    pub fn set_light(&mut self, pos: [f32; 3]) {
        unsafe { (self.set_light)(self.handle, pos[0], pos[1], pos[2]) };
    }

    pub fn last_error(&self) -> String {
        let ptr = unsafe { (self.last_error)(self.handle) };
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
