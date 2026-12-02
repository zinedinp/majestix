//! Entry points glow doesn't wrap, loaded through the host's loader: clip
//! control, multi-draw indirect with and without a count buffer, and
//! clearing a buffer range.

use std::ffi::{CString, c_void};

use numerobis::gl::{Capability, Plan, Route};

type ClipControl = unsafe extern "system" fn(origin: u32, depth: u32);
type MultiDrawArraysIndirect =
    unsafe extern "system" fn(mode: u32, indirect: *const c_void, count: i32, stride: i32);
type MultiDrawElementsIndirect = unsafe extern "system" fn(
    mode: u32,
    ty: u32,
    indirect: *const c_void,
    count: i32,
    stride: i32,
);
type MultiDrawArraysIndirectCount = unsafe extern "system" fn(
    mode: u32,
    indirect: *const c_void,
    count_offset: isize,
    max: i32,
    stride: i32,
);
type MultiDrawElementsIndirectCount = unsafe extern "system" fn(
    mode: u32,
    ty: u32,
    indirect: *const c_void,
    count_offset: isize,
    max: i32,
    stride: i32,
);
type ClearBufferSubData = unsafe extern "system" fn(
    target: u32,
    internal: u32,
    offset: isize,
    size: isize,
    format: u32,
    ty: u32,
    data: *const c_void,
);

/// The loaded entry points; `None` where the plan doesn't grant the
/// capability or the driver gave no address.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Extra {
    pub clip_control: Option<ClipControl>,
    pub multi_draw_arrays_indirect: Option<MultiDrawArraysIndirect>,
    pub multi_draw_elements_indirect: Option<MultiDrawElementsIndirect>,
    pub multi_draw_arrays_indirect_count: Option<MultiDrawArraysIndirectCount>,
    pub multi_draw_elements_indirect_count: Option<MultiDrawElementsIndirectCount>,
    pub clear_buffer_sub_data: Option<ClearBufferSubData>,
}

/// An address that names a function: WGL returns 1, 2, 3 or -1 for some
/// it doesn't have.
fn valid(p: *const c_void) -> bool {
    !matches!(p as usize, 0..=3 | usize::MAX)
}

/// The address of `base`, or of `base` with the vendor suffix of the
/// extension `route` names (`ARB`, `EXT`), where the plan grants it.
fn address(
    loader: &mut dyn FnMut(&std::ffi::CStr) -> *const c_void,
    base: &str,
    route: Option<Route>,
) -> Option<*const c_void> {
    let suffix = match route? {
        Route::Core(_) => None,
        Route::Extension(name) => name.split('_').nth(1),
    };
    let names = std::iter::once(base.to_owned()).chain(suffix.map(|s| format!("{base}{s}")));
    names
        .filter_map(|name| CString::new(name).ok())
        .map(|name| loader(&name))
        .find(|&p| valid(p))
}

macro_rules! load {
    ($loader:expr, $name:literal, $route:expr, $ty:ty) => {
        address($loader, $name, $route).map(|p| {
            // SAFETY: the driver says `p` is this GL entry point, whose
            // signature `$ty` spells out (GL's APIENTRY is "system").
            unsafe { std::mem::transmute::<*const c_void, $ty>(p) }
        })
    };
}

impl Extra {
    pub(crate) fn load(
        plan: &Plan,
        loader: &mut dyn FnMut(&std::ffi::CStr) -> *const c_void,
    ) -> Self {
        let mdi = plan.route(Capability::MultiDrawIndirect);
        let count = plan.route(Capability::IndirectCount);
        let offer = &plan.offer;
        let clear = (offer.info.version.at_least(numerobis::gl::GlVersion::gl(4, 3))
            || offer.has_extension("GL_ARB_clear_buffer_object"))
        .then_some(Route::Core(offer.info.version));
        Self {
            clip_control: load!(
                loader,
                "glClipControl",
                plan.route(Capability::ClipControl),
                ClipControl
            ),
            multi_draw_arrays_indirect: load!(
                loader,
                "glMultiDrawArraysIndirect",
                mdi,
                MultiDrawArraysIndirect
            ),
            multi_draw_elements_indirect: load!(
                loader,
                "glMultiDrawElementsIndirect",
                mdi,
                MultiDrawElementsIndirect
            ),
            multi_draw_arrays_indirect_count: load!(
                loader,
                "glMultiDrawArraysIndirectCount",
                count,
                MultiDrawArraysIndirectCount
            ),
            multi_draw_elements_indirect_count: load!(
                loader,
                "glMultiDrawElementsIndirectCount",
                count,
                MultiDrawElementsIndirectCount
            ),
            clear_buffer_sub_data: load!(
                loader,
                "glClearBufferSubData",
                clear,
                ClearBufferSubData
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgl_sentinels_are_not_addresses() {
        assert!(!valid(std::ptr::null()));
        assert!(!valid(2 as *const c_void));
        assert!(!valid(usize::MAX as *const c_void));
        assert!(valid(0x1000 as *const c_void));
    }

    #[test]
    fn extension_routes_try_the_suffixed_name() {
        let mut asked = Vec::new();
        let mut loader = |name: &std::ffi::CStr| {
            asked.push(name.to_string_lossy().into_owned());
            std::ptr::null()
        };
        let route = Some(Route::Extension("GL_ARB_indirect_parameters"));
        assert!(address(&mut loader, "glMultiDrawElementsIndirectCount", route).is_none());
        // Not granted: not even asked.
        assert!(address(&mut loader, "glClipControl", None).is_none());
        assert_eq!(
            asked,
            ["glMultiDrawElementsIndirectCount", "glMultiDrawElementsIndirectCountARB"]
        );
    }
}
