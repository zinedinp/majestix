//! Passes: a target bound, its attachments loaded and stored as asked;
//! and presenting, the one place an image is flipped.

use glow::HasContext;
use majestix_core::desc::{Class, Dimension, Load, PassDesc, Store};
use numerobis::gl::Capability;

use super::{InPass, Recording};
use crate::convert::int32;
use crate::handle::Texture;
use crate::render::target::Target;

/// The attachments to invalidate when the pass ends.
#[derive(Debug, Default)]
pub(super) struct Stores {
    discard: Vec<u32>,
}

impl<'a> Recording<'a> {
    /// Begins a pass on `target`: viewport and scissor cover it, then the
    /// loads run.
    ///
    /// # Panics
    ///
    /// For a stale target, or loads that don't match its attachments.
    pub fn begin_pass<'r>(&'r mut self, target: &Target, desc: &PassDesc<'_>) -> InPass<'r, 'a> {
        let device = self.0.device;
        device.check(target.id, "target");
        let formats: Vec<_> = target.colors().collect();
        assert_eq!(desc.colors.len(), formats.len(), "a load and store per colour attachment");
        assert_eq!(desc.depth.is_some(), target.depth.is_some(), "a depth load and store iff depth");
        let gl = device.gl();
        let (w, h) = (int32(target.extent.width), int32(target.extent.height));
        let mut invalidate = Vec::new();
        let mut discard = Vec::new();
        // SAFETY: a live framebuffer; clears with write masks opened.
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(target.fbo));
            gl.viewport(0, 0, w, h);
            gl.depth_range_f32(0.0, 1.0);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(0, 0, w, h);
            gl.color_mask(true, true, true, true);
            gl.depth_mask(true);
            for (i, (&(load, store), format)) in (0u32..).zip(desc.colors.iter().zip(&formats)) {
                let point = glow::COLOR_ATTACHMENT0 + i;
                match load {
                    Load::ClearColor(c) => {
                        if format.class() == Class::Uint {
                            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "integer clear values")]
                            let u = c.map(|v| v as u32);
                            gl.clear_buffer_u32_slice(glow::COLOR, i, &u);
                        } else {
                            gl.clear_buffer_f32_slice(glow::COLOR, i, &c);
                        }
                    }
                    Load::DontCare => invalidate.push(point),
                    Load::Keep | Load::ClearDepth(_) => {}
                }
                if store == Store::DontCare {
                    discard.push(point);
                }
            }
            if let (Some((load, store)), Some(format)) = (desc.depth, target.depth) {
                let point = if format.class() == Class::DepthStencil {
                    glow::DEPTH_STENCIL_ATTACHMENT
                } else {
                    glow::DEPTH_ATTACHMENT
                };
                match load {
                    Load::ClearDepth(d) if format.class() == Class::DepthStencil => {
                        gl.clear_buffer_depth_stencil(glow::DEPTH_STENCIL, 0, d, 0);
                    }
                    Load::ClearDepth(d) => gl.clear_buffer_f32_slice(glow::DEPTH, 0, &[d]),
                    Load::DontCare => invalidate.push(point),
                    Load::Keep | Load::ClearColor(_) => {}
                }
                if store == Store::DontCare {
                    discard.push(point);
                }
            }
            if !invalidate.is_empty() && device.has(Capability::InvalidateFramebuffer) {
                gl.invalidate_framebuffer(glow::FRAMEBUFFER, &invalidate);
            }
        }
        self.0.in_pass = Some(*target);
        // The clears opened the write masks: the pipeline's go back on.
        if let Some(pipeline) = self.0.bound.pipeline.clone()
            && let Some(fixed) = &pipeline.fixed
        {
            // SAFETY: state calls on the current context.
            unsafe { fixed.apply(gl, device.has(Capability::IndexedBlend)) };
        }
        InPass {
            rec: self,
            stores: Stores { discard },
        }
    }

    /// Shows `texture` in the window's framebuffer, `width` x `height`,
    /// flipped to GL's bottom-up window. The host swaps buffers after the
    /// frame is submitted.
    ///
    /// # Panics
    ///
    /// For a stale texture or one that isn't 2D.
    pub fn present(&mut self, texture: Texture, width: u32, height: u32) {
        blit_to_window(self.0.device, texture, width, height);
    }
}

impl<'r, 'a> InPass<'r, 'a> {
    /// Sets every texel of the target's depth attachment to `depth`
    /// (stencil 0), whatever the scissor.
    ///
    /// # Panics
    ///
    /// When the target has no depth attachment.
    pub fn clear_depth(&mut self, depth: f32) {
        let target = self.rec.0.in_pass.expect("a pass is open");
        let format = target.depth.expect("a depth clear on a target without depth");
        let gl = self.rec.0.device.gl();
        // SAFETY: plain state; the bound pipeline's depth mask and the
        // pass's scissor are put back after.
        unsafe {
            gl.disable(glow::SCISSOR_TEST);
            gl.depth_mask(true);
            if format.class() == Class::DepthStencil {
                gl.clear_buffer_depth_stencil(glow::DEPTH_STENCIL, 0, depth, 0);
            } else {
                gl.clear_buffer_f32_slice(glow::DEPTH, 0, &[depth]);
            }
            gl.enable(glow::SCISSOR_TEST);
            let write = self
                .rec
                .0
                .bound
                .pipeline
                .as_ref()
                .and_then(|p| p.fixed.as_ref())
                .and_then(|f| f.depth)
                .is_some_and(|d| d.write);
            gl.depth_mask(write);
        }
    }

    /// Ends the pass: attachments not stored are invalidated.
    #[must_use]
    pub fn end(self) -> &'r mut Recording<'a> {
        let mut this = std::mem::ManuallyDrop::new(self);
        this.finish();
        // SAFETY: `this` is never dropped and holds nothing else to free;
        // the reference is moved out once.
        unsafe { std::ptr::read(&raw const this.rec) }
    }

    fn finish(&mut self) {
        let device = self.rec.0.device;
        let gl = device.gl();
        // Taken, so `end`'s forgotten pass holds no allocation.
        let discard = std::mem::take(&mut self.stores.discard);
        // SAFETY: the pass's framebuffer is still bound.
        unsafe {
            if !discard.is_empty() && device.has(Capability::InvalidateFramebuffer) {
                gl.invalidate_framebuffer(glow::FRAMEBUFFER, &discard);
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        self.rec.0.in_pass = None;
    }
}

impl Drop for InPass<'_, '_> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Copies `texture` into the window's framebuffer of `width` x `height`,
/// flipped: GL counts the window's rows from the bottom.
///
/// # Panics
///
/// For a stale texture or one that isn't 2D.
pub(crate) fn blit_to_window(device: &crate::Device, texture: Texture, width: u32, height: u32) {
    device.check(texture.id, "texture");
    assert!(texture.dimension == Dimension::D2, "presenting a 2D texture");
    let gl = device.gl();
    let e = texture.extent;
    let filter = if (e.width, e.height) == (width, height) { glow::NEAREST } else { glow::LINEAR };
    // SAFETY: a temporary read framebuffer over a live texture.
    unsafe {
        let fbo = gl.create_framebuffer().expect("a framebuffer name");
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::READ_FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(texture.raw),
            0,
        );
        gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, None);
        // A raw copy, as into a Vulkan UNORM swapchain: an sRGB-capable
        // window framebuffer would otherwise encode the bytes once more.
        let srgb = device.plan().offer.info.version.api == numerobis::gl::Api::Gl;
        if srgb {
            gl.disable(glow::FRAMEBUFFER_SRGB);
        }
        gl.disable(glow::SCISSOR_TEST);
        gl.color_mask(true, true, true, true);
        gl.blit_framebuffer(
            0,
            0,
            int32(e.width),
            int32(e.height),
            0,
            int32(height),
            int32(width),
            0,
            glow::COLOR_BUFFER_BIT,
            filter,
        );
        gl.bind_framebuffer(glow::READ_FRAMEBUFFER, None);
        gl.delete_framebuffer(fbo);
        if srgb {
            gl.enable(glow::FRAMEBUFFER_SRGB);
        }
    }
}
