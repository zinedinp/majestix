//! Passes, on whichever route the plan granted: dynamic rendering
//! (`vkCmdBeginRendering`, 1.3 or `VK_KHR_dynamic_rendering`), else a
//! render pass and framebuffers. The host describes the attachments once
//! and records the same way on both.
//!
//! Neither route transitions layouts: attachments are in
//! `ATTACHMENT_OPTIMAL` during the pass (the colour or depth layout
//! without `synchronization2`), and barriers before and after move them,
//! as dynamic rendering needs anyway.

use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

use ash::vk::{self, Handle as _};

use crate::base::handle::{Framebuffer, ImageView, Kind, RenderPass};
use crate::device::{Device, Shared, Via};
use crate::error::Result;

/// One attachment of a [`Pass`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attachment {
    pub format: vk::Format,
    pub samples: vk::SampleCountFlags,
    pub load: vk::AttachmentLoadOp,
    pub store: vk::AttachmentStoreOp,
}

impl Attachment {
    /// One sample, cleared, stored.
    #[must_use]
    pub fn cleared(format: vk::Format) -> Self {
        Self {
            format,
            samples: vk::SampleCountFlags::TYPE_1,
            load: vk::AttachmentLoadOp::CLEAR,
            store: vk::AttachmentStoreOp::STORE,
        }
    }

    /// One sample, loaded, stored.
    #[must_use]
    pub fn loaded(format: vk::Format) -> Self {
        Self {
            load: vk::AttachmentLoadOp::LOAD,
            ..Self::cleared(format)
        }
    }
}

/// What a pass draws into: its attachments' formats and load and store
/// operations, and on the render pass route the render pass, which stays
/// until the pass and every [`Target`] made for it are gone.
pub struct Pass {
    core: Arc<PassCore>,
}

struct PassCore {
    device: Device,
    key: u64,
    render: Option<RenderPass>,
    colors: Vec<Attachment>,
    color_formats: Vec<vk::Format>,
    depth: Option<Attachment>,
}

/// What a graphics pipeline for a [`Pass`] is created with.
pub enum PipelineTarget<'a> {
    /// `VkGraphicsPipelineCreateInfo::renderPass`, subpass 0.
    RenderPass(vk::RenderPass),
    /// Chained to `VkGraphicsPipelineCreateInfo::pNext`.
    Rendering(vk::PipelineRenderingCreateInfo<'a>),
}

fn has_stencil(format: vk::Format) -> bool {
    crate::base::format::aspect(format).contains(vk::ImageAspectFlags::STENCIL)
}

fn has_depth(format: vk::Format) -> bool {
    crate::base::format::aspect(format).contains(vk::ImageAspectFlags::DEPTH)
}

impl Pass {
    /// A pass with `colors` and an optional depth (and stencil)
    /// attachment, whose stencil loads and stores as its depth does.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub fn new(device: &Device, colors: &[Attachment], depth: Option<Attachment>) -> Result<Self> {
        let s = &*device.shared;
        s.alive()?;
        let key = s.next_pass.fetch_add(1, SeqCst);
        let color_layout = s.layout(
            vk::ImageLayout::ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
        );
        let depth_layout = s.layout(
            vk::ImageLayout::ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::DEPTH,
        );
        let render_pass = if s.rendering.is_some() {
            None
        } else {
            // `load_op` and `store_op` are for colour and depth; a stencil
            // aspect loads and stores as the depth does.
            let describe = |a: &Attachment, layout| {
                let ops = |on: bool| {
                    if on {
                        (a.load, a.store)
                    } else {
                        (
                            vk::AttachmentLoadOp::DONT_CARE,
                            vk::AttachmentStoreOp::DONT_CARE,
                        )
                    }
                };
                let aspect = crate::base::format::aspect(a.format);
                let (load, store) =
                    ops(aspect
                        .intersects(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH));
                let (stencil_load, stencil_store) =
                    ops(aspect.contains(vk::ImageAspectFlags::STENCIL));
                vk::AttachmentDescription::default()
                    .format(a.format)
                    .samples(a.samples)
                    .load_op(load)
                    .store_op(store)
                    .stencil_load_op(stencil_load)
                    .stencil_store_op(stencil_store)
                    .initial_layout(layout)
                    .final_layout(layout)
            };
            let mut descriptions: Vec<_> =
                colors.iter().map(|a| describe(a, color_layout)).collect();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "attachment counts are tiny"
            )]
            let refs: Vec<_> = (0..colors.len() as u32)
                .map(|i| vk::AttachmentReference {
                    attachment: i,
                    layout: color_layout,
                })
                .collect();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "attachment counts are tiny"
            )]
            let depth_ref = depth.map(|_| vk::AttachmentReference {
                attachment: colors.len() as u32,
                layout: depth_layout,
            });
            if let Some(d) = &depth {
                descriptions.push(describe(d, depth_layout));
            }
            let mut subpass = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&refs);
            if let Some(r) = &depth_ref {
                subpass = subpass.depth_stencil_attachment(r);
            }
            let subpasses = [subpass];
            let info = vk::RenderPassCreateInfo::default()
                .attachments(&descriptions)
                .subpasses(&subpasses);
            // SAFETY: the arrays outlive the call and name no handles.
            let raw = s.vk(unsafe { s.raw.create_render_pass(&info, None) })?;
            let id = s.registry.insert(Kind::RenderPass, raw.as_raw(), 0, 0);
            Some(RenderPass { raw, id })
        };
        Ok(Self {
            core: Arc::new(PassCore {
                device: device.clone(),
                key,
                render: render_pass,
                colors: colors.to_vec(),
                color_formats: colors.iter().map(|a| a.format).collect(),
                depth,
            }),
        })
    }

    #[must_use]
    pub fn colors(&self) -> &[Attachment] {
        &self.core.colors
    }

    #[must_use]
    pub fn depth(&self) -> Option<Attachment> {
        self.core.depth
    }

    pub(crate) fn device_id(&self) -> u32 {
        self.core.device.shared.id
    }

    /// What its graphics pipelines are created with.
    #[must_use]
    pub fn pipeline_target(&self) -> PipelineTarget<'_> {
        let core = &*self.core;
        if let Some(rp) = core.render {
            PipelineTarget::RenderPass(rp.raw)
        } else {
            let depth = core.depth.map_or(vk::Format::UNDEFINED, |d| d.format);
            let stencil = core
                .depth
                .filter(|d| has_stencil(d.format))
                .map_or(vk::Format::UNDEFINED, |d| d.format);
            let depth = if has_depth(depth) {
                depth
            } else {
                vk::Format::UNDEFINED
            };
            PipelineTarget::Rendering(
                vk::PipelineRenderingCreateInfo::default()
                    .color_attachment_formats(&core.color_formats)
                    .depth_attachment_format(depth)
                    .stencil_attachment_format(stencil),
            )
        }
    }
}

impl Drop for PassCore {
    fn drop(&mut self) {
        if let Some(rp) = self.render {
            self.device.retire(rp);
        }
    }
}

/// The image views a [`Pass`] draws into, all of one extent; on the render
/// pass route with its framebuffer.
pub struct Target {
    core: Arc<PassCore>,
    framebuffer: Option<Framebuffer>,
    colors: Vec<(ImageView, Attachment)>,
    depth: Option<(ImageView, Attachment)>,
    extent: vk::Extent2D,
}

impl Target {
    /// `colors` and `depth` for `pass`, in its order.
    ///
    /// # Errors
    ///
    /// Out of memory; [`Error::Stale`](crate::Error::Stale) when a view was retired; the device is
    /// lost.
    ///
    /// # Panics
    ///
    /// When the views don't match the pass's attachments
    /// (count, format, samples), or differ in extent.
    pub fn new(pass: &Pass, colors: &[ImageView], depth: Option<ImageView>) -> Result<Self> {
        let core = &*pass.core;
        let s = &*core.device.shared;
        s.alive()?;
        assert_eq!(
            colors.len(),
            core.colors.len(),
            "colour views for another pass"
        );
        assert_eq!(
            depth.is_some(),
            core.depth.is_some(),
            "depth view for another pass"
        );
        let all: Vec<(ImageView, Attachment)> = colors
            .iter()
            .copied()
            .zip(core.colors.iter().copied())
            .chain(depth.zip(core.depth))
            .collect();
        let extent = all
            .first()
            .map_or(vk::Extent3D::default(), |(v, _)| v.extent);
        for (view, a) in &all {
            s.try_check(view)?;
            assert!(s.registry.is_live(view.image), "view of a retired image");
            assert_eq!(view.format, a.format, "view format differs from the pass's");
            assert_eq!(
                view.samples, a.samples,
                "view samples differ from the pass's"
            );
            assert_eq!(view.extent, extent, "views of different extents");
        }
        let extent = vk::Extent2D {
            width: extent.width,
            height: extent.height,
        };
        let framebuffer = match core.render {
            None => None,
            Some(rp) => {
                s.try_check(&rp)?;
                let views: Vec<_> = all.iter().map(|(v, _)| v.raw).collect();
                let info = vk::FramebufferCreateInfo::default()
                    .render_pass(rp.raw)
                    .attachments(&views)
                    .width(extent.width)
                    .height(extent.height)
                    .layers(1);
                // SAFETY: live views matching the pass's attachments.
                let raw = s.vk(unsafe { s.raw.create_framebuffer(&info, None) })?;
                let id = s.registry.insert(Kind::Framebuffer, raw.as_raw(), 0, 0);
                Some(Framebuffer { raw, id })
            }
        };
        let depth = depth.zip(core.depth);
        Ok(Self {
            core: pass.core.clone(),
            framebuffer,
            colors: all.into_iter().take(colors.len()).collect(),
            depth,
            extent,
        })
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// How many colour attachments it has.
    pub(crate) fn color_count(&self) -> u32 {
        u32::try_from(self.colors.len()).unwrap_or(u32::MAX)
    }

    /// The aspects of its depth attachment, empty without one.
    pub(crate) fn depth_aspect(&self) -> vk::ImageAspectFlags {
        self.depth
            .map_or(vk::ImageAspectFlags::empty(), |(view, _)| {
                crate::base::format::aspect(view.format())
            })
    }

    /// The layers every view of it has.
    pub(crate) fn layers(&self) -> u32 {
        self.colors
            .iter()
            .map(|(view, _)| view)
            .chain(self.depth.as_ref().map(|(view, _)| view))
            .map(|view| view.range().layer_count)
            .min()
            .unwrap_or(1)
    }

    /// The key of the pass it was made for.
    #[must_use]
    pub fn pass_key(&self) -> u64 {
        self.core.key
    }

    /// Records the begin; `true` when it went through dynamic rendering.
    pub(crate) fn begin(
        &self,
        s: &Shared,
        cmd: vk::CommandBuffer,
        clears: &[vk::ClearValue],
    ) -> bool {
        assert_eq!(s.id, self.core.device.shared.id, "target of another device");
        for (view, _) in self.colors.iter().chain(&self.depth) {
            s.check(view);
            assert!(s.registry.is_live(view.image), "view of a retired image");
        }
        let last_clear = self
            .colors
            .iter()
            .chain(&self.depth)
            .enumerate()
            .filter(|(_, (_, a))| a.load == vk::AttachmentLoadOp::CLEAR)
            .map(|(i, _)| i)
            .last();
        if let Some(last) = last_clear {
            assert!(clears.len() > last, "no clear value for attachment {last}");
        }
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.extent,
        };
        let clear = |i: usize| clears.get(i).copied().unwrap_or_default();
        let Some(route) = &s.rendering else {
            let fb = self
                .framebuffer
                .expect("render pass route without a framebuffer");
            let rp = self
                .core
                .render
                .expect("render pass route without a render pass");
            s.check(&fb);
            s.check(&rp);
            let info = vk::RenderPassBeginInfo::default()
                .render_pass(rp.raw)
                .framebuffer(fb.raw)
                .render_area(area)
                .clear_values(clears);
            // SAFETY: a live render pass and framebuffer of live views.
            unsafe {
                s.raw
                    .cmd_begin_render_pass(cmd, &info, vk::SubpassContents::INLINE);
            };
            return false;
        };
        let color_layout = s.layout(
            vk::ImageLayout::ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::COLOR,
        );
        let depth_layout = s.layout(
            vk::ImageLayout::ATTACHMENT_OPTIMAL,
            vk::ImageAspectFlags::DEPTH,
        );
        let colors: Vec<_> = self
            .colors
            .iter()
            .enumerate()
            .map(|(i, (view, a))| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view.raw)
                    .image_layout(color_layout)
                    .load_op(a.load)
                    .store_op(a.store)
                    .clear_value(clear(i))
            })
            .collect();
        let depth = self.depth.map(|(view, a)| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view.raw)
                .image_layout(depth_layout)
                .load_op(a.load)
                .store_op(a.store)
                .clear_value(clear(self.colors.len()))
        });
        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&colors);
        if let (Some(d), Some((_, a))) = (&depth, &self.depth) {
            if has_depth(a.format) {
                info = info.depth_attachment(d);
            }
            if has_stencil(a.format) {
                info = info.stencil_attachment(d);
            }
        }
        // SAFETY: live views; the attachment infos outlive the call.
        unsafe {
            match route {
                Via::Core => s.raw.cmd_begin_rendering(cmd, &info),
                Via::Ext(fns) => fns.cmd_begin_rendering(cmd, &info),
            }
        }
        true
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        if let Some(fb) = self.framebuffer {
            self.core.device.retire(fb);
        }
    }
}
