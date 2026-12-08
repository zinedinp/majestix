//! What any pass can draw into: the views of a target, and per load and
//! store combination the [`Pass`] and [`Target`] for it, made on first use.
//! Framebuffers stay compatible across passes that differ only in their
//! load and store operations, so the combinations share pipelines.

use std::sync::Mutex;

use ash::vk;
use majestix_core::Small;
use majestix_core::backend::View;
use majestix_core::desc::{Class, Format, Load, PassDesc, Store};

use super::Vulkan;
use crate::base::handle::ImageView;
use crate::command::{InPass, Recording};
use crate::device::{Device, lock};
use crate::error::Result;
use crate::render::{Attachment, Pass, Target};

/// Load and store per attachment, colours then depth.
type Ops = Vec<(vk::AttachmentLoadOp, vk::AttachmentStoreOp)>;

/// One combination's pass and the framebuffer (or views) for it.
type Made = (Ops, Pass, Target);

/// The views a pass draws into, all of one size.
pub struct RenderTarget {
    device: Device,
    colors: Vec<(ImageView, Format)>,
    depth: Option<(ImageView, Format)>,
    extent: vk::Extent2D,
    passes: Mutex<Vec<Made>>,
}

impl std::fmt::Debug for RenderTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderTarget")
            .field("colors", &self.colors)
            .field("depth", &self.depth)
            .field("extent", &self.extent)
            .finish_non_exhaustive()
    }
}

const fn ops(load: Load, store: Store) -> (vk::AttachmentLoadOp, vk::AttachmentStoreOp) {
    let load = match load {
        Load::Keep => vk::AttachmentLoadOp::LOAD,
        Load::ClearColor(_) | Load::ClearDepth(_) => vk::AttachmentLoadOp::CLEAR,
        Load::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    };
    let store = match store {
        Store::Keep => vk::AttachmentStoreOp::STORE,
        Store::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    };
    (load, store)
}

fn clear(load: Load, format: Format) -> vk::ClearValue {
    match load {
        Load::ClearColor(c) => vk::ClearValue {
            color: clear_color(c, format),
        },
        Load::ClearDepth(depth) => vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
        },
        Load::Keep | Load::DontCare => vk::ClearValue::default(),
    }
}

/// `c` as a clear colour of `format`'s class: integers saturating.
pub(crate) fn clear_color(c: [f32; 4], format: Format) -> vk::ClearColorValue {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "integer clear values, saturating"
    )]
    match format.class() {
        Class::Uint => vk::ClearColorValue {
            uint32: c.map(|v| v as u32),
        },
        Class::Sint => vk::ClearColorValue {
            int32: c.map(|v| v as i32),
        },
        Class::Float | Class::Depth | Class::DepthStencil => vk::ClearColorValue { float32: c },
    }
}

impl RenderTarget {
    /// # Errors
    ///
    /// Out of memory.
    ///
    /// # Panics
    ///
    /// With no attachment, a stale texture, one not made for its use, or
    /// attachments of different sizes.
    pub(crate) fn new(
        device: &Device,
        colors: &[View<Vulkan>],
        depth: Option<View<Vulkan>>,
    ) -> Result<Self> {
        use majestix_core::desc::TextureUsage as U;
        assert!(
            !colors.is_empty() || depth.is_some(),
            "a target without attachments"
        );
        let view = |v: &View<Vulkan>, usage: U| -> Result<(ImageView, Format)> {
            assert!(
                v.texture.usage.contains(usage),
                "an attachment without {usage:?}"
            );
            Ok((
                device.subview(v.texture, v.mip, Some(v.layer))?,
                v.texture.format,
            ))
        };
        let colors = colors
            .iter()
            .map(|v| view(v, U::COLOR_TARGET))
            .collect::<Result<Vec<_>>>()?;
        let depth = depth.map(|v| view(&v, U::DEPTH_TARGET)).transpose()?;
        let e = colors
            .first()
            .or(depth.as_ref())
            .map_or_else(vk::Extent3D::default, |(v, _)| v.extent());
        Ok(Self {
            device: device.clone(),
            colors,
            depth,
            extent: vk::Extent2D {
                width: e.width,
                height: e.height,
            },
            passes: Mutex::new(Vec::new()),
        })
    }

    /// Makes the pass and framebuffer of `desc`'s loads and stores.
    ///
    /// # Errors
    ///
    /// Out of memory.
    pub(crate) fn prepare(&self, desc: &PassDesc<'_>) -> Result<()> {
        self.made(&mut lock(&self.passes), desc).map(drop)
    }

    /// Where in `passes` `desc`'s combination is, made if it is new.
    fn made(&self, passes: &mut Vec<Made>, desc: &PassDesc<'_>) -> Result<usize> {
        let ops_of: Small<_, 9> = Small::collect(
            desc.colors
                .iter()
                .chain(&desc.depth)
                .map(|&(l, s)| ops(l, s)),
        );
        if let Some(at) = passes.iter().position(|(o, _, _)| o[..] == ops_of[..]) {
            return Ok(at);
        }
        let attachment = |format: Format, (load, store)| Attachment {
            load,
            store,
            ..Attachment::cleared(crate::format::from_desc(format))
        };
        let colors: Vec<_> = self
            .colors
            .iter()
            .zip(ops_of.iter())
            .map(|(&(_, f), &o)| attachment(f, o))
            .collect();
        let depth = self
            .depth
            .map(|(_, f)| attachment(f, ops_of[self.colors.len()]));
        let pass = Pass::new(&self.device, &colors, depth)?;
        let views: Vec<ImageView> = self.colors.iter().map(|&(v, _)| v).collect();
        let target = Target::new(&pass, &views, self.depth.map(|(v, _)| v))?;
        passes.push((ops_of.to_vec(), pass, target));
        Ok(passes.len() - 1)
    }

    /// Begins `desc`'s pass on `rec`, viewport and scissor covering the
    /// target.
    ///
    /// # Panics
    ///
    /// When the loads don't match the attachments, or the pass or
    /// framebuffer for a new combination can't be made (out of memory).
    pub(crate) fn begin<'r, 'a>(
        &self,
        rec: &'r mut Recording<'a>,
        desc: &PassDesc<'_>,
    ) -> InPass<'r, 'a> {
        assert_eq!(
            desc.colors.len(),
            self.colors.len(),
            "a load and store per colour attachment"
        );
        assert_eq!(
            desc.depth.is_some(),
            self.depth.is_some(),
            "a depth load and store iff depth"
        );
        let clears: Small<vk::ClearValue, 9> = Small::collect(
            desc.colors
                .iter()
                .zip(&self.colors)
                .map(|(&(l, _), &(_, f))| clear(l, f))
                .chain(
                    desc.depth
                        .zip(self.depth)
                        .map(|((l, _), (_, f))| clear(l, f)),
                ),
        );
        let mut passes = lock(&self.passes);
        let at = self
            .made(&mut passes, desc)
            .expect("a render pass and framebuffer");
        let mut pass = rec.begin_pass(&passes[at].2, &clears);
        drop(passes);
        let full = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: self.extent,
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "framebuffer sizes are far below 2^24"
        )]
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        pass.set_viewport(0, &[viewport]);
        pass.set_scissor(0, &[full]);
        pass
    }
}
