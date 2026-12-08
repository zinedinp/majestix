//! Recording: [`Recording`] outside a pass takes copies, barriers and
//! dispatches; [`Recording::begin_pass`] gives an [`InPass`], which takes
//! draws. Both take [`Commands`].

use numerobis::elem::{Pod, as_bytes};

use super::{Backend, Barrier, Result};
use crate::desc::{
    Access, BufferCopy, ClearValue, Filter, IndexType, PassDesc, Rect, Region, Viewport,
};

/// What is recorded inside and outside passes alike.
pub trait Commands<B: Backend> {
    /// Push constants at `offset` bytes, for the pipeline bound last.
    fn push_bytes(&mut self, offset: u32, bytes: &[u8]);

    /// `data` as push constants at `offset` bytes.
    fn push<T: Pod>(&mut self, offset: u32, data: &[T])
    where
        Self: Sized,
    {
        self.push_bytes(offset, as_bytes(data));
    }

    fn set_viewport(&mut self, viewport: &Viewport);
    fn set_scissor(&mut self, rect: &Rect);

    /// Binds `set` as set `index` of the pipeline bound last, with one
    /// offset per dynamic uniform of the set.
    fn bind_set(&mut self, index: u32, set: &B::BindSet, dynamic_offsets: &[u32]);

    /// Binds `sets` as sets `first..`, none with dynamic uniforms, in one
    /// call where the backend can.
    fn bind_sets(&mut self, first: u32, sets: &[&B::BindSet]) {
        for (index, set) in (first..).zip(sets) {
            self.bind_set(index, set, &[]);
        }
    }

    fn begin_label(&mut self, name: &str);
    fn end_label(&mut self);
}

/// A recording outside a pass.
pub trait Recording<'a, B: Backend>: Commands<B> + Sized {
    /// Begins a pass on `target`; viewport and scissor cover it.
    fn begin_pass<'r>(&'r mut self, target: &B::Target, desc: &PassDesc<'_>) -> B::InPass<'r, 'a>
    where
        'a: 'r;

    fn barrier(&mut self, barriers: &[Barrier<B>]);

    fn copy_buffer(&mut self, src: B::Buffer, dst: B::Buffer, regions: &[BufferCopy]);

    /// `bytes` into `dst` at `offset`; both multiples of 4.
    fn update_buffer(&mut self, dst: B::Buffer, offset: u64, bytes: &[u8]);

    /// `size` bytes from `offset` set to the repeated `value`.
    fn fill_buffer(&mut self, dst: B::Buffer, offset: u64, size: u64, value: u32);

    /// Tightly packed texels from `src` at `offset` into `region` of `dst`,
    /// which is in [`Access::COPY_WRITE`].
    fn copy_buffer_to_texture(
        &mut self,
        src: B::Buffer,
        offset: u64,
        dst: B::Texture,
        region: Region,
    );

    /// [`copy_buffer_to_texture`](Self::copy_buffer_to_texture) for each
    /// `(offset, region)`, in one command where the backend can.
    fn copy_buffer_to_texture_regions(
        &mut self,
        src: B::Buffer,
        dst: B::Texture,
        regions: &[(u64, Region)],
    ) {
        for &(offset, region) in regions {
            self.copy_buffer_to_texture(src, offset, dst, region);
        }
    }

    /// `region` of `src`, which is in [`Access::COPY_READ`], into `dst`
    /// at `offset`, tightly packed.
    fn copy_texture_to_buffer(
        &mut self,
        src: B::Texture,
        region: Region,
        dst: B::Buffer,
        offset: u64,
    );

    /// `src_region` of `src` (in [`Access::COPY_READ`]) into `dst_region`
    /// of `dst` (in [`Access::COPY_WRITE`]), texel for texel: same extent,
    /// formats of the same size and aspect.
    fn copy_texture(
        &mut self,
        src: B::Texture,
        src_region: Region,
        dst: B::Texture,
        dst_region: Region,
    );

    /// `src_region` of `src` scaled into `dst_region` of `dst`, filtered
    /// by `filter` (colour only for [`Filter::Linear`]); layouts as for
    /// [`copy_texture`](Self::copy_texture).
    fn blit_texture(
        &mut self,
        src: B::Texture,
        src_region: Region,
        dst: B::Texture,
        dst_region: Region,
        filter: Filter,
    );

    /// Every mip and layer of `texture` (in [`Access::COPY_WRITE`], made
    /// with [`TextureUsage::COPY_DST`](crate::desc::TextureUsage)) set to
    /// `value`: a colour for colour formats, a depth for depth ones.
    fn clear_texture(&mut self, texture: B::Texture, value: ClearValue);

    /// Makes mips `1..` of `texture` from mip 0, which was last used as
    /// `before`; every mip leaves for `after`.
    fn generate_mips(&mut self, texture: B::Texture, before: Access, after: Access);

    fn bind_compute_pipeline(&mut self, pipeline: B::Pipeline);
    fn dispatch(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_indirect(&mut self, buffer: B::Buffer, offset: u64);

    /// # Errors
    ///
    /// Out of memory while recording.
    fn finish(self) -> Result<B::Recorded, B>;
}

/// A recording inside a pass. Dropping it ends the pass.
pub trait InPass<'r, 'a, B: Backend>: Commands<B> + Sized
where
    'a: 'r,
{
    fn bind_pipeline(&mut self, pipeline: B::Pipeline);

    /// Sets every texel of the pass's depth attachment to `depth` (stencil
    /// 0), whatever the scissor.
    fn clear_depth(&mut self, depth: f32);

    fn bind_vertex_buffers(&mut self, first: u32, buffers: &[(B::Buffer, u64)]);
    fn bind_index_buffer(&mut self, buffer: B::Buffer, offset: u64, ty: IndexType);
    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    );
    fn draw_indirect(&mut self, buffer: B::Buffer, offset: u64, count: u32, stride: u32);
    fn draw_indexed_indirect(&mut self, buffer: B::Buffer, offset: u64, count: u32, stride: u32);

    /// Up to `max` indexed draws, as many as the `u32` at `count_offset`
    /// of `counts` says.
    fn draw_indexed_indirect_count(
        &mut self,
        buffer: B::Buffer,
        offset: u64,
        counts: B::Buffer,
        count_offset: u64,
        max: u32,
        stride: u32,
    );

    /// Ends the pass, handing back the recording.
    fn end(self) -> &'r mut B::Recording<'a>;
}
