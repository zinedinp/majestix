//! What a pass does with its attachments when it begins and ends.

/// What an attachment holds when the pass begins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Load {
    /// What it held before.
    Keep,
    /// Cleared to this colour.
    ClearColor([f32; 4]),
    /// Cleared to this depth (and stencil 0).
    ClearDepth(f32),
    /// Anything: the pass writes every texel.
    DontCare,
}

/// What happens to an attachment when the pass ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Store {
    #[default]
    Keep,
    /// Not needed after the pass (depth of the last pass).
    DontCare,
}

/// What a texture is cleared to outside a pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClearValue {
    /// A colour; integer formats take it converted, saturating.
    Color([f32; 4]),
    /// A depth (and stencil 0).
    Depth(f32),
}

/// What a pass does with its attachments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PassDesc<'a> {
    /// Per colour attachment, in order.
    pub colors: &'a [(Load, Store)],
    pub depth: Option<(Load, Store)>,
}
