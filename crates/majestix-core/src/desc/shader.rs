//! What a shader stage is made with besides its code.

/// A specialization constant's value (`layout(constant_id = n)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Constant {
    Bool(bool),
    Int(i32),
    Uint(u32),
    Float(f32),
}

impl Constant {
    /// The 32 bits Vulkan's specialization data holds.
    #[must_use]
    pub const fn bits(self) -> u32 {
        match self {
            Self::Bool(b) => b as u32,
            Self::Int(i) => i.cast_unsigned(),
            Self::Uint(u) => u,
            Self::Float(f) => f.to_bits(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_keep_their_bits() {
        assert_eq!(Constant::Bool(true).bits(), 1);
        assert_eq!(Constant::Int(-1).bits(), u32::MAX);
        assert_eq!(Constant::Float(1.0).bits(), 0x3F80_0000);
    }
}
