//! Flag sets without a dependency: `flags!` makes a `u32` newtype with
//! named bits, `|`, `contains` and a `Debug` that lists the names.

/// A flag set: `flags! { /// doc  pub struct Name { /// doc  A = 1 << 0, ... } }`.
#[macro_export]
macro_rules! flags {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            $( $(#[$fmeta:meta])* $flag:ident = $value:expr, )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub struct $name(u32);

        impl $name {
            $( $(#[$fmeta])* pub const $flag: Self = Self($value); )+

            /// No flag.
            pub const NONE: Self = Self(0);

            /// From the bits, unknown ones dropped.
            #[must_use]
            pub const fn from_bits(bits: u32) -> Self {
                Self(bits & (0 $(| $value)+))
            }

            #[must_use]
            pub const fn bits(self) -> u32 {
                self.0
            }

            /// Every flag of `other` is set.
            #[must_use]
            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }

            /// Some flag of `other` is set.
            #[must_use]
            pub const fn intersects(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }

            #[must_use]
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }

            /// `self` and `other` together, in a `const`.
            #[must_use]
            pub const fn with(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }

            /// `self` without `other`.
            #[must_use]
            pub const fn without(self, other: Self) -> Self {
                Self(self.0 & !other.0)
            }
        }

        impl ::std::ops::BitOr for $name {
            type Output = Self;

            fn bitor(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }
        }

        impl ::std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, other: Self) {
                self.0 |= other.0;
            }
        }

        impl ::std::ops::BitAnd for $name {
            type Output = Self;

            fn bitand(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }
        }

        impl ::std::fmt::Debug for $name {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                let mut set = f.debug_set();
                $( if self.contains(Self::$flag) { set.entry(&::std::format_args!("{}", stringify!($flag))); } )+
                set.finish()
            }
        }
    };
}

#[cfg(test)]
mod tests {
    flags! {
        /// Test flags.
        pub struct Abc {
            A = 1 << 0,
            B = 1 << 1,
            C = 1 << 2,
        }
    }

    #[test]
    fn sets_combine_and_list_their_names() {
        let ab = Abc::A | Abc::B;
        assert!(ab.contains(Abc::A) && !ab.contains(Abc::C));
        assert!(ab.intersects(Abc::B | Abc::C));
        assert_eq!(ab.without(Abc::A), Abc::B);
        assert_eq!(Abc::from_bits(0xFF), Abc::A | Abc::B | Abc::C);
        assert_eq!(format!("{ab:?}"), "{A, B}");
        assert!(Abc::NONE.is_empty());
        assert_eq!(Abc::A.with(Abc::C).bits(), 0b101);
    }
}
