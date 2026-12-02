//! A short list on the stack, on the heap past `N`: what a command's
//! arrays (barriers, vertex buffers) are built in, so the usual call
//! doesn't allocate.

use std::ops::Deref;

pub enum Small<T, const N: usize> {
    Inline([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> Small<T, N> {
    /// The items, inline when they fit.
    pub fn collect(items: impl ExactSizeIterator<Item = T>) -> Self {
        let len = items.len();
        if len > N {
            return Self::Heap(items.collect());
        }
        let mut inline = [T::default(); N];
        for (slot, item) in inline.iter_mut().zip(items) {
            *slot = item;
        }
        Self::Inline(inline, len)
    }
}

impl<T, const N: usize> Deref for Small<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Inline(items, len) => &items[..*len],
            Self::Heap(items) => items,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Small;

    #[test]
    fn inline_then_heap() {
        let a: Small<u32, 4> = Small::collect([1, 2, 3].into_iter());
        assert!(matches!(a, Small::Inline(_, 3)));
        assert_eq!(&*a, [1, 2, 3]);
        let b: Small<u32, 2> = Small::collect([1, 2, 3].into_iter());
        assert!(matches!(b, Small::Heap(_)));
        assert_eq!(&*b, [1, 2, 3]);
        let empty: Small<u32, 2> = Small::collect(std::iter::empty());
        assert!(empty.is_empty());
    }
}
