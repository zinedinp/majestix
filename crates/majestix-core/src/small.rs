//! A short list on the stack, on the heap past `N`: what a command's
//! arrays (barriers, vertex buffers) are built in, so the usual call
//! doesn't allocate.

use std::mem::MaybeUninit;
use std::ops::Deref;

pub enum Small<T: Copy, const N: usize> {
    /// The first `.1` are set.
    Inline([MaybeUninit<T>; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> Small<T, N> {
    /// The items, inline while they fit, moved to the heap past `N`.
    pub fn collect(items: impl IntoIterator<Item = T>) -> Self {
        let mut inline = [MaybeUninit::uninit(); N];
        let mut items = items.into_iter();
        for len in 0..N {
            match items.next() {
                Some(item) => inline[len] = MaybeUninit::new(item),
                None => return Self::Inline(inline, len),
            }
        }
        match items.next() {
            None => Self::Inline(inline, N),
            Some(next) => {
                let mut heap = Vec::with_capacity(N * 2);
                // SAFETY: every slot was set in the loop above.
                heap.extend(inline.iter().map(|slot| unsafe { slot.assume_init() }));
                heap.push(next);
                heap.extend(items);
                Self::Heap(heap)
            }
        }
    }
}

impl<T: Copy, const N: usize> Deref for Small<T, N> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            // SAFETY: the first `len` slots are set (`collect`), and
            // `MaybeUninit<T>` is laid out as `T`.
            Self::Inline(items, len) => unsafe {
                std::slice::from_raw_parts(items.as_ptr().cast::<T>(), *len)
            },
            Self::Heap(items) => items,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Small;

    #[test]
    fn inline_then_heap() {
        let a: Small<u32, 4> = Small::collect([1, 2, 3]);
        assert!(matches!(a, Small::Inline(_, 3)));
        assert_eq!(&*a, [1, 2, 3]);
        let b: Small<u32, 2> = Small::collect([1, 2, 3]);
        assert!(matches!(b, Small::Heap(_)));
        assert_eq!(&*b, [1, 2, 3]);
        let empty: Small<u32, 2> = Small::collect(std::iter::empty());
        assert!(empty.is_empty());
        let full: Small<u32, 3> = Small::collect((0..6).filter(|n| n % 2 == 0));
        assert!(matches!(full, Small::Inline(_, 3)));
        assert_eq!(&*full, [0, 2, 4]);
    }
}
