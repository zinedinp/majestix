//! Which handles go stale with which: a swapchain's images, the handles a
//! descriptor set names. Retiring a parent retires its children.

use std::collections::HashMap;

use crate::base::handle::Id;

/// Which handles go stale with which: a swapchain's images, the handles a
/// descriptor set names.
#[derive(Default)]
pub(crate) struct Deps {
    pub children: HashMap<Id, Vec<Id>>,
    pub parents: HashMap<Id, Vec<Id>>,
}

impl Deps {
    /// Takes `child` off its parents' lists.
    pub fn detach(&mut self, child: Id) {
        for parent in self.parents.remove(&child).unwrap_or_default() {
            if let Some(children) = self.children.get_mut(&parent) {
                children.retain(|&c| c != child);
                if children.is_empty() {
                    self.children.remove(&parent);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(slot: u32) -> Id {
        Id {
            device: 1,
            slot,
            generation: 1,
        }
    }

    #[test]
    fn detach_cleans_both_sides() {
        let mut deps = Deps::default();
        let (a, b, set) = (id(1), id(2), id(3));
        for p in [a, b] {
            deps.children.entry(p).or_default().push(set);
        }
        deps.parents.insert(set, vec![a, b]);
        deps.detach(set);
        assert!(deps.children.is_empty() && deps.parents.is_empty());
    }
}
