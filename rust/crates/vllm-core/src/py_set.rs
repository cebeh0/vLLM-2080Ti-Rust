// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A set of small numbers that lists them in the order in which a Python
//! `set` does: where the reference goes through one, the order decides what
//! it does first.
//!
//! The order is that of the hash table (CPython 3.12, `Objects/setobject.c`):
//! a number is its own hash, and a table of eight places takes four of them
//! before it grows. It is not the order of the numbers: `{7, 8}` lists 8
//! first.
//!
//! Written anew after that file's algorithm and checked against the
//! interpreter; CPython is by the Python Software Foundation (PSF License
//! Version 2).

/// `LINEAR_PROBES`, `PERTURB_SHIFT` and `PySet_MINSIZE`.
const LINEAR_PROBES: usize = 9;
const PERTURB_SHIFT: u32 = 5;
const MIN_SIZE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Free,
    /// A number was here (`dummy`).
    Removed,
    Number(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct PySet {
    /// As many places as a power of two.
    table: Vec<Place>,
    /// The places that hold a number or held one.
    fill: usize,
    used: usize,
}

impl Default for PySet {
    fn default() -> Self {
        Self {
            table: vec![Place::Free; MIN_SIZE],
            fill: 0,
            used: 0,
        }
    }
}

impl PySet {
    pub fn is_empty(&self) -> bool {
        self.used == 0
    }

    /// The numbers in the order of a Python `set`.
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.table.iter().filter_map(|place| match place {
            Place::Number(number) => Some(*number),
            Place::Free | Place::Removed => None,
        })
    }

    /// The place of `number`, or the free one where the search ends; and the
    /// last place on the way that held a number before.
    fn find(&self, number: usize) -> (usize, Option<usize>) {
        let mut removed = None;
        let mask = self.table.len() - 1;
        let mut perturb = number;
        let mut start = number & mask;
        loop {
            let probes = if start + LINEAR_PROBES <= mask {
                LINEAR_PROBES
            } else {
                0
            };
            for (at, place) in self.table.iter().enumerate().skip(start).take(1 + probes) {
                match *place {
                    Place::Free => return (at, removed),
                    Place::Number(other) if other == number => return (at, removed),
                    Place::Number(_) => {}
                    Place::Removed => removed = Some(at),
                }
            }
            perturb >>= PERTURB_SHIFT;
            start = (start.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }

    /// Whether `number` is new.
    pub fn insert(&mut self, number: usize) -> bool {
        let (at, removed) = self.find(number);
        if self.table[at] != Place::Free {
            return false;
        }
        self.used += 1;
        if let Some(at) = removed {
            self.table[at] = Place::Number(number);
            return true;
        }
        self.table[at] = Place::Number(number);
        self.fill += 1;
        if self.fill * 5 >= (self.table.len() - 1) * 3 {
            self.grow();
        }
        true
    }

    /// `set_table_resize`: the removed numbers give their places back.
    fn grow(&mut self) {
        let mut size = MIN_SIZE;
        while size <= self.used * 4 {
            size *= 2;
        }
        let old = std::mem::replace(&mut self.table, vec![Place::Free; size]);
        for place in old {
            if let Place::Number(number) = place {
                let (at, _) = self.find(number);
                self.table[at] = place;
            }
        }
        self.fill = self.used;
    }

    /// Whether `number` was there.
    pub fn remove(&mut self, number: usize) -> bool {
        let (at, _) = self.find(number);
        if self.table[at] == Place::Free {
            return false;
        }
        self.table[at] = Place::Removed;
        self.used -= 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_of(numbers: &[usize]) -> PySet {
        let mut set = PySet::default();
        for &number in numbers {
            set.insert(number);
        }
        set
    }

    #[test]
    fn eight_places_wrap_around() {
        assert_eq!(set_of(&[7, 8]).iter().collect::<Vec<_>>(), [8, 7]);
        // The fifth number makes the table grow.
        let mut set = set_of(&[7, 8, 9, 10]);
        assert_eq!(set.iter().collect::<Vec<_>>(), [8, 9, 10, 7]);
        assert!(set.insert(11) && !set.insert(11));
        assert_eq!(set.iter().collect::<Vec<_>>(), [7, 8, 9, 10, 11]);
        assert!(set.remove(8) && !set.remove(8));
        assert_eq!(set.iter().collect::<Vec<_>>(), [7, 9, 10, 11]);
    }

    /// The digest is that of the same steps in the Python 3.12 of the
    /// reference's image:
    ///
    /// ```python
    /// M = 2**64 - 1
    /// x, h, s, limit = 1, 0, set(), 8
    /// for step in range(200_000):
    ///     x = (x * 6364136223846793005 + 1442695040888963407) & M
    ///     if step % 97 == 0:
    ///         s, limit = set(), 4 + (x >> 40) % 200
    ///     v = (x >> 33) % limit
    ///     if (x >> 60) % 4: s.add(v)
    ///     else: s.discard(v)
    ///     for v in s: h = (h * 1000003 + v + 1) & M
    /// ```
    #[test]
    fn the_order_is_pythons() {
        let (mut x, mut digest) = (1u64, 0u64);
        let (mut set, mut limit) = (PySet::default(), 8);
        for step in 0..200_000 {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if step % 97 == 0 {
                (set, limit) = (PySet::default(), 4 + (x >> 40) % 200);
            }
            let number = ((x >> 33) % limit) as usize;
            if (x >> 60) % 4 != 0 {
                set.insert(number);
            } else {
                set.remove(number);
            }
            for number in set.iter() {
                digest = digest
                    .wrapping_mul(1_000_003)
                    .wrapping_add(number as u64 + 1);
            }
        }
        assert_eq!(digest, 16_847_474_528_003_714_635);
    }
}
