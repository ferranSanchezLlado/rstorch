//! [`Slots`]: changing several fields of a module, all or none.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::{Error, Result};
use crate::nn::param::ParamSnapshot;
use crate::nn::visit::{Leaf, LeafMut, visit_all, visit_all_mut, visit_rngs, visit_rngs_mut};
use crate::nn::{Module, Param, StateDict};
use crate::rng::Rng;
use crate::tensor::Tensor;

/// Fields of a module, with what should go there and what was there before.
///
/// They are found by path once, before the first write, and by their address
/// from then on. A hand-written module may name its leaves by a value, stream
/// state or frozen flag it holds, so its paths can mean something else halfway
/// through.
pub(crate) struct Slots {
    params: HashMap<usize, (Tensor, bool, ParamSnapshot)>,
    buffers: HashMap<usize, (Tensor, Tensor)>,
    rngs: HashMap<usize, (Rng, Rng)>,
    /// The path and address of every leaf and stream, in walk order.
    walk: Vec<(String, usize)>,
}

/// One of the [`Slots`], and what is known about it.
enum Slot<'a> {
    Param(&'a mut Param, &'a (Tensor, bool, ParamSnapshot)),
    Buffer(&'a mut Tensor, &'a (Tensor, Tensor)),
    Rng(&'a mut Rng, &'a (Rng, Rng)),
}

fn address<T>(field: &T) -> usize {
    std::ptr::from_ref(field) as usize
}

impl Slots {
    /// Plan to give `module` what `values` and `rngs` have for its paths, and to
    /// freeze exactly those of the parameters in `values` that are in `frozen`.
    /// The values have to fit; a later mismatch is an error all the same.
    pub(crate) fn of<M: Module + ?Sized>(
        module: &M,
        values: &StateDict,
        rngs: &BTreeMap<String, u64>,
        frozen: &BTreeSet<&str>,
    ) -> Slots {
        let mut slots = Slots {
            params: HashMap::new(),
            buffers: HashMap::new(),
            rngs: HashMap::new(),
            walk: walk(module),
        };
        visit_all(module, &mut |path, leaf| {
            let Some(value) = values.get(path) else {
                return;
            };
            match leaf {
                Leaf::Param(p) => {
                    let slot = (value.clone(), frozen.contains(path), p.snapshot());
                    slots.params.insert(address(p), slot);
                }
                Leaf::Buffer(t) => {
                    slots.buffers.insert(address(t), (value.clone(), t.clone()));
                }
            }
        });
        visit_rngs(module, &mut |path, rng| {
            if let Some(&state) = rngs.get(path) {
                let slot = (Rng::from_state(state), rng.clone());
                slots.rngs.insert(address(rng), slot);
            }
        });
        slots
    }

    /// Write everything and call `then`. If either fails, `module` gets back
    /// what it had, down to the same tensors.
    pub(crate) fn commit<M: Module + ?Sized>(
        &self,
        op: &'static str,
        module: &mut M,
        then: impl FnOnce(&mut M) -> Result<()>,
    ) -> Result<()> {
        let Err(error) = self.load(op, module).and_then(|()| then(module)) else {
            return Ok(());
        };
        let stuck = self.put_back(module);
        if stuck.is_empty() {
            return Err(error);
        }
        Err(Error::persistence_with(
            format!(
                "{op} failed, and so did undoing it: `{}` still hold what was loaded, because \
                 the module's `visit_mut` leaves them out while it is written to. The failure \
                 was: {error}",
                stuck.join("`, `")
            ),
            error,
        ))
    }

    /// Write the new contents. On an error some of them stay.
    fn load<M: Module + ?Sized>(&self, op: &'static str, module: &mut M) -> Result<()> {
        let mut failure = None;
        let reached = self.write(module, &mut |slot| match slot {
            Slot::Param(param, (value, frozen, _)) => {
                failure = failure.take().or(param.set(value.clone()).err());
                if *frozen {
                    param.freeze();
                } else {
                    param.unfreeze();
                }
            }
            Slot::Buffer(buffer, (value, _)) => *buffer = value.clone(),
            Slot::Rng(rng, (state, _)) => *rng = state.clone(),
        });
        if let Some(error) = failure {
            return Err(error);
        }
        if reached.len() == self.len() && walk(module) == self.walk {
            return Ok(());
        }
        Err(Error::invalid_arg(
            op,
            "the leaves of the module or their paths depend on what it holds; build it with \
             the values, streams and frozen parameters that decide them as in the saved run",
        ))
    }

    /// Write the old contents, whatever `module` holds now, and return the paths
    /// of those that could not be reached.
    fn put_back<M: Module + ?Sized>(&self, module: &mut M) -> Vec<&str> {
        let reached = self.write(module, &mut |slot| match slot {
            Slot::Param(param, (_, _, before)) => param.put_back(before),
            Slot::Buffer(buffer, (_, before)) => *buffer = before.clone(),
            Slot::Rng(rng, (_, before)) => *rng = before.clone(),
        });
        let is_slot = |address: &usize| {
            self.params.contains_key(address)
                || self.buffers.contains_key(address)
                || self.rngs.contains_key(address)
        };
        self.walk
            .iter()
            .filter(|(_, address)| is_slot(address) && !reached.contains(address))
            .map(|(path, _)| path.as_str())
            .collect()
    }

    fn len(&self) -> usize {
        self.params.len() + self.buffers.len() + self.rngs.len()
    }

    /// Give every slot to `f`, and return the addresses of those that `module`
    /// let it reach.
    ///
    /// One pass does for any walk that keeps [`Module`]'s contract. A walk that
    /// depends on what is being written can leave some out, and find them in
    /// another pass now that more is written. A pass that finds no new one wrote
    /// nothing new either, so the next would be the same.
    fn write<M: Module + ?Sized>(
        &self,
        module: &mut M,
        f: &mut dyn FnMut(Slot<'_>),
    ) -> HashSet<usize> {
        let mut reached = HashSet::new();
        loop {
            let before = reached.len();
            visit_all_mut(module, &mut |_, leaf| match leaf {
                LeafMut::Param(param) => {
                    if let Some(slot) = self.params.get(&address(param)) {
                        reached.insert(address(param));
                        f(Slot::Param(param, slot));
                    }
                }
                LeafMut::Buffer(buffer) => {
                    if let Some(slot) = self.buffers.get(&address(buffer)) {
                        reached.insert(address(buffer));
                        f(Slot::Buffer(buffer, slot));
                    }
                }
            });
            visit_rngs_mut(module, &mut |_, rng| {
                if let Some(slot) = self.rngs.get(&address(rng)) {
                    reached.insert(address(rng));
                    f(Slot::Rng(rng, slot));
                }
            });
            if reached.len() == self.len() || reached.len() == before {
                return reached;
            }
        }
    }
}

fn walk<M: Module + ?Sized>(module: &M) -> Vec<(String, usize)> {
    let mut walk = Vec::new();
    visit_all(module, &mut |path, leaf| {
        let address = match leaf {
            Leaf::Param(p) => address(p),
            Leaf::Buffer(t) => address(t),
        };
        walk.push((path.to_owned(), address));
    });
    visit_rngs(module, &mut |path, rng| {
        walk.push((path.to_owned(), address(rng)));
    });
    walk
}
