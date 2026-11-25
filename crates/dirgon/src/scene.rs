//! Scene: generational entities + typed component storages (a deliberately small ECS).

use std::any::{Any, TypeId};
use std::collections::HashMap;

use dirgon_core::Transform;
use dirgon_render::ModelId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

trait Storage: Any {
    fn remove(&mut self, index: u32);
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Dense component storage with a sparse index (entity index -> dense slot).
struct SparseSet<T> {
    sparse: Vec<u32>,
    dense: Vec<u32>,
    data: Vec<T>,
}

const NONE: u32 = u32::MAX;

impl<T: 'static> SparseSet<T> {
    fn new() -> Self {
        Self { sparse: Vec::new(), dense: Vec::new(), data: Vec::new() }
    }
    fn insert(&mut self, index: u32, value: T) {
        let i = index as usize;
        if self.sparse.len() <= i {
            self.sparse.resize(i + 1, NONE);
        }
        if self.sparse[i] != NONE {
            self.data[self.sparse[i] as usize] = value;
        } else {
            self.sparse[i] = self.dense.len() as u32;
            self.dense.push(index);
            self.data.push(value);
        }
    }
    fn get(&self, index: u32) -> Option<&T> {
        let s = *self.sparse.get(index as usize)?;
        (s != NONE).then(|| &self.data[s as usize])
    }
    fn get_mut(&mut self, index: u32) -> Option<&mut T> {
        let s = *self.sparse.get(index as usize)?;
        (s != NONE).then(|| &mut self.data[s as usize])
    }
}

impl<T: 'static> Storage for SparseSet<T> {
    fn remove(&mut self, index: u32) {
        let i = index as usize;
        if i >= self.sparse.len() || self.sparse[i] == NONE {
            return;
        }
        let slot = self.sparse[i] as usize;
        let last = *self.dense.last().unwrap();
        self.dense.swap_remove(slot);
        self.data.swap_remove(slot);
        if slot < self.dense.len() {
            self.sparse[last as usize] = slot as u32;
        }
        self.sparse[i] = NONE;
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Built-in component: draw a model at the entity transform.
#[derive(Clone, Copy, Debug)]
pub struct MeshRenderer {
    pub model: ModelId,
    pub visible: bool,
}

/// Built-in component: human readable name.
#[derive(Clone, Debug)]
pub struct Name(pub String);

#[derive(Default)]
pub struct Scene {
    generations: Vec<u32>,
    alive: Vec<bool>,
    free: Vec<u32>,
    storages: HashMap<TypeId, Box<dyn Storage>>,
    /// When set, every spawned entity is appended here (streaming groups).
    pub recording: Option<Vec<Entity>>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spawn(&mut self) -> Entity {
        let index = match self.free.pop() {
            Some(i) => i,
            None => {
                self.generations.push(0);
                self.alive.push(false);
                self.generations.len() as u32 - 1
            }
        };
        self.alive[index as usize] = true;
        let e = Entity { index, generation: self.generations[index as usize] };
        if let Some(r) = self.recording.as_mut() {
            r.push(e);
        }
        e
    }

    /// Spawn with a transform and a model in one call (the common case for props).
    pub fn spawn_model(&mut self, model: ModelId, transform: Transform) -> Entity {
        let e = self.spawn();
        self.insert(e, transform);
        self.insert(e, MeshRenderer { model, visible: true });
        e
    }

    pub fn is_alive(&self, e: Entity) -> bool {
        self.alive.get(e.index as usize).copied().unwrap_or(false) && self.generations[e.index as usize] == e.generation
    }

    pub fn despawn(&mut self, e: Entity) {
        if !self.is_alive(e) {
            return;
        }
        for s in self.storages.values_mut() {
            s.remove(e.index);
        }
        self.alive[e.index as usize] = false;
        self.generations[e.index as usize] += 1;
        self.free.push(e.index);
    }

    fn storage<T: 'static>(&self) -> Option<&SparseSet<T>> {
        self.storages.get(&TypeId::of::<T>()).and_then(|s| s.as_any().downcast_ref())
    }
    fn storage_mut<T: 'static>(&mut self) -> &mut SparseSet<T> {
        self.storages
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(SparseSet::<T>::new()))
            .as_any_mut()
            .downcast_mut()
            .unwrap()
    }

    pub fn insert<T: 'static>(&mut self, e: Entity, c: T) {
        assert!(self.is_alive(e), "insert on dead entity");
        self.storage_mut::<T>().insert(e.index, c);
    }
    pub fn get<T: 'static>(&self, e: Entity) -> Option<&T> {
        if !self.is_alive(e) {
            return None;
        }
        self.storage::<T>()?.get(e.index)
    }
    pub fn get_mut<T: 'static>(&mut self, e: Entity) -> Option<&mut T> {
        if !self.is_alive(e) {
            return None;
        }
        self.storage_mut::<T>().get_mut(e.index)
    }
    pub fn remove<T: 'static>(&mut self, e: Entity) {
        if let Some(s) = self.storages.get_mut(&TypeId::of::<T>()) {
            s.remove(e.index);
        }
    }

    fn entity(&self, index: u32) -> Entity {
        Entity { index, generation: self.generations[index as usize] }
    }

    /// Iterate all entities having component `T`.
    pub fn query<T: 'static>(&self) -> impl Iterator<Item = (Entity, &T)> {
        self.storage::<T>()
            .into_iter()
            .flat_map(move |s| s.dense.iter().zip(&s.data).map(move |(&i, c)| (self.entity(i), c)))
    }

    /// Iterate entities having both `A` and `B`.
    pub fn query2<A: 'static, B: 'static>(&self) -> impl Iterator<Item = (Entity, &A, &B)> {
        let b = self.storage::<B>();
        self.query::<A>().filter_map(move |(e, a)| Some((e, a, b?.get(e.index)?)))
    }

    pub fn len(&self) -> usize {
        self.alive.iter().filter(|a| **a).count()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_insert_query_despawn() {
        let mut s = Scene::new();
        let a = s.spawn();
        let b = s.spawn();
        s.insert(a, Name("a".into()));
        s.insert(b, Name("b".into()));
        s.insert(b, 5u32);
        assert_eq!(s.query::<Name>().count(), 2);
        assert_eq!(s.query2::<Name, u32>().count(), 1);
        s.despawn(a);
        assert!(!s.is_alive(a));
        assert_eq!(s.query::<Name>().map(|(_, n)| n.0.clone()).collect::<Vec<_>>(), vec!["b"]);
        let c = s.spawn();
        assert_eq!(c.index, a.index);
        assert_ne!(c.generation, a.generation);
        assert!(s.get::<Name>(c).is_none());
    }
}
