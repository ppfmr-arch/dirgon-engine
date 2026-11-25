//! Background asset loading on the rayon pool. Results are polled from the main thread,
//! where GPU upload happens.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};

use crate::environment::EnvironmentData;
use crate::model::ModelData;
use crate::texture::{TexKind, TextureData};

pub type RequestId = u64;

pub enum LoadResult {
    Model { id: RequestId, path: PathBuf, result: Result<Arc<ModelData>> },
    Texture { id: RequestId, path: PathBuf, result: Result<Arc<TextureData>> },
    Environment { id: RequestId, path: PathBuf, result: Result<Box<EnvironmentData>> },
}

impl LoadResult {
    pub fn id(&self) -> RequestId {
        match self {
            Self::Model { id, .. } | Self::Texture { id, .. } | Self::Environment { id, .. } => *id,
        }
    }
}

pub struct AssetLoader {
    tx: Sender<LoadResult>,
    rx: Receiver<LoadResult>,
    next: RequestId,
    pending: usize,
}

impl Default for AssetLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetLoader {
    pub fn new() -> Self {
        let (tx, rx) = unbounded();
        Self { tx, rx, next: 1, pending: 0 }
    }

    fn id(&mut self) -> RequestId {
        self.pending += 1;
        self.next += 1;
        self.next - 1
    }

    pub fn load_model(&mut self, path: impl AsRef<Path>) -> RequestId {
        let id = self.id();
        let path = path.as_ref().to_path_buf();
        let tx = self.tx.clone();
        rayon::spawn(move || {
            let result = ModelData::load(&path).map(Arc::new);
            let _ = tx.send(LoadResult::Model { id, path, result });
        });
        id
    }

    pub fn load_texture(&mut self, path: impl AsRef<Path>, kind: TexKind) -> RequestId {
        let id = self.id();
        let path = path.as_ref().to_path_buf();
        let tx = self.tx.clone();
        rayon::spawn(move || {
            let result = TextureData::load(&path, kind).map(Arc::new);
            let _ = tx.send(LoadResult::Texture { id, path, result });
        });
        id
    }

    /// `sky` optionally points at a higher-resolution version used only for the background.
    pub fn load_environment(&mut self, path: impl AsRef<Path>, sky: Option<PathBuf>) -> RequestId {
        let id = self.id();
        let path = path.as_ref().to_path_buf();
        let tx = self.tx.clone();
        rayon::spawn(move || {
            let result = EnvironmentData::load_hdr(&path).and_then(|e| match sky {
                Some(s) if s.exists() => e.with_sky_from(s),
                _ => Ok(e),
            });
            let _ = tx.send(LoadResult::Environment { id, path, result: result.map(Box::new) });
        });
        id
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Non-blocking: everything that finished since the last call.
    pub fn poll(&mut self) -> Vec<LoadResult> {
        let out: Vec<_> = self.rx.try_iter().collect();
        self.pending -= out.len();
        out
    }

    /// Blocks until at least one result arrives (or nothing is pending).
    pub fn wait_one(&mut self) -> Option<LoadResult> {
        if self.pending == 0 {
            return None;
        }
        let r = self.rx.recv().ok()?;
        self.pending -= 1;
        Some(r)
    }
}
