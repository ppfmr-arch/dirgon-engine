//! Dirgon asset pipeline: CPU-side model/texture/environment data, glTF import,
//! animation sampling and a background loader. No GPU code lives here.

pub mod animation;
pub mod environment;
pub mod loader;
pub mod lod;
pub mod model;
pub mod procedural;
pub mod texture;

pub use animation::{AnimationClip, Pose, Skeleton};
pub use environment::EnvironmentData;
pub use loader::{AssetLoader, LoadResult};
pub use model::{AlphaMode, Aabb, MaterialData, MeshData, ModelData, NodeData, PrimitiveData, SkinData, TexRef, Toon};
pub use texture::{TexKind, TextureData};
