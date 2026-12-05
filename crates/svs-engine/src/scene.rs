//! `SceneInfo` from a store.
//!
//! R5: `svs_store::scene_info` is WP-R2's and still `todo!()`; the engine needs one now, so
//! it builds it here from `meta()` and `rupture()` (as svs-render's test fixture does).

use svs_core::SceneInfo;
use svs_store::SceneStore;

/// The session's view of a store.
pub fn scene_info(store: &dyn SceneStore) -> SceneInfo {
    // WP-MG2: one builder (svs-store's), which also stacks multi-grid stores.
    svs_store::scene_info(store)
}
