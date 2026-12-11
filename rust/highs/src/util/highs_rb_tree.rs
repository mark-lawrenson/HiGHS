//! Port of `highs/util/HighsRbTree.h`.

// Placeholder declared by mip-core so that its types compile; util owns this
// file and replaces it with the real RbTreeLinks and RbTree.
#[derive(Clone, Copy, Debug, Default)]
pub struct RbTreeLinks<T> {
    pub child: [T; 2],
    pub parent_and_color: T,
}
