//! Port of `highs/util/HighsHashTree.h`.

// Placeholder declared by mip-core so that its types compile; util owns this
// file and replaces it with the real HighsHashTree.
#[derive(Clone, Debug)]
pub struct HighsHashTree<K, V = ()>(std::marker::PhantomData<(K, V)>);

impl<K, V> Default for HighsHashTree<K, V> {
    fn default() -> Self {
        HighsHashTree(std::marker::PhantomData)
    }
}
