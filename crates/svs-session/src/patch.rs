//! Serde helper for "absent = unchanged, null = reset to default" patch fields.
//!
//! §12.2's patches (`DisplayPatch` etc.) change "only the given fields", but several
//! `DisplayState` fields are `Option` where `None` means "the store default". A patch field
//! of type `Option<Option<T>>` with this helper distinguishes the two: a missing key is
//! `None` (unchanged), `null` is `Some(None)` (back to the default), a value is
//! `Some(Some(v))`. Use with `#[serde(default, skip_serializing_if = "Option::is_none",
//! with = "crate::patch::double_option")]`.

/// `Option<Option<T>>` (de)serialisation for patch fields.
pub mod double_option {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serialises `Some(None)` as `null` and `Some(Some(v))` as `v` (`None` is skipped by
    /// `skip_serializing_if`).
    pub(crate) fn serialize<T: Serialize, S: Serializer>(
        value: &Option<Option<T>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(inner) => inner.serialize(serializer),
            None => serializer.serialize_none(),
        }
    }

    /// A present key deserialises to `Some(..)`, `null` included.
    pub(crate) fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Option<T>>, D::Error> {
        Option::<T>::deserialize(deserializer).map(Some)
    }
}
