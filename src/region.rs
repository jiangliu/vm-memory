//! Module containing abstracts for dealing with contiguous regions of guest memory

pub use vm_memory_new::region::{
    GuestMemoryRegion,
    GuestRegionCollectionError,
    GuestRegionCollection,
    GuestMemoryRegionBytes,
};
