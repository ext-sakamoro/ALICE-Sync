/*
    ALICE-Sync
    Copyright (C) 2026 Moroya Sakamoto

    License: LicenseRef-Proprietary (see LICENSE-Proprietary)
*/

// Justified pedantic suppression for SIMD/fixed-point/networking code:
// - inline_always: SIMD hot paths, fixed-point arithmetic, hash mixing
// - cast_*: intentional type narrowing in network serialization and SIMD
// - similar_names: dx/dy/dz, pos_x/pos_y/pos_z standard in spatial code
// - too_many_lines: complex SIMD batching with multiple code paths
// - module_name_repetitions: bridge module types mirror crate names
#![allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::module_name_repetitions,
    clippy::too_many_lines
)]

//! # ALICE-Sync
//!
//! P2P synchronization via event diffing, not data transfer.
//!
//! > "Don't send data. Send the delta."
//!
//! ## Quick Start
//!
//! ```rust
//! use alice_identity::artifact::Revocation;
//! use alice_identity::device_cert::DeviceCert;
//! use alice_identity::did::Did;
//! use alice_sign::{KeyPair, PublicKey};
//! use alice_sync::authorship::{Author, TrustPolicy};
//! use alice_sync::{Event, EventKind, Node, NodeId};
//! use std::collections::BTreeMap;
//!
//! // each node's events are signed by its device key, certified by its owner's master key
//! fn author(seed: u8, name: &str) -> (Author, PublicKey) {
//!     let master = KeyPair::from_seed(&[seed; 32]);
//!     let device = KeyPair::from_seed(&[seed + 100; 32]);
//!     let did = Did::parse(&format!("did:alice:{name}")).unwrap();
//!     let cert = DeviceCert::issue(&master, &did, *device.public().as_bytes(), [0; 32], 0, u64::MAX)
//!         .unwrap();
//!     (Author::new(device, cert).unwrap(), master.public())
//! }
//!
//! // node_b accepts the events of the subject whose master key it knows
//! struct Trust(PublicKey);
//! impl TrustPolicy for Trust {
//!     fn master_of(&self, subject: &Did) -> Option<PublicKey> {
//!         (subject.to_string() == "did:alice:a").then_some(self.0)
//!     }
//!     fn revocation(&self) -> Revocation<'_> {
//!         Revocation::NoListAvailable
//!     }
//!     fn now(&self) -> u64 {
//!         1
//!     }
//! }
//!
//! let (a, master_a) = author(1, "a");
//! let (b, _) = author(2, "b");
//! let mut node_a = Node::with_author(NodeId(1), a);
//! let mut node_b = Node::with_author(NodeId(2), b);
//!
//! node_a.emit(Event::new(EventKind::Spawn { entity: 1, kind: 0, pos: [0, 0, 0] })).unwrap();
//! node_a.emit(Event::new(EventKind::Motion { entity: 1, delta: [100, 0, 0] })).unwrap();
//!
//! // the events travel with the author's signed checkpoint; node_b applies them once it verifies it
//! let batch = node_a.signed_events_since(&BTreeMap::new()).unwrap();
//! assert_eq!(node_b.receive(&batch, &Trust(master_a)).unwrap(), 2);
//!
//! assert_eq!(node_a.world_hash(), node_b.world_hash());
//! ```
//!
//! ## Modules
//!
//! ### Core
//!
//! | Module | Description |
//! |--------|-------------|
//! | [`arena`] | Generational arena allocator with O(1) insert/remove |
//! | [`event`] | Event types, `SoA` event storage, bitcode serialization |
//! | [`fixed_point`] | Q16.16 fixed-point arithmetic, SIMD `Vec3Simd` |
//! | [`node`] | P2P node with causal event ordering |
//! | [`protocol`] | Handshake / Sync / Ack / `HashCheck` wire protocol |
//! | [`world`] | `AoS` entity world with O(1) incremental hashing |
//! | [`world_soa`] | `SoA` world with Demon Mode batch processing + 8-wide SIMD |
//! | [`input_sync`] | Lockstep and Rollback input synchronization sessions |
//!
//! ### Async P2P Infrastructure (`async` feature)
//!
//! | Module | Description |
//! |--------|-------------|
//! | [`reliability`] | UDP reliability: ACK, retransmit, RTT, fragmentation |
//! | [`transport`] | `SyncTransport` trait + UDP/TCP/Channel implementations |
//! | [`crdt`] | `LwwRegister`, `GCounter`, `PnCounter`, `OrSet`, `LwwMap` |
//! | [`channel`] | Topic-based pub/sub with filtering |
//! | [`discovery`] | mDNS LAN auto-discovery + manual peer registration |
//! | [`session`] | Async session driver (builder, tick loop, multi-mode) |
//!
//! ### Feature-Gated Bridges
//!
//! | Module | Feature | Description |
//! |--------|---------|-------------|
//! | `physics_bridge` | `physics` | ALICE-Physics deterministic simulation bridge |
//! | `telemetry` | `telemetry` | ALICE-DB time-series sync metrics |
//! | `cache_bridge` | `cache` | Markov oracle entity prefetching via ALICE-Cache |
//! | `auth_bridge` | `auth` | Ed25519 ZKP peer authentication via ALICE-Auth |
//! | `codec_bridge` | `codec` | Wavelet + rANS event stream compression via ALICE-Codec |
//! | `analytics_bridge` | `analytics` | DDSketch/HLL/CMS probabilistic telemetry via ALICE-Analytics |
//! | `cloud_bridge` | `cloud` | Star-topology multi-device spatial sync hub |
//!
//! ## Cargo Features
//!
//! | Feature | Default | Description |
//! |---------|---------|-------------|
//! | `std` | Yes | Standard library support |
//! | `async` | No | Tokio async runtime integration |
//! | `simd` | No | Explicit SIMD acceleration hints |
//! | `python` | No | `PyO3` + `NumPy` zero-copy bindings |
//! | `physics` | No | ALICE-Physics bridge (`InputFrame` ↔ `FrameInput`, rollback) |
//! | `telemetry` | No | ALICE-DB time-series sync telemetry |
//! | `cache` | No | Markov-oracle entity prefetching via ALICE-Cache |
//! | `auth` | No | Ed25519 ZKP peer authentication via ALICE-Auth |
//! | `codec` | No | Wavelet + rANS event compression via ALICE-Codec |
//! | `analytics` | No | Probabilistic sketch telemetry via ALICE-Analytics |
//! | `cloud` | No | Cloud-side multi-device spatial synchronization |
//! | `all-bridges` | No | Enable all integration bridges at once |
//!
//! ## Optimization History
//!
//! - **v0.6 "Demon Mode"**: Sort-based batching, coalescing, auto-SIMD detection
//! - **v0.5 "Zen Mode"**: Complete `SoA` world, vertical 8-wide SIMD, 7x memory reduction
//! - **v0.4 "Ultra Mode"**: Branchless hashing, `SoA` event storage
//! - **v0.3 "God Mode"**: XOR rolling hash, Vec direct indexing, Copy entities
//! - **v0.2**: Fixed-point determinism, arena allocation, bitcode serialization
//! - **v0.1**: Core event system, basic world state

#[cfg(feature = "analytics")]
pub mod analytics_bridge;
pub mod anonymous_relay;
pub mod anonymous_relay_client;
pub mod anonymous_relay_wire;
pub mod arena;
#[cfg(feature = "auth")]
pub mod auth_bridge;
pub mod authorship;
#[cfg(feature = "cache")]
pub mod cache_bridge;
#[cfg(feature = "cloud")]
pub mod cloud_bridge;
#[cfg(feature = "codec")]
pub mod codec_bridge;
pub mod converge;
pub mod crdt;
#[cfg(feature = "crdt-db")]
pub mod crdt_store;
pub mod determinism;
pub mod event;
#[cfg(feature = "ffi")]
pub mod ffi;
pub mod fixed_point;
pub mod input_sync;
mod keyed;
pub mod match_sync;
pub mod node;
pub mod persist;
#[cfg(feature = "physics")]
pub mod physics_bridge;
pub mod protocol;
#[cfg(feature = "python")]
mod python;
pub mod relay;
pub mod relay_gate;
pub mod relay_revocations_body;
pub mod relay_wire;
pub mod semantics;
// Async P2P infrastructure (transport, discovery, pub/sub, CRDT, session)
#[cfg(feature = "async")]
pub mod channel;
#[cfg(feature = "async")]
mod clock;
#[cfg(feature = "async")]
pub mod discovery;
#[cfg(feature = "async")]
pub mod reliability;
#[cfg(feature = "async")]
pub mod session;
#[cfg(feature = "async")]
pub mod transport;
// The transport over authenticated, encrypted channels between certified devices
#[cfg(feature = "secure-transport")]
pub mod secure_transport;

#[cfg(feature = "telemetry")]
pub mod telemetry;
pub mod world;
pub mod world_soa;

pub use arena::{Arena, Handle};
pub use determinism::{DeterminismChecker, Divergence, StateSnapshot};
pub use event::{
    CustomData, DespawnData, Event, EventId, EventKind, EventMeta, EventStream, EventType,
    InputData, MotionData, PropertyData, SeqNum, SoAStats, SpawnData, TickData,
};
pub use fixed_point::{Fixed, Vec3Fixed, Vec3Simd};
pub use input_sync::{
    InputBuffer, InputFix, InputFrame, LockstepSession, RollbackAction, RollbackSession, SyncResult,
};
pub use node::{Node, NodeId, NodeState};
#[cfg(feature = "physics")]
pub use physics_bridge::{
    physics_checksum_to_world_hash, physics_input_to_sync, sync_input_to_physics,
    sync_inputs_to_physics, world_hash_to_physics_checksum, PhysicsRollbackSession,
};
pub use protocol::{Message, Protocol};
pub use semantics::{
    PREVIOUS_SYNC_SEMANTICS_IDS, PREVIOUS_SYNC_STATE_SEMANTICS_IDS, SYNC_SEMANTICS_ID,
    SYNC_SEMANTICS_PINS, SYNC_STATE_SEMANTICS_ID,
};
pub use world::{Entity, EntityProps, World, WorldHash, WorldState, MAX_PROPS};
pub use world_soa::{Slot, WorldSoA, WorldStorage};

// Async P2P infrastructure re-exports
#[cfg(feature = "async")]
pub use channel::{PubSub, TopicMessage};
#[cfg(feature = "async")]
pub use crdt::{CrdtMergeable, GCounter, LwwMap, LwwRegister, OrSet, PnCounter};
#[cfg(feature = "async")]
pub use discovery::{Discovery, DiscoverySource, MetadataError, PeerEvent, PeerInfo};
#[cfg(feature = "async")]
pub use reliability::{ReassemblyBuffer, ReliableEndpoint, Tokens};
#[cfg(feature = "async")]
pub use session::{
    EventEntry, SessionBuilder, SessionConfig, SessionEvent, SessionState, SessionStats,
    SnapshotData, SyncMode, SyncSession,
};
#[cfg(feature = "async")]
pub use transport::{
    ChannelTransport, Envelope, SyncTransport, TcpTransport, TransportError, UdpOptions,
    UdpTransport,
};

/// ALICE-Sync version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Result type for ALICE-Sync operations
pub type Result<T> = std::result::Result<T, SyncError>;

/// Error types for ALICE-Sync
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncError {
    CausalityViolation {
        expected: u64,
        got: u64,
    },
    StateDivergence {
        local: WorldHash,
        remote: WorldHash,
    },
    UnknownNode(NodeId),
    /// An event no stream stamped (sequence number 0, see [`Event::is_stamped`]): it cannot be told
    /// apart from another unstamped event
    Unstamped,
    /// Signed events (or this node's author) refused, see [`authorship`]
    Authorship(authorship::AuthorshipError),
    /// A Spawn of a new entity into a world that already holds [`world::MAX_LIVE_ENTITIES`]
    TooManyEntities {
        /// The limit
        limit: usize,
    },
    NetworkError(String),
    SerializationError(String),
}

impl std::fmt::Display for SyncError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CausalityViolation { expected, got } => {
                write!(f, "Causality violation: expected seq {expected}, got {got}")
            }
            Self::StateDivergence { local, remote } => {
                write!(
                    f,
                    "State divergence: local {:016x} != remote {:016x}",
                    local.0, remote.0
                )
            }
            Self::UnknownNode(id) => write!(f, "Unknown node: {id:?}"),
            Self::Authorship(e) => write!(f, "Authorship: {e}"),
            Self::Unstamped => write!(
                f,
                "Unstamped event: only events a stream stamped (emit) are taken, not Event::new"
            ),
            Self::TooManyEntities { limit } => {
                write!(f, "Too many entities: the world holds at most {limit}")
            }
            Self::NetworkError(msg) => write!(f, "Network error: {msg}"),
            Self::SerializationError(msg) => write!(f, "Serialization error: {msg}"),
        }
    }
}

impl std::error::Error for SyncError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deterministic_sync() {
        let mut node_a = Node::with_author(NodeId(1), authorship::testing::author(1));
        let mut node_b = Node::with_author(NodeId(2), authorship::testing::author(2));

        node_a
            .emit(Event::new(EventKind::Spawn {
                entity: 1,
                kind: 0,
                pos: [0, 0, 0],
            }))
            .unwrap();
        node_a
            .emit(Event::new(EventKind::Motion {
                entity: 1,
                delta: [1000, 0, 0],
            }))
            .unwrap();

        let batch = node_a
            .signed_events_since(&std::collections::BTreeMap::new())
            .unwrap();
        node_b
            .receive(&batch, &authorship::testing::trusting(&[1]))
            .unwrap();

        assert_eq!(node_a.world_hash(), node_b.world_hash());
        let moved = node_b.world().get_entity(1).unwrap().position;
        assert_ne!(
            moved,
            crate::fixed_point::Vec3Fixed::from_i16_array([0, 0, 0])
        );
    }

    #[test]
    fn test_bandwidth_efficiency() {
        let motion = Event::new(EventKind::Motion {
            entity: 42,
            delta: [100, 200, 300],
        });

        let compact = motion.to_compact_bytes();
        println!("Motion event (bitcode): {} bytes", compact.len());
        assert!(compact.len() < 40);
    }

    #[test]
    fn test_entity_is_copy() {
        let entity = Entity {
            id: 1,
            kind: 0,
            position: Vec3Fixed::ZERO,
            properties: EntityProps::EMPTY,
        };

        // Entity is Copy - this compiles
        let copy = entity;
        assert_eq!(copy.id, entity.id);
    }

    #[test]
    fn test_simd_position_update() {
        let mut pos = Vec3Fixed::from_f32(1.0, 2.0, 3.0);
        let delta = Vec3Simd::new(Fixed::ONE.0, Fixed::ONE.0, Fixed::ONE.0);

        delta.add_to_vec3(&mut pos);

        assert!((pos.x.to_f32() - 2.0).abs() < 0.01);
        assert!((pos.y.to_f32() - 3.0).abs() < 0.01);
        assert!((pos.z.to_f32() - 4.0).abs() < 0.01);
    }
}
