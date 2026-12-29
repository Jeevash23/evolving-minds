//! Evolving Minds engine. See docs/MODEL.md for the science and
//! docs/DESIGN.md for why the code is shaped the way it is.

// Constants such as pi are written out by hand. Swapping one for the
// standard library's could change the last bit, and with it old results.
#![allow(clippy::approx_constant)]

pub mod battery;
pub mod bench;
pub mod body;
pub mod brain;
pub mod config;
pub mod detmath;
pub mod evolve;
pub mod fleet;
pub mod sweep;
pub mod key;
pub mod probe;
pub mod probe2;
pub mod runner;
pub mod session;
pub mod store;
pub mod world;

pub use config::{Config, ENGINE_VERSION};
pub use evolve::Run;
pub use world::World;
