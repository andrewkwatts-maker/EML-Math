//! C-compatible API for the EML Sheffer operator library.
//!
//! Build as a static or shared library:
//!   cargo build --release -p eml_c_api
//!
//! Outputs (in target/release/):
//!   libeml_math.a       — static library (link with -leml_math)
//!   libeml_math.so      — shared library (Linux/macOS)
//!   eml_math.dll        — dynamic library (Windows)
//!
//! Include eml_math.h in your C/C++ project.

mod batch;
mod operator;
mod geometry;
mod guard;
mod octonion;
mod scalar;

pub use batch::*;
pub use operator::*;
pub use geometry::*;
pub use guard::MAX_C_BATCH;
pub use octonion::*;
pub use scalar::*;

use guard::{xv_safe, y_safe};
