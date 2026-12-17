// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Lets other work have the GPU in the middle of a generation.
//!
//! A step takes up to twenty seconds, so pausing between steps is not enough. Every
//! model attends once or more per block, so attention is where it is offered.

use crate::{DiffusionError, DiffusionResult};
use std::cell::RefCell;

type Hook = Box<dyn Fn() -> DiffusionResult<()>>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Removes the hook when dropped.
#[must_use]
pub struct Installed(());

impl Drop for Installed {
    fn drop(&mut self) {
        HOOK.with(|slot| slot.borrow_mut().take());
    }
}

/// Call `hook` often, with the GPU idle, while this thread generates. It may block for
/// as long as it likes; an error ends the generation.
pub fn install(hook: impl Fn() -> DiffusionResult<()> + 'static) -> Installed {
    HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    Installed(())
}

pub(crate) fn offer(gpu: &hipfire_rdna::Gpu) -> DiffusionResult<()> {
    HOOK.with(|slot| match &*slot.borrow() {
        None => Ok(()),
        Some(hook) => {
            // Without this the host queues whole steps ahead and a pause comes late.
            gpu.hip
                .device_synchronize()
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            hook()
        }
    })
}
