// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Lets other work have the GPU in the middle of a generation.
//!
//! A step takes up to twenty seconds, so pausing between steps is not enough. Every
//! model attends once or more per block, so attention is where it is offered.

use crate::{DiffusionError, DiffusionResult};
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

type Hook = Box<dyn Fn() -> DiffusionResult<()>>;

/// How much work to have between two pauses. Emptying the GPU's queue costs the time
/// to fill it again: at every attention, SDXL lost a third of its speed to that.
const APART: Duration = Duration::from_millis(200);

/// Offers to a pause, offers since the last, and when that ended.
type Pace = (u32, u32, Option<Instant>);

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    static PACE: Cell<Pace> = const { Cell::new((1, 0, None)) };
}

/// The next number of offers to a pause, when `every` took `took`.
fn adapt(every: u32, took: Duration) -> u32 {
    let wanted = f64::from(every) * APART.as_secs_f64() / took.as_secs_f64().max(1e-3);
    // Grow slowly: one cheap stretch must not let a whole expensive step queue up.
    (wanted as u32).clamp(1, every * 2).min(64)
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
    PACE.set((1, 0, None));
    Installed(())
}

pub(crate) fn offer(gpu: &hipfire_rdna::Gpu) -> DiffusionResult<()> {
    HOOK.with(|slot| {
        let slot = slot.borrow();
        let Some(hook) = &*slot else {
            return Ok(());
        };
        let (every, seen, since) = PACE.get();
        if seen + 1 < every {
            PACE.set((every, seen + 1, since));
            return Ok(());
        }
        // Without this the host queues whole steps ahead and a pause comes late.
        gpu.hip
            .device_synchronize()
            .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
        let every = since.map_or(1, |since| adapt(every, since.elapsed()));
        hook()?;
        PACE.set((every, 0, Some(Instant::now())));
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pauses_settle_at_the_wanted_distance() {
        let settle = |each: u64| {
            (0..20).fold(1, |every, _| {
                adapt(every, Duration::from_millis(each) * every)
            })
        };
        assert_eq!(settle(400), 1);
        assert_eq!(settle(50), 4);
        assert_eq!(settle(1), 64);
        assert_eq!(adapt(64, Duration::from_secs(10)), 1);
    }
}
