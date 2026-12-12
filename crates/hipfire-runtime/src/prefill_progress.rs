// SPDX-License-Identifier: Apache-2.0
// hipfire - see LICENSE and NOTICE in the project root.

//! Live prefill progress: [`report`] after each prefill chunk; the daemon turns
//! it into a `prefill_progress` frame for the requesting client (a progress bar
//! on a long prompt). Same thread-scoped shape as [`crate::load_progress`] and
//! for the same reason: prefill runs synchronously on the thread serving the
//! request, so no sink is threaded through the arch crates. With no sink
//! installed (CLI, eval, tests) [`report`] is a no-op.

/// `(done, total)` prompt tokens of the prefill in flight.
pub type ProgressFn = dyn Fn(u32, u32);

thread_local! {
    static THREAD_SINK: std::cell::RefCell<Option<Box<ProgressFn>>> =
        const { std::cell::RefCell::new(None) };
}

/// Installs a sink for this thread; the previous one comes back on drop.
pub struct ThreadSinkGuard(Option<Option<Box<ProgressFn>>>);

impl ThreadSinkGuard {
    pub fn install(sink: Box<ProgressFn>) -> Self {
        Self(Some(THREAD_SINK.with(|c| c.replace(Some(sink)))))
    }
}

impl Drop for ThreadSinkGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0.take() {
            THREAD_SINK.with(|c| c.replace(prev));
        }
    }
}

/// `done` of `total` prompt tokens are prefilled.
pub fn report(done: usize, total: usize) {
    THREAD_SINK.with(|c| {
        if let Ok(g) = c.try_borrow() {
            if let Some(sink) = g.as_ref() {
                sink(done as u32, total as u32);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn reports_reach_the_installed_sink_only_while_installed() {
        use std::{cell::RefCell, rc::Rc};
        let seen = Rc::new(RefCell::new(Vec::new()));
        let s = seen.clone();
        {
            let _g =
                super::ThreadSinkGuard::install(Box::new(move |d, t| s.borrow_mut().push((d, t))));
            super::report(4096, 8000);
            super::report(8000, 8000);
        }
        super::report(1, 2);
        assert_eq!(*seen.borrow(), vec![(4096, 8000), (8000, 8000)]);
    }
}
