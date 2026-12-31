use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;

use anyhow::{Context, Result};

/// eventfd that ends a [`crate::WaylandApp::wait`] from another thread or a signal handler.
#[derive(Clone, Debug)]
pub struct Waker(Arc<OwnedFd>);

impl Waker {
    pub fn new() -> Result<Self> {
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error()).context("create eventfd");
        }
        Ok(Self(Arc::new(unsafe { OwnedFd::from_raw_fd(fd) })))
    }

    pub fn fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    pub fn wake(&self) {
        wake_fd(self.fd());
    }

    pub(crate) fn clear(&self) {
        let mut count = 0u64;
        unsafe { libc::read(self.fd(), (&raw mut count).cast(), 8) };
    }
}

/// Async signal safe version of [`Waker::wake`].
pub fn wake_fd(fd: RawFd) {
    let one = 1u64;
    unsafe { libc::write(fd, (&raw const one).cast(), 8) };
}
