//! How far the GPU is: a fence, or without one an event query per value.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{BOOL, Interface as _};

use crate::error::{Error, Result};

enum Marks {
    /// `ID3D11Fence` (Windows 10 1703).
    Fence {
        fence: ID3D11Fence,
        context: ID3D11DeviceContext4,
        event: Event,
    },
    Queries {
        /// Each reached once its query is, in order.
        ahead: RefCell<VecDeque<(u64, ID3D11Query)>>,
        spare: RefCell<Vec<ID3D11Query>>,
        reached: Cell<u64>,
    },
}

/// The values the GPU reaches, counting up from 1.
pub(crate) struct Timeline {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    marks: Marks,
    /// The last value signalled, and the last the driver was sent.
    signalled: Cell<u64>,
    flushed: Cell<u64>,
}

impl Timeline {
    pub fn new(device: &ID3D11Device, context: &ID3D11DeviceContext, fast: bool) -> Self {
        let marks = fast.then(|| fence(device, context)).flatten();
        Self {
            device: device.clone(),
            context: context.clone(),
            marks: marks.unwrap_or_else(|| Marks::Queries {
                ahead: RefCell::default(),
                spare: RefCell::default(),
                reached: Cell::new(0),
            }),
            signalled: Cell::new(0),
            flushed: Cell::new(0),
        }
    }

    /// The value reached once all commands so far have run.
    pub fn signal(&self) -> Result<u64> {
        let value = self.signalled.get() + 1;
        match &self.marks {
            Marks::Fence { fence, context, .. } => {
                // SAFETY: a live fence of the context's device; values rise.
                unsafe { context.Signal(fence, value) }.map_err(Error::of("Signal"))?;
            }
            Marks::Queries { ahead, spare, .. } => {
                let query = match spare.borrow_mut().pop() {
                    Some(query) => query,
                    None => query(&self.device, D3D11_QUERY_EVENT)?,
                };
                // SAFETY: a live event query, not in use.
                unsafe { self.context.End(&query) };
                ahead.borrow_mut().push_back((value, query));
            }
        }
        self.signalled.set(value);
        Ok(value)
    }

    /// The last value signalled.
    pub const fn signalled(&self) -> u64 {
        self.signalled.get()
    }

    /// Sends the driver all commands so far.
    pub fn flush(&self) {
        // SAFETY: a live context.
        unsafe { self.context.Flush() };
        self.flushed.set(self.signalled.get());
    }

    /// Presenting sent the driver all commands so far.
    pub fn presented(&self) {
        self.flushed.set(self.signalled.get());
    }

    /// The last value the GPU reached.
    pub fn reached(&self) -> Result<u64> {
        match &self.marks {
            Marks::Fence { fence, .. } => {
                // SAFETY: a plain query.
                let value = unsafe { fence.GetCompletedValue() };
                if value == u64::MAX {
                    return Err(Error::DeviceLost);
                }
                Ok(value)
            }
            Marks::Queries {
                ahead,
                spare,
                reached,
            } => {
                let mut ahead = ahead.borrow_mut();
                while let Some((value, query)) = ahead.front() {
                    if !is_over(&self.context, query)? {
                        break;
                    }
                    reached.set(*value);
                    spare
                        .borrow_mut()
                        .extend(ahead.pop_front().map(|(_, query)| query));
                }
                Ok(reached.get())
            }
        }
    }

    /// Waits up to `timeout` for the GPU to reach `value`: whether it did.
    pub fn wait(&self, value: u64, timeout: Duration) -> Result<bool> {
        if self.reached()? >= value {
            return Ok(true);
        }
        if self.flushed.get() < value {
            self.flush();
        }
        let Marks::Fence { fence, event, .. } = &self.marks else {
            return self.poll(value, timeout);
        };
        // SAFETY: a live fence and event, waited for by this thread alone.
        unsafe { fence.SetEventOnCompletion(value, event.0) }
            .map_err(Error::of("SetEventOnCompletion"))?;
        let from = Instant::now();
        loop {
            let left = timeout.saturating_sub(from.elapsed());
            // `u32::MAX` waits without end.
            let ms = u32::try_from(left.as_millis()).unwrap_or(u32::MAX);
            // SAFETY: the live event.
            let waited = unsafe { WaitForSingleObject(event.0, ms) };
            if self.reached()? >= value {
                return Ok(true);
            }
            // Signalled all the same: by a wait that gave up earlier.
            if waited == WAIT_TIMEOUT {
                return Ok(false);
            }
            if waited != WAIT_OBJECT_0 {
                return Err(Error::Direct3D {
                    what: "WaitForSingleObject",
                    source: windows::core::Error::from_thread(),
                });
            }
        }
    }

    /// Queries have nothing to sleep on.
    fn poll(&self, value: u64, timeout: Duration) -> Result<bool> {
        let from = Instant::now();
        while self.reached()? < value {
            let passed = from.elapsed();
            if passed >= timeout {
                return Ok(false);
            }
            if passed < Duration::from_micros(200) {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        Ok(true)
    }
}

fn fence(device: &ID3D11Device, context: &ID3D11DeviceContext) -> Option<Marks> {
    let device: ID3D11Device5 = device.cast().ok()?;
    let context = context.cast().ok()?;
    let mut fence: Option<ID3D11Fence> = None;
    // SAFETY: a live device, an unnamed event of ours.
    let event = unsafe {
        device
            .CreateFence(0, D3D11_FENCE_FLAG_NONE, &raw mut fence)
            .ok()?;
        Event(CreateEventW(None, false, false, None).ok()?)
    };
    Some(Marks::Fence {
        fence: fence?,
        context,
        event,
    })
}

pub(crate) fn query(device: &ID3D11Device, kind: D3D11_QUERY) -> Result<ID3D11Query> {
    let desc = D3D11_QUERY_DESC {
        Query: kind,
        MiscFlags: 0,
    };
    let mut query = None;
    // SAFETY: a complete description.
    unsafe { device.CreateQuery(&raw const desc, Some(&raw mut query)) }
        .map_err(Error::of("CreateQuery"))?;
    query.ok_or(Error::OutOfMemory)
}

/// Whether the GPU got to the event `query`.
fn is_over(context: &ID3D11DeviceContext, query: &ID3D11Query) -> Result<bool> {
    let mut over = BOOL(0);
    let size = u32::try_from(size_of::<BOOL>()).expect("4 bytes");
    let flags = D3D11_ASYNC_GETDATA_DONOTFLUSH.0.cast_unsigned();
    // SAFETY: an ended event query, whose answer is a `BOOL`. While it is
    // pending the call succeeds, too, and writes nothing.
    unsafe { context.GetData(query, Some((&raw mut over).cast()), size, flags) }
        .map_err(Error::of("GetData"))?;
    Ok(over.as_bool())
}

/// An event handle, closed on drop.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: ours, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}
