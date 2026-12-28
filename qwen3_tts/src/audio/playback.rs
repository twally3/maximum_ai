//! A single AudioToolbox queue plays consecutive mono PCM chunks without
//! launching a player or reopening the audio device at each boundary.
use super::{Audio, Format, Result, c_void, fourcc, invalid, status};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};

type Queue = *mut c_void;

// Only the first three fields of the system-owned AudioQueueBuffer are used.
#[repr(C)]
struct QueueBuffer {
    capacity: u32,
    data: *mut c_void,
    size: u32,
}

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioQueueNewOutput(
        format: *const Format,
        callback: extern "C" fn(*mut c_void, Queue, *mut QueueBuffer),
        user: *mut c_void,
        run_loop: *const c_void,
        mode: *const c_void,
        flags: u32,
        queue: *mut Queue,
    ) -> i32;
    fn AudioQueueAllocateBuffer(queue: Queue, size: u32, buffer: *mut *mut QueueBuffer) -> i32;
    fn AudioQueueEnqueueBuffer(
        queue: Queue,
        buffer: *mut QueueBuffer,
        count: u32,
        descriptions: *const c_void,
    ) -> i32;
    fn AudioQueueStart(queue: Queue, start: *const c_void) -> i32;
    fn AudioQueueStop(queue: Queue, immediate: u8) -> i32;
    fn AudioQueueGetProperty(queue: Queue, id: u32, data: *mut c_void, size: *mut u32) -> i32;
    fn AudioQueueDispose(queue: Queue, immediate: u8) -> i32;
}

/// One utterance. Dropping the player cancels queued audio on errors.
pub struct Playback {
    queue: Queue,
    rate: u32,
    samples: usize,
}

impl Playback {
    pub fn new(rate: u32) -> Result<Self> {
        // The producer enqueues new chunks synchronously. The queue owns
        // their storage until disposal and never calls back into Rust state.
        extern "C" fn completed(_: *mut c_void, _: Queue, _: *mut QueueBuffer) {}
        if rate == 0 {
            return Err(invalid("playback requires a positive sample rate"));
        }
        let mut queue = null_mut();
        let format = Format::pcm(rate as f64, 1);
        status(
            unsafe {
                AudioQueueNewOutput(
                    &format,
                    completed,
                    null_mut(),
                    null(),
                    null(),
                    0,
                    &mut queue,
                )
            },
            "create playback queue",
        )?;
        Ok(Self {
            queue,
            rate,
            samples: 0,
        })
    }

    pub fn enqueue(&mut self, audio: &Audio) -> Result<()> {
        if audio.sample_rate != self.rate || audio.samples.is_empty() {
            return Err(invalid("invalid playback chunk"));
        }
        let bytes = u32::try_from(std::mem::size_of_val(audio.samples.as_slice()))?;
        let mut buffer = null_mut();
        // AudioQueueAllocateBuffer returns at least 'bytes' writable bytes.
        // The copy finishes before ownership passes to the playback thread.
        unsafe {
            status(
                AudioQueueAllocateBuffer(self.queue, bytes, &mut buffer),
                "allocate playback buffer",
            )?;
            std::ptr::copy_nonoverlapping(
                audio.samples.as_ptr().cast::<u8>(),
                (*buffer).data.cast(),
                bytes as usize,
            );
            (*buffer).size = bytes;
            status(
                AudioQueueEnqueueBuffer(self.queue, buffer, 0, null()),
                "enqueue audio",
            )?;
            if self.samples == 0 {
                status(AudioQueueStart(self.queue, null()), "start playback")?;
            }
        }
        self.samples += audio.samples.len();
        Ok(())
    }

    /// Drain before returning the terminal to the next dictation.
    pub fn finish(self) -> Result<()> {
        if self.samples == 0 {
            return Ok(());
        }
        // Start is asynchronous. On a one-chunk reply the device can still
        // report stopped here, so wait for it to start before requesting a drain.
        self.wait_running(true, Duration::from_secs(5))?;
        status(unsafe { AudioQueueStop(self.queue, 0) }, "drain playback")?;
        let timeout = Duration::from_secs_f64(self.samples as f64 / self.rate as f64 + 5.);
        self.wait_running(false, timeout)
    }

    fn wait_running(&self, expected: bool, timeout: Duration) -> Result<()> {
        let start = Instant::now();
        loop {
            let mut running = 0u32;
            let mut size = size_of::<u32>() as u32;
            status(
                unsafe {
                    AudioQueueGetProperty(
                        self.queue,
                        fourcc(b"aqrn"),
                        (&mut running as *mut u32).cast(),
                        &mut size,
                    )
                },
                "check playback",
            )?;
            if (running != 0) == expected {
                return Ok(());
            }
            if start.elapsed() >= timeout {
                return Err(invalid("audio playback timed out"));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        unsafe { AudioQueueDispose(self.queue, 1) };
    }
}
