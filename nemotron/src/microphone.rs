use crate::Result;
use std::{
    cell::UnsafeCell,
    ffi::{CStr, c_void},
    io::{self, Write},
    ptr,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
type Queue = *mut c_void;
#[repr(C)]
struct Format {
    rate: f64,
    id: u32,
    flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels: u32,
    bits: u32,
    reserved: u32,
}
#[repr(C)]
struct QueueBuffer {
    capacity: u32,
    data: *mut c_void,
    size: u32,
    user: *mut c_void,
    packet_capacity: u32,
    packets: *mut c_void,
    packet_count: u32,
}
#[repr(C)]
struct Address {
    selector: u32,
    scope: u32,
    element: u32,
}
#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioQueueNewInput(
        format: *const Format,
        callback: unsafe extern "C" fn(
            *mut c_void,
            Queue,
            *mut QueueBuffer,
            *const c_void,
            u32,
            *const c_void,
        ),
        user: *mut c_void,
        runloop: *const c_void,
        mode: *const c_void,
        flags: u32,
        queue: *mut Queue,
    ) -> i32;
    fn AudioQueueAllocateBuffer(q: Queue, size: u32, buffer: *mut *mut QueueBuffer) -> i32;
    fn AudioQueueEnqueueBuffer(
        q: Queue,
        buffer: *mut QueueBuffer,
        packets: u32,
        desc: *const c_void,
    ) -> i32;
    fn AudioQueueStart(q: Queue, time: *const c_void) -> i32;
    fn AudioQueueStop(q: Queue, immediate: u8) -> i32;
    fn AudioQueueDispose(q: Queue, immediate: u8) -> i32;
    fn AudioQueueSetProperty(q: Queue, property: u32, data: *const c_void, size: u32) -> i32;
}
#[link(name = "CoreAudio", kind = "framework")]
unsafe extern "C" {
    fn AudioObjectGetPropertyDataSize(
        id: u32,
        address: *const Address,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
    ) -> i32;
    fn AudioObjectGetPropertyData(
        id: u32,
        address: *const Address,
        qualifier_size: u32,
        qualifier: *const c_void,
        size: *mut u32,
        data: *mut c_void,
    ) -> i32;
}
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(object: *const c_void);
    fn CFStringGetCString(s: *const c_void, buffer: *mut i8, size: isize, encoding: u32) -> u8;
}
const fn fourcc(b: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*b)
}
fn check(code: i32, action: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CoreAudio {action} failed (OSStatus {code})").into())
    }
}
fn property(id: u32, selector: u32) -> Result<*const c_void> {
    let address = Address {
        selector,
        scope: fourcc(b"glob"),
        element: 0,
    };
    let mut out = ptr::null();
    let mut size = std::mem::size_of_val(&out) as u32;
    check(
        unsafe {
            AudioObjectGetPropertyData(
                id,
                &address,
                0,
                ptr::null(),
                &mut size,
                &mut out as *mut _ as *mut c_void,
            )
        },
        "read device property",
    )?;
    Ok(out)
}
pub fn devices() -> Result<Vec<(u32, String)>> {
    let address = Address {
        selector: fourcc(b"dev#"),
        scope: fourcc(b"glob"),
        element: 0,
    };
    let mut size = 0;
    check(
        unsafe { AudioObjectGetPropertyDataSize(1, &address, 0, ptr::null(), &mut size) },
        "list device size",
    )?;
    let mut ids = vec![0u32; size as usize / 4];
    check(
        unsafe {
            AudioObjectGetPropertyData(
                1,
                &address,
                0,
                ptr::null(),
                &mut size,
                ids.as_mut_ptr() as *mut c_void,
            )
        },
        "list devices",
    )?;
    let mut out = Vec::new();
    for id in ids {
        let streams = Address {
            selector: fourcc(b"stm#"),
            scope: fourcc(b"inpt"),
            element: 0,
        };
        let mut size = 0;
        if unsafe { AudioObjectGetPropertyDataSize(id, &streams, 0, ptr::null(), &mut size) } != 0
            || size == 0
        {
            continue;
        }
        let name = property(id, fourcc(b"lnam"))?;
        let mut chars = [0i8; 1024];
        let ok = unsafe {
            CFStringGetCString(name, chars.as_mut_ptr(), chars.len() as isize, 0x08000100)
        };
        unsafe { CFRelease(name) };
        let name = if ok != 0 {
            unsafe { CStr::from_ptr(chars.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("Audio device {id}")
        };
        out.push((id, name));
    }
    Ok(out)
}
struct Ring {
    samples: Box<[UnsafeCell<f32>]>,
    read: AtomicUsize,
    write: AtomicUsize,
    overflow: AtomicBool,
    running: AtomicBool,
}
unsafe impl Sync for Ring {}
impl Ring {
    const CAPACITY: usize = 16000 * 60;
}
unsafe extern "C" fn capture(
    user: *mut c_void,
    q: Queue,
    buffer: *mut QueueBuffer,
    _time: *const c_void,
    _packets: u32,
    _desc: *const c_void,
) {
    let ring = unsafe { &*(user as *const Ring) };
    let buffer_ref = unsafe { &*buffer };
    let count = buffer_ref.size as usize / 4;
    let write = ring.write.load(Ordering::Relaxed);
    let read = ring.read.load(Ordering::Acquire);
    if count > Ring::CAPACITY - (write - read) {
        ring.overflow.store(true, Ordering::Release);
    } else {
        let input = unsafe { std::slice::from_raw_parts(buffer_ref.data as *const f32, count) };
        for (i, sample) in input.iter().enumerate() {
            unsafe {
                ring.samples[(write + i) % Ring::CAPACITY]
                    .get()
                    .write(*sample)
            }
        }
        ring.write.store(write + count, Ordering::Release);
    }
    if ring.running.load(Ordering::Acquire) {
        unsafe { AudioQueueEnqueueBuffer(q, buffer, 0, ptr::null()) };
    }
}
pub struct Microphone {
    queue: Queue,
    ring: Box<Ring>,
}
impl Microphone {
    pub fn open(device: Option<usize>) -> Result<Self> {
        let mut ring = Box::new(Ring {
            samples: (0..Ring::CAPACITY).map(|_| UnsafeCell::new(0.)).collect(),
            read: AtomicUsize::new(0),
            write: AtomicUsize::new(0),
            overflow: AtomicBool::new(false),
            running: AtomicBool::new(true),
        });
        let format = Format {
            rate: 16000.,
            id: fourcc(b"lpcm"),
            flags: 1 | 8,
            bytes_per_packet: 4,
            frames_per_packet: 1,
            bytes_per_frame: 4,
            channels: 1,
            bits: 32,
            reserved: 0,
        };
        let mut queue = ptr::null_mut();
        check(
            unsafe {
                AudioQueueNewInput(
                    &format,
                    capture,
                    (&mut *ring) as *mut Ring as *mut c_void,
                    ptr::null(),
                    ptr::null(),
                    0,
                    &mut queue,
                )
            },
            "create input queue",
        )?;
        let mic = Self { queue, ring };
        if let Some(index) = device {
            let devices = devices()?;
            let (id, name) = devices
                .get(index)
                .ok_or("Input device index is out of range; use --list-devices")?;
            let uid = property(*id, fourcc(b"uid "))?;
            let code = unsafe {
                AudioQueueSetProperty(
                    queue,
                    fourcc(b"aqcd"),
                    &uid as *const _ as *const c_void,
                    std::mem::size_of_val(&uid) as u32,
                )
            };
            unsafe { CFRelease(uid) };
            check(code, "select input device")?;
            eprintln!("Input: {name}");
        }
        for _ in 0..4 {
            let mut buffer = ptr::null_mut();
            check(
                unsafe { AudioQueueAllocateBuffer(queue, 256 * 4, &mut buffer) },
                "allocate capture buffer",
            )?;
            check(
                unsafe { AudioQueueEnqueueBuffer(queue, buffer, 0, ptr::null()) },
                "enqueue capture buffer",
            )?;
        }
        check(
            unsafe { AudioQueueStart(queue, ptr::null()) },
            "start microphone (check macOS microphone permission)",
        )?;
        Ok(mic)
    }
    pub fn drain(&self) -> Result<Vec<f32>> {
        if self.ring.overflow.load(Ordering::Acquire) {
            return Err("Microphone backlog exceeded 60 seconds".into());
        }
        let read = self.ring.read.load(Ordering::Relaxed);
        let write = self.ring.write.load(Ordering::Acquire);
        let mut out = Vec::with_capacity(write - read);
        for i in read..write {
            out.push(unsafe { self.ring.samples[i % Ring::CAPACITY].get().read() });
        }
        self.ring.read.store(write, Ordering::Release);
        Ok(out)
    }
    pub fn stop(&self) -> Result<()> {
        self.ring.running.store(false, Ordering::Release);
        check(unsafe { AudioQueueStop(self.queue, 1) }, "stop microphone")
    }
}
impl Drop for Microphone {
    fn drop(&mut self) {
        self.ring.running.store(false, Ordering::Release);
        unsafe { AudioQueueDispose(self.queue, 1) };
    }
}

static RUNNING: AtomicBool = AtomicBool::new(true);
unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}
extern "C" fn interrupt(_: i32) {
    RUNNING.store(false, Ordering::Relaxed);
}
pub(crate) fn listen(
    mut stream: crate::Stream<'_>,
    device: Option<usize>,
    seconds: Option<f64>,
) -> Result<()> {
    RUNNING.store(true, Ordering::Relaxed);
    unsafe { signal(2, interrupt) };
    let mic = Microphone::open(device)?;
    let start = std::time::Instant::now();
    let mut out = io::stdout().lock();
    let mut captured = 0;
    eprintln!("Listening at 16 kHz mono. Press Ctrl-C to stop.");
    while RUNNING.load(Ordering::Relaxed)
        && seconds.is_none_or(|s| start.elapsed().as_secs_f64() < s)
    {
        let samples = mic.drain()?;
        captured += samples.len();
        if samples.is_empty() {
            std::thread::sleep(std::time::Duration::from_millis(20));
            continue;
        }
        let text = stream.feed_text(&samples)?;
        if !text.is_empty() {
            out.write_all(text.as_bytes())?;
            out.flush()?;
        }
    }
    mic.stop()?;
    let tail = mic.drain()?;
    captured += tail.len();
    out.write_all(stream.feed_text(&tail)?.as_bytes())?;
    writeln!(out, "{}", stream.finish_text()?)?;
    eprintln!("Captured {:.2}s of audio", captured as f64 / 16000.);
    Ok(())
}
