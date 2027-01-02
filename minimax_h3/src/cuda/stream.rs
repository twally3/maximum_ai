//! Bounded read-ahead for large matrices. Read only the requested ranges,
//! leaving the Linux page cache available for small and reused tensors.
use super::{Entry, Weights};
use std::{
    collections::{HashMap, VecDeque},
    fs::{File, OpenOptions},
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, OpenOptionsExt},
    },
    sync::{Arc, mpsc},
    thread,
};

const CHUNK: usize = 16 << 20;
const ALIGN: usize = 4096;
const READERS: usize = 3;
const O_DIRECT: i32 = 0o40000;
const POSIX_FADV_DONTNEED: i32 = 4;
unsafe extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

// Reopen the same inode, even if its original name changed.
fn open_direct(file: &File) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

struct Range {
    file: Arc<File>,
    direct: Option<Arc<File>>,
    offset: u64,
    len: usize,
}
impl Range {
    fn read(&self, buf: &mut [u8]) -> std::ops::Range<usize> {
        if let Some(file) = &self.direct {
            let pad = ALIGN - (buf.as_ptr() as usize % ALIGN);
            let skip = self.offset as usize % ALIGN;
            let len = (self.len + skip).next_multiple_of(ALIGN);
            // The final aligned request may be short at EOF. Filesystems
            // without compatible direct I/O fall back to the open descriptor.
            if let Ok(n) = file.read_at(&mut buf[pad..pad + len], self.offset - skip as u64)
                && n >= self.len + skip
            {
                // The verifier may have populated the file cache. These
                // pages now have a copy in the staging pipeline. Let Linux
                // reclaim them before allocating the CPU overflow cache.
                unsafe {
                    posix_fadvise(
                        file.as_raw_fd(),
                        self.offset as i64,
                        self.len as i64,
                        POSIX_FADV_DONTNEED,
                    );
                }
                return pad + skip..pad + skip + self.len;
            }
        }
        self.file
            .read_exact_at(&mut buf[..self.len], self.offset)
            .unwrap();
        0..self.len
    }
}

struct Slab {
    bytes: Vec<u8>,
    data: std::ops::Range<usize>,
}
struct Lane {
    ready: mpsc::Receiver<Slab>,
    recycle: mpsc::Sender<Vec<u8>>,
}
#[derive(Default)]
pub(super) struct Stream {
    order: VecDeque<(String, usize)>,
    lanes: Vec<Lane>,
    next: usize,
    workers: Vec<thread::JoinHandle<()>>,
}
impl Drop for Stream {
    fn drop(&mut self) {
        // Disconnect both ends before joining, including on early exit.
        self.lanes.clear();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl Stream {
    fn new<'a>(entries: impl Iterator<Item = (String, &'a Entry)>, depth: usize) -> Self {
        let mut stream = Self::default();
        let mut files = HashMap::new();
        let mut jobs: [Vec<_>; READERS] = std::array::from_fn(|_| Vec::new());
        let mut lane = 0;
        for (key, entry) in entries {
            let len = entry.bytes();
            if len < 1 << 20
                || entry.data.get().is_some()
                || entry.packed.get().is_some()
                || entry.host.get().is_some()
            {
                continue;
            }
            let fd = entry.file.as_raw_fd();
            let (file, direct) = files.entry(fd).or_insert_with(|| {
                let file = Arc::new(entry.file.try_clone().unwrap());
                let direct = open_direct(&file).ok().map(Arc::new);
                (file, direct)
            });
            stream.order.push_back((key, len));
            for start in (0..len).step_by(CHUNK) {
                jobs[lane].push(Range {
                    file: file.clone(),
                    direct: direct.clone(),
                    offset: entry.offset + start as u64,
                    len: CHUNK.min(len - start),
                });
                lane = (lane + 1) % READERS;
            }
        }
        for ranges in jobs.into_iter().filter(|r| !r.is_empty()) {
            let (send, ready) = mpsc::channel();
            let (recycle, free) = mpsc::channel();
            for _ in 0..depth.min(ranges.len()) {
                recycle.send(vec![0; CHUNK + 2 * ALIGN]).unwrap();
            }
            stream.workers.push(thread::spawn(move || {
                for range in ranges {
                    let Ok(mut bytes) = free.recv() else { break };
                    let data = range.read(&mut bytes);
                    if send.send(Slab { bytes, data }).is_err() {
                        break;
                    }
                }
            }));
            stream.lanes.push(Lane { ready, recycle });
        }
        stream
    }

    pub(super) fn fill(&mut self, key: &str, words: &mut [u16], fp32: bool) -> bool {
        let Some((expected, len)) = self.order.front() else {
            return false;
        };
        if key != expected {
            return false;
        }
        let stride = if fp32 { 4 } else { 2 };
        assert_eq!(words.len() * stride, *len);
        for dst in words.chunks_mut(CHUNK / stride) {
            let lane = &self.lanes[self.next];
            self.next = (self.next + 1) % self.lanes.len();
            let slab = lane.ready.recv().expect("checkpoint reader failed");
            let data = &slab.bytes[slab.data];
            assert_eq!(data.len(), dst.len() * stride);
            if fp32 {
                for (word, val) in dst.iter_mut().zip(data.as_chunks::<4>().0) {
                    *word = crate::gpu::bf(f32::from_le_bytes(*val));
                }
            } else {
                // The shard header does not guarantee u16 alignment.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        dst.as_mut_ptr().cast(),
                        data.len(),
                    )
                };
            }
            let _ = lane.recycle.send(slab.bytes);
        }
        self.order.pop_front();
        true
    }
}

impl Entry {
    fn bytes(&self) -> usize {
        let elements = self.shape.iter().product::<usize>();
        if self.q8 {
            elements / 32 * 36
        } else if self.f32_storage {
            elements * 4
        } else {
            elements * 2
        }
    }
}

fn blocks(prefix: &str, range: std::ops::Range<usize>) -> impl Iterator<Item = String> {
    range.flat_map(move |i| {
        [
            "attn.to_q",
            "attn.to_k",
            "attn.to_v",
            "attn.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ]
        .map(|op| format!("{prefix}.{i}.{op}.weight"))
    })
}

impl Weights {
    fn read_ahead(&self, keys: impl Iterator<Item = String>, depth: usize) {
        let mut reader = self.reader.borrow_mut();
        *reader = Stream::default();
        *reader = Stream::new(
            keys.filter_map(|key| {
                let entry = self.entries.get(&key)?;
                Some((key, entry))
            }),
            depth,
        );
    }

    pub(crate) fn prefetch(&self, keys: impl Iterator<Item = String>) {
        self.read_ahead(keys, 2);
    }

    pub(crate) fn prefetch_decoder(&self) {
        self.prefetch(blocks("decoder.transformer_blocks", 0..36));
    }

    pub(crate) fn prefetch_transformer(&self, modulation_first: bool) {
        // Start during adapter loading and keep the readers running across
        // the transition from one-shot modulation to the first denoising pass.
        let context = std::iter::once("context_embedder.weight".to_owned())
            .chain(blocks("token_refiner.refiner_blocks", 0..2));
        let modulation = std::iter::once("norm_out.linear.weight".to_owned())
            .chain((0..50).map(|i| format!("transformer_blocks.{i}.adaln_proj.linear.weight")));
        let layers = blocks("transformer_blocks", 0..50);
        if modulation_first {
            self.prefetch_dit(modulation.chain(context).chain(layers));
        } else {
            self.prefetch_dit(context.chain(modulation).chain(layers));
        }
    }

    fn prefetch_dit(&self, keys: impl Iterator<Item = String>) {
        // A single FFN matrix is 165 MiB. Buffer more than a full block on
        // roomy hosts, but keep the original two slabs per lane on small ones.
        let depth = (crate::budget::host_cache() / (16 * READERS * CHUNK)).clamp(2, 16);
        self.read_ahead(keys, depth);
    }

    pub(crate) fn prefetch_missing(&self, range: std::ops::Range<usize>) {
        // Called only for the layers actually evaluated on a residual-cache hit.
        self.prefetch_dit(blocks("transformer_blocks", range));
    }

    pub(crate) fn set_projection_budget(&mut self, device: usize, host: usize, passes: usize) {
        self.cache_bytes.set(device);
        self.host_bytes.set(host);
        // Pinning several GiB has a substantial up-front cost on WSL.
        // Use ordinary RAM for shorter schedules, including Turbo 4.
        if passes < 8 || host <= 6 << 30 {
            return;
        }
        // Predict overflow in the same order as the joint block projections.
        let mut remaining = device;
        let mut spill = 0;
        for key in blocks("transformer_blocks", 0..50) {
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if !entry.q8 || entry.packed.get().is_some() {
                continue;
            }
            let bytes = entry.bytes();
            if let Some(left) = remaining.checked_sub(bytes) {
                remaining = left;
            } else {
                spill += bytes;
            }
        }
        // Keep at least 6 GiB of non-pinned budget. The host cache itself
        // is capped at 12 GiB, so at most 6 GiB can be pinned.
        let bytes = spill.min(host.saturating_sub(6 << 30));
        self.arena = crate::gpu::HostArena::new(bytes);
        if self.arena.is_some() {
            eprintln!(
                "CUDA pinned weight cache {:.2} GiB",
                bytes as f64 / (1u64 << 30) as f64
            );
        }
    }

    pub(crate) fn release_setup(&mut self) {
        // These projections have already been reduced to the text prefix
        // and modulation tables. Release their buffers before sizing the cache.
        for (name, e) in &mut self.entries {
            if name.starts_with("token_refiner.")
                || name.starts_with("context_embedder.")
                || name.starts_with("norm_out.linear.")
                || name.contains(".adaln_proj.")
            {
                e.data.take();
                e.packed.take();
            }
        }
        self.deltas
            .retain(|k, _| k.starts_with("transformer_blocks.") && !k.contains(".adaln_proj."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::OnceCell, io::Write, rc::Rc};

    #[test]
    fn transformer_read_order_skips_cached_and_omitted_blocks() {
        let dir = crate::test_dir::TestDir::new();
        let path = dir.0.join("weights");
        let keys = [
            "context_embedder.weight",
            "token_refiner.refiner_blocks.1.ff.net.2.weight",
            "norm_out.linear.weight",
            "transformer_blocks.0.adaln_proj.linear.weight",
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.1.attn.to_k.weight",
            "transformer_blocks.48.ff.net.0.proj.weight",
            "transformer_blocks.49.ff.net.2.weight",
        ];
        let bytes = 1 << 20;
        let fields = keys
            .iter()
            .enumerate()
            .rev()
            .map(|(i, key)| {
                format!(
                    r#""{key}":{{"dtype":"BF16","shape":[512,1024],"data_offsets":[{},{}]}}"#,
                    i * bytes,
                    (i + 1) * bytes
                )
            })
            .collect::<Vec<_>>();
        let header = format!("{{{}}}", fields.join(","));
        let mut f = File::create(&path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        for i in 0..keys.len() {
            f.write_all(&vec![i as u8; bytes]).unwrap();
        }
        drop(f);
        let w = Weights::open(&[path]);
        let consume = |i: usize| {
            let mut data = vec![0; bytes / 2];
            assert!(w.reader.borrow_mut().fill(keys[i], &mut data, false));
            assert!(data.iter().all(|&v| v == u16::from_ne_bytes([i as u8; 2])));
            data
        };
        w.prefetch_transformer(false);
        for i in 0..keys.len() {
            let data = consume(i);
            if i == 6 {
                w.entries[keys[i]]
                    .host
                    .set(crate::gpu::HostProjection::new(data.len(), None, |dst| {
                        dst.copy_from_slice(&data)
                    }))
                    .unwrap();
            }
        }
        assert!(w.reader.borrow().order.is_empty());
        w.prefetch_transformer(true);
        for i in [2, 3, 0, 1, 4, 5, 7] {
            consume(i);
        }
        assert!(w.reader.borrow().order.is_empty());
        // A residual-cache hit bypasses layers 1..48. The remaining
        // matrices must be eligible for streaming again on the next pass.
        w.prefetch_missing(48..50);
        consume(7);
        assert!(w.reader.borrow().order.is_empty());
        w.prefetch_missing(1..48);
        consume(5);
        assert!(w.reader.borrow().order.is_empty());
    }

    fn check_range(direct: impl FnOnce(&File) -> Option<File>, expect_direct: bool) {
        let dir = crate::test_dir::TestDir::new();
        let path = dir.0.join("range");
        let bytes: Vec<u8> = (0..ALIGN + 37).map(|i| i as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = File::open(path).unwrap();
        let range = Range {
            direct: direct(&file).map(Arc::new),
            file: Arc::new(file),
            offset: 37,
            len: ALIGN,
        };
        let mut buf = vec![0; ALIGN * 3];
        let data = range.read(&mut buf);
        // A direct read includes alignment padding and the unaligned prefix.
        // A buffered retry always starts at byte zero.
        assert_eq!(data.start != 0, expect_direct, "unexpected I/O path");
        assert_eq!(buf[data], bytes[37..]);
    }

    #[test]
    fn buffered_read_handles_missing_or_short_direct_io() {
        check_range(|_| None, false);
        let dir = crate::test_dir::TestDir::new();
        let empty = dir.0.join("empty");
        std::fs::write(&empty, []).unwrap();
        check_range(|_| Some(File::open(empty).unwrap()), false);
    }

    #[test]
    #[ignore = "requires O_DIRECT support in the temporary directory"]
    fn direct_io_reads_unaligned_range_through_eof() {
        check_range(
            |file| Some(open_direct(file).expect("O_DIRECT unavailable")),
            true,
        );
    }

    #[test]
    fn unaligned_ranges_and_short_final_read() {
        let dir = crate::test_dir::TestDir::new();
        let path = dir.0.join("stream");
        let len = CHUNK + 8192;
        let mut f = File::create(&path).unwrap();
        f.write_all(&[0; 37]).unwrap();
        for j in 0..len / 4096 {
            f.write_all(&[j as u8; 4096]).unwrap();
        }
        drop(f);
        let entry = Entry {
            file: Rc::new(File::open(path).unwrap()),
            offset: 37,
            shape: vec![len / 2],
            q8: false,
            f32_storage: false,
            packed: OnceCell::new(),
            data: OnceCell::new(),
            host: OnceCell::new(),
        };
        let mut stream = Stream::new((0..8).map(|i| (i.to_string(), &entry)), 2);
        let mut dst = vec![0u16; len / 2];
        assert!(!stream.fill("unknown", &mut dst, false));
        for i in 0..4 {
            assert!(stream.fill(&i.to_string(), &mut dst, false));
            for (j, chunk) in dst.as_chunks::<2048>().0.iter().enumerate() {
                assert!(chunk.iter().all(|&x| x == u16::from_ne_bytes([j as u8; 2])));
            }
        }
        // Dropping a partially consumed queue must not strand any reader.
    }
}
