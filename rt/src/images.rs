//! 对话里的图片（契约 §4「图片」）：读文件头、各个上限、占位展开。
//!
//! 解码、缩放、视觉编码器都是 mlx-rt 的（模型的 `ImageReader`、`ImageEncoder`）；这里只有不碰像素的部分。
use std::sync::{Condvar, Mutex};

/// 一条请求最多几张图
pub const MAX_IMAGES: usize = 64;
/// 文件头里写的像素最多这么多
pub const MAX_PIXELS: usize = 64_000_000;
/// 同时在读图（解码、缩放）的请求最多几条
pub const READERS: usize = 2;

/// `--max-image-tokens`、`--max-request-image-tokens`：一张图至少 16 个，整条请求的不小于一张图的。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub image: usize,
    pub request: usize,
}

impl Limits {
    pub fn new(image: usize, request: usize) -> Limits {
        let image = image.max(16);
        Limits { image, request: request.max(image) }
    }
}

/// SHA-256（FIPS 180-4）。
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    filled: usize,
    bytes: u64,
}

const ROUNDS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Sha256 {
        Sha256 {
            state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            block: [0; 64],
            filled: 0,
            bytes: 0,
        }
    }
}

impl Sha256 {
    fn compress(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(choose).wrapping_add(ROUNDS[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (into, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *into = into.wrapping_add(value);
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.bytes += data.len() as u64;
        if self.filled > 0 {
            let take = (64 - self.filled).min(data.len());
            self.block[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled < 64 {
                return;
            }
            Self::compress(&mut self.state, &self.block);
            self.filled = 0;
        }
        let mut blocks = data.chunks_exact(64);
        for block in blocks.by_ref() {
            Self::compress(&mut self.state, block);
        }
        let rest = blocks.remainder();
        self.block[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.bytes.wrapping_mul(8);
        let mut tail = vec![0x80u8];
        tail.resize(1 + (119 - self.filled) % 64, 0);
        tail.extend_from_slice(&bits.to_be_bytes());
        self.update(&tail);
        let mut out = [0u8; 32];
        for (bytes, word) in out.chunks_exact_mut(4).zip(self.state) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::default();
    hash.update(data);
    hash.finish()
}

/// 前缀缓存里这张图的名字：图片内容的 SHA-256 加上缩放以后的形状。
pub fn media_hash(content: &[u8; 32], height: usize, width: usize) -> [u8; 16] {
    let mut hash = Sha256::default();
    hash.update(content);
    hash.update(&(height as u64).to_le_bytes());
    hash.update(&(width as u64).to_le_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&hash.finish()[..16]);
    out
}

/// 文件头里写的宽高。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Head {
    pub width: usize,
    pub height: usize,
}

/// 只读文件头：是不是完整的 PNG、JPEG（看开头的字节），头里写的宽高。不收的是 `None`：
/// 别的格式、截断的（PNG 不以 IEND 块结束；JPEG 的 FFD9 后面有 0 和空白以外的东西）、读不到宽高、
/// 像素超过 [`MAX_PIXELS`] 的。
pub fn probe(file: &[u8]) -> Option<Head> {
    let be16 = |at: usize| file.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
    let head = if file.starts_with(b"\x89PNG\r\n\x1a\n") {
        if !file.ends_with(&[0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82])
            || file.get(12..16)? != b"IHDR"
        {
            return None;
        }
        let be32 = |at: usize| file.get(at..at + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize);
        Head { width: be32(16)?, height: be32(20)? }
    } else if file.starts_with(&[0xff, 0xd8]) {
        let end = file.iter().rposition(|byte| ![0x00, 0x0a, 0x0d, 0x20].contains(byte))? + 1;
        if !file[..end].ends_with(&[0xff, 0xd9]) {
            return None;
        }
        // 一段一段跳到写宽高的那一段（SOF）
        let mut at = 2;
        loop {
            if *file.get(at)? != 0xff {
                return None;
            }
            let marker = *file.get(at + 1)?;
            match marker {
                0xff => at += 1,
                0x01 | 0xd0..=0xd8 => at += 2,
                0xc0..=0xcf if ![0xc4, 0xc8, 0xcc].contains(&marker) => {
                    break Head { height: be16(at + 5)?, width: be16(at + 7)? };
                }
                0xd9 | 0xda => return None,
                _ => at += 2 + be16(at + 2)?.max(2),
            }
        }
    } else {
        return None;
    };
    (head.width > 0 && head.height > 0 && head.width <= MAX_PIXELS / head.height).then_some(head)
}

/// 同时最多 `limit` 个在里面，别的排着。
pub struct Turns {
    free: Mutex<usize>,
    freed: Condvar,
}

pub struct Turn<'a>(&'a Turns);

impl Turns {
    pub fn new(limit: usize) -> Turns {
        Turns { free: Mutex::new(limit), freed: Condvar::new() }
    }

    pub fn wait(&self) -> Turn<'_> {
        let mut free = self.free.lock().unwrap();
        while *free == 0 {
            free = self.freed.wait(free).unwrap();
        }
        *free -= 1;
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap() += 1;
        self.0.freed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 一百万个 a，分成不齐的几段喂
        let mut hash = Sha256::default();
        let million = vec![b'a'; 1_000_000];
        let mut rest = &million[..];
        for size in [1, 63, 64, 65, 127, 1000].iter().cycle() {
            let take = (*size).min(rest.len());
            hash.update(&rest[..take]);
            rest = &rest[take..];
            if rest.is_empty() {
                break;
            }
        }
        assert_eq!(hex(&hash.finish()), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    #[test]
    fn the_media_hash_follows_the_content_and_the_shape() {
        let (a, b) = (sha256(b"a"), sha256(b"b"));
        assert_eq!(media_hash(&a, 64, 96), media_hash(&a, 64, 96));
        assert_ne!(media_hash(&a, 64, 96), media_hash(&b, 64, 96));
        assert_ne!(media_hash(&a, 64, 96), media_hash(&a, 96, 64));
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut file = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
        file.extend(width.to_be_bytes());
        file.extend(height.to_be_bytes());
        file.extend([8, 2, 0, 0, 0, 1, 2, 3, 4]);
        file.extend([0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xae, 0x42, 0x60, 0x82]);
        file
    }

    fn jpeg(width: u16, height: u16) -> Vec<u8> {
        let mut file = vec![0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xdb, 0, 3, 0, 0xff, 0xff, 0xc2, 0, 8, 8];
        file.extend(height.to_be_bytes());
        file.extend(width.to_be_bytes());
        file.extend([3, 0xff, 0xda, 0, 2, 5, 5, 0xff, 0xd9]);
        file
    }

    #[test]
    fn the_head_gives_the_size_of_whole_png_and_jpeg_files() {
        assert_eq!(probe(&png(640, 480)), Some(Head { width: 640, height: 480 }));
        assert_eq!(probe(&jpeg(1024, 768)), Some(Head { width: 1024, height: 768 }));
        // JPEG 的结束记号后面可以有 0 和空白
        let mut padded = jpeg(32, 32);
        padded.extend([0, b'\n', b' ', b'\r']);
        assert_eq!(probe(&padded), Some(Head { width: 32, height: 32 }));
    }

    #[test]
    fn other_formats_cut_files_and_huge_sizes_are_refused() {
        for other in [&b"GIF89a\x01\0\x01\0"[..], b"RIFF\0\0\0\0WEBPVP8 ", b"II*\0", b"", b"\xff", b"<svg/>"] {
            assert_eq!(probe(other), None);
        }
        let whole = png(64, 64);
        assert_eq!(probe(&whole[..whole.len() - 1]), None);
        assert_eq!(probe(&whole[..20]), None);
        let whole = jpeg(64, 64);
        assert_eq!(probe(&whole[..whole.len() - 2]), None);
        // 结束记号后面接着别的东西（实况照片后面的视频）
        let mut live = whole.clone();
        live.extend(b"\0\0\0\x18ftypmp42");
        assert_eq!(probe(&live), None);
        // 没有写宽高的那一段
        assert_eq!(probe(&[0xff, 0xd8, 0xff, 0xda, 0, 2, 0xff, 0xd9]), None);
        assert_eq!(probe(&png(0, 64)), None);
        assert_eq!(probe(&png(8000, 8000)), Some(Head { width: 8000, height: 8000 }));
        assert_eq!(probe(&png(8001, 8000)), None);
        assert_eq!(probe(&png(u32::MAX, u32::MAX)), None);
        assert_eq!(probe(&jpeg(65535, 65535)), None);
    }

    #[test]
    fn the_limits_have_floors() {
        assert_eq!(Limits::new(1280, 8192), Limits { image: 1280, request: 8192 });
        assert_eq!(Limits::new(4, 8), Limits { image: 16, request: 16 });
        assert_eq!(Limits::new(4096, 1000), Limits { image: 4096, request: 4096 });
    }

    #[test]
    fn at_most_so_many_take_a_turn_at_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let turns = Arc::new(Turns::new(2));
        let (inside, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (turns, inside, most) = (turns.clone(), inside.clone(), most.clone());
                std::thread::spawn(move || {
                    let _turn = turns.wait();
                    most.fetch_max(inside.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    inside.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert!(most.load(Ordering::SeqCst) <= 2);
    }
}
