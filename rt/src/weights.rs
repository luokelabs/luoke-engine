//! 权重文件（safetensors）的头：加载前核布局（契约 §3），`inspect` 列各个数组。只读头，不读数组。
//!
//! 核布局的是 mlx-rt（`safetensors_dir_layout`）：文件里除了头说到的那些字节没有别的。这里只把它的结论写成契约里的话。
use std::path::Path;

use mlx_rt::{LayoutError, LayoutFault};

/// 一个数组在文件里的样子。
pub use mlx_rt::SafetensorsEntry as Entry;

/// 核不过的原因，契约里的写法。
fn message(error: &LayoutError) -> String {
    let name = error.path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
    let why = match &error.fault {
        LayoutFault::NoFiles => return format!("{} 下没有 .safetensors 文件", error.path.display()),
        LayoutFault::Unreadable => format!("{name} 读不了"),
        LayoutFault::NoLength => format!("{name} 不到 8 字节"),
        LayoutFault::HeaderLength(length) => format!("{name} 的头长 {length} 超出了文件"),
        LayoutFault::NotJson => format!("{name} 的头不是 JSON"),
        LayoutFault::Offsets(key) => format!("{name} 里 {key} 的 data_offsets 不对"),
        LayoutFault::Gap { array, bytes } => format!("{name} 里 {array} 前面空着 {bytes} 字节"),
        LayoutFault::Overlap(array) => format!("{name} 里 {array} 和前一个数组重叠"),
        LayoutFault::Trailing(bytes) => format!("{name} 末尾多出 {bytes} 字节（头里没有说到）"),
        LayoutFault::Truncated(bytes) => format!("{name} 比头里说的短 {bytes} 字节"),
    };
    format!("权重文件不对：{why}")
}

/// 加载一个模型目录之前：它的每个 `.safetensors` 都得正好是头和头里说到的数组，一个都没有也不行。
/// 返回各个文件的数组（后面的文件盖前面的同名项，和加载时一样）。
pub fn check_dir(dir: &Path) -> Result<Vec<Entry>, String> {
    mlx_rt::safetensors_dir_layout(dir).map_err(|error| message(&error))
}

/// 目录里各个 `.safetensors` 一共多少字节。软链接量的是它指着的文件，和加载时读的是同一个；量不出来的当 0。
pub fn total_bytes(dir: &Path) -> u64 {
    mlx_rt::safetensors_dir_bytes(dir)
}

#[cfg(test)]
pub mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    /// 测试用的临时目录，放掉就删。
    pub struct Scratch(pub PathBuf);

    impl Scratch {
        pub fn new(label: &str) -> Scratch {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let dir = std::env::temp_dir().join(format!("luoke-rt-{label}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        /// 手写一个文件：头 + `payload` 个字节的数据，外加 `extra`。
        pub fn write(
            &self,
            name: &str,
            header: &str,
            payload: usize,
            extra: &[u8],
            header_length: Option<u64>,
        ) -> PathBuf {
            let mut data = header_length.unwrap_or(header.len() as u64).to_le_bytes().to_vec();
            data.extend_from_slice(header.as_bytes());
            data.extend(std::iter::repeat_n(0u8, payload));
            data.extend_from_slice(extra);
            let path = self.0.join(name);
            fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub const TWO: &str = r#"{"__metadata__":{"format":"mlx"},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;

    /// 目录里只有这一个文件时，核出来的话。
    fn said(name: &str, header: &str, payload: usize, extra: &[u8], header_length: Option<u64>) -> String {
        let dir = Scratch::new("weights-said");
        dir.write(name, header, payload, extra, header_length);
        check_dir(&dir.0).expect_err(name)
    }

    #[test]
    fn a_directory_of_good_files_passes() {
        let dir = Scratch::new("weights-ok");
        dir.write("model.safetensors", TWO, 16, b"", None);
        let entries = check_dir(&dir.0).unwrap();
        assert_eq!(
            entries.iter().map(|e| (e.name.as_str(), e.begin, e.end)).collect::<Vec<_>>(),
            [("a", 0, 8), ("b", 8, 16)]
        );
        assert_eq!(total_bytes(&dir.0), 8 + TWO.len() as u64 + 16);
    }

    /// 核不过的话是契约里的写法：前缀、文件名（不带目录）、哪儿不对。
    #[test]
    fn what_is_wrong_is_said_as_the_contract_writes_it() {
        let one =
            |begin: u64, end: u64| format!(r#"{{"a":{{"dtype":"F32","shape":[2],"data_offsets":[{begin},{end}]}}}}"#);
        let two = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let cases = [
            (said("m.safetensors", TWO, 16, b"x", None), "权重文件不对：m.safetensors 末尾多出 1 字节（头里没有说到）"),
            (said("m.safetensors", TWO, 12, b"", None), "权重文件不对：m.safetensors 比头里说的短 4 字节"),
            (said("m.safetensors", &one(4, 12), 12, b"", None), "权重文件不对：m.safetensors 里 a 前面空着 4 字节"),
            (said("m.safetensors", two, 12, b"", None), "权重文件不对：m.safetensors 里 b 和前一个数组重叠"),
            (said("m.safetensors", &one(8, 0), 8, b"", None), "权重文件不对：m.safetensors 里 a 的 data_offsets 不对"),
            (said("m.safetensors", "not json", 0, b"", None), "权重文件不对：m.safetensors 的头不是 JSON"),
            (
                said("m.safetensors", TWO, 16, b"", Some(1 << 40)),
                "权重文件不对：m.safetensors 的头长 1099511627776 超出了文件",
            ),
        ];
        for (got, expected) in cases {
            assert_eq!(got, expected);
        }
        let dir = Scratch::new("weights-short");
        fs::write(dir.0.join("m.safetensors"), b"1234").unwrap();
        assert_eq!(check_dir(&dir.0).unwrap_err(), "权重文件不对：m.safetensors 不到 8 字节");
        fs::remove_file(dir.0.join("m.safetensors")).unwrap();
        fs::create_dir(dir.0.join("m.safetensors")).unwrap();
        assert_eq!(check_dir(&dir.0).unwrap_err(), "权重文件不对：m.safetensors 读不了");
        let empty = Scratch::new("weights-empty");
        assert_eq!(check_dir(&empty.0).unwrap_err(), format!("{} 下没有 .safetensors 文件", empty.0.display()));
    }
}
