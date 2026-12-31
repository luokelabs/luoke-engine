//! 清单里的模型的短名：`qwen4-3bit` 这样的，命令行和接口里都能当模型的名字用（契约 §3）。
//!
//! 只有清单里的模型有短名，写死在这里，不照目录名现编：现编的换一批模型就可能指到另一个上去。模型目录里真有一个叫这个名字的
//! 模型时，指的是那一个，不当短名。
use std::path::Path;

/// 短名、模型目录里的名字
pub const SHORT: &[(&str, &str)] =
    &[("qwen4-3bit", "Qwen4-35B-A3B-oQ3e-mtp"), ("qwen4-4bit", "Qwen4-35B-A3B-oQ4e-mtp")];

/// 这个模型的短名
pub fn short(id: &str) -> Option<&'static str> {
    SHORT.iter().find(|(_, full)| *full == id).map(|(short, _)| *short)
}

/// 短名指的模型；不是短名的是 None
pub fn named(short: &str) -> Option<&'static str> {
    SHORT.iter().find(|(name, _)| *name == short).map(|(_, full)| *full)
}

/// 请求里写的名字指的是模型目录里的哪一个：短名换成全名，别的原样。
pub fn resolve(model_dir: &Path, name: &str) -> String {
    match named(name) {
        Some(full) if !model_dir.join(name).join("config.json").is_file() => full.to_string(),
        _ => name.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_name_means_its_model_unless_a_model_is_really_called_that() {
        let dir = std::env::temp_dir().join(format!("luoke-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(resolve(&dir, "qwen4-3bit"), "Qwen4-35B-A3B-oQ3e-mtp");
        assert_eq!(resolve(&dir, "qwen4-4bit"), "Qwen4-35B-A3B-oQ4e-mtp");
        // 全名、别的名字、大小写不同的都原样
        for plain in ["Qwen4-35B-A3B-oQ3e-mtp", "my-model", "QWEN4-3BIT", ""] {
            assert_eq!(resolve(&dir, plain), plain);
        }
        // 目录里真有一个叫 qwen4-3bit 的模型：指它
        std::fs::create_dir_all(dir.join("qwen4-3bit")).unwrap();
        assert_eq!(resolve(&dir, "qwen4-3bit"), "Qwen4-35B-A3B-oQ3e-mtp", "没有 config.json 的目录不是模型");
        std::fs::write(dir.join("qwen4-3bit/config.json"), "{}").unwrap();
        assert_eq!(resolve(&dir, "qwen4-3bit"), "qwen4-3bit");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((short("Qwen4-35B-A3B-oQ4e-mtp"), short("x")), (Some("qwen4-4bit"), None));
        assert_eq!((named("qwen4-3bit"), named("x")), (Some("Qwen4-35B-A3B-oQ3e-mtp"), None));
    }

    /// 短名不重、不和全名撞，只用小写字母、数字和连字符
    #[test]
    fn short_names_are_distinct_and_plain() {
        for (i, (name, full)) in SHORT.iter().enumerate() {
            assert!(name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'), "{name}");
            assert!(SHORT.iter().all(|(_, other)| other != name));
            assert!(SHORT[..i].iter().all(|(a, b)| a != name && b != full));
        }
    }
}
