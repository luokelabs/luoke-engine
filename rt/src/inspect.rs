//! `luoke-engine inspect <模型目录>`：列出一个模型目录里的权重：量化办法、各种类型有多少、每一项的类型和形状。
//! 只读文件头，不读数组、不碰 GPU；权重文件的布局不对在这里同样报（契约 §3）。最前面一行写引擎用不用得了它、为什么。
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use serde_json::Value;

use crate::weights;

/// safetensors 头里的类型写成 MLX 的叫法；不认识的原样。
fn dtype(name: &str) -> &str {
    match name {
        "BOOL" => "bool",
        "U8" => "uint8",
        "U16" => "uint16",
        "U32" => "uint32",
        "U64" => "uint64",
        "I8" => "int8",
        "I16" => "int16",
        "I32" => "int32",
        "I64" => "int64",
        "F16" => "float16",
        "BF16" => "bfloat16",
        "F32" => "float32",
        "F64" => "float64",
        other => other,
    }
}

/// `config.json` 里的量化办法那一行。
fn quantization(config: &Value) -> String {
    let Some(table) = config.get("quantization").and_then(Value::as_object) else { return "quantization: none".into() };
    let (Some(bits), Some(group)) =
        (table.get("bits").and_then(Value::as_u64), table.get("group_size").and_then(Value::as_u64))
    else {
        return "quantization: none".into();
    };
    let mode = table.get("mode").and_then(Value::as_str).unwrap_or("affine");
    let layers = table.values().filter(|value| value.is_object()).count();
    format!("quantization: {bits} bits, groups of {group}, {mode}; {layers} layers set on their own")
}

pub fn report(dir: &Path) -> Result<String, String> {
    let path = dir.join("config.json");
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let config: Value = serde_json::from_str(&text).map_err(|e| format!("config.json is not valid: {e}"))?;
    let entries = weights::check_dir(dir)?;
    let mut by_type: BTreeMap<&str, usize> = BTreeMap::new();
    for entry in &entries {
        *by_type.entry(dtype(&entry.dtype)).or_default() += 1;
    }
    let counts: Vec<String> = by_type.iter().map(|(kind, count)| format!("{kind} {count}")).collect();
    let mut lines = vec![quantization(&config), format!("{} weights: {}", entries.len(), counts.join(", "))];
    lines.extend(entries.iter().map(|entry| format!("{}\t{}\t{:?}", entry.name, dtype(&entry.dtype), entry.shape)));
    Ok(lines.join("\n"))
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    let [dir] = args else { return Err((2, "Usage: luoke-engine inspect <model directory>".into())) };
    let report = report(Path::new(dir)).map_err(|e| (1, e))?;
    // 引擎用不用得了这个目录（`src/found.rs`，和认本机别处的模型用的是同一个办法）：写在最前面一行
    #[cfg(feature = "tray")]
    let report = match crate::found::check(Path::new(dir)) {
        Ok(kind) => format!("usable: {}\n{report}", kind.name()),
        Err(why) => format!("not usable: {why}\n{report}"),
    };
    // 输出接到 `head` 这类只读开头的程序上时，写不进去不算错
    let _ = writeln!(std::io::stdout(), "{report}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::tests::{Scratch, TWO};

    #[test]
    fn the_report_lists_quantization_types_and_every_array() {
        let dir = Scratch::new("inspect");
        fs::write(
            dir.0.join("config.json"),
            r#"{"quantization":{"group_size":64,"bits":4,"model.embed":{"bits":8,"group_size":32}}}"#,
        )
        .unwrap();
        dir.write("model.safetensors", TWO, 16, b"", None);
        let more = r#"{"w":{"dtype":"U32","shape":[2,1],"data_offsets":[0,8]}}"#;
        dir.write("more.safetensors", more, 8, b"", None);
        assert_eq!(
            report(&dir.0).unwrap(),
            "quantization: 4 bits, groups of 64, affine; 1 layers set on their own\n3 weights: float32 2, uint32 1\na\tfloat32\t[2]\nb\tfloat32\t[2]\nw\tuint32\t[2, 1]"
        );
        fs::write(dir.0.join("config.json"), "{}").unwrap();
        assert!(report(&dir.0).unwrap().starts_with("quantization: none\n"));
        // 布局不对的文件在这里同样报
        dir.write("tail.safetensors", TWO, 16, b"x", None);
        assert_eq!(report(&dir.0).unwrap_err(), "权重文件不对：tail.safetensors 末尾多出 1 字节（头里没有说到）");
    }
}
