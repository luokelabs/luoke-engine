//! 提示词超过上下文上限时，丢最老的几轮对话（契约 §4，`docs/optimizations/context-trimming.md`）。
//!
//! 怎么丢在 mlx-rt-chat（`mlx_rt_chat::trim::fit`）：开头的系统消息都留着，最后一轮留着，从最老的一轮起整轮丢，
//! 丢掉的 token 数按块取整（一块是上限的四分之一），切口稳，前缀缓存才接得上。这里只定这条请求的上限是多少。
use serde_json::Value;

/// 这条请求的上限；0 是不限。`server` 是启动时定的，`request` 是请求里的 `max_context_tokens`。
///
/// 请求只能往小里改：启动时定了上限就取两个里小的，请求给 0 等于没给。不是不小于 0 的整数是 `Err`。
pub fn limit(request: Option<&Value>, server: usize) -> Result<usize, ()> {
    let value = match request {
        None | Some(Value::Null) => return Ok(server),
        Some(Value::Number(n)) => n.as_f64().filter(|v| *v >= 0.0 && v.fract() == 0.0 && *v < 1e15).ok_or(())? as usize,
        Some(_) => return Err(()),
    };
    Ok(match (value, server) {
        (0, _) => server,
        (_, 0) => value,
        _ => value.min(server),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_request_only_lowers_the_limit() {
        assert_eq!(limit(None, 400), Ok(400));
        assert_eq!(limit(Some(&json!(null)), 400), Ok(400));
        assert_eq!(limit(Some(&json!(0)), 400), Ok(400));
        assert_eq!(limit(Some(&json!(100000)), 400), Ok(400));
        assert_eq!(limit(Some(&json!(300)), 400), Ok(300));
        assert_eq!(limit(Some(&json!(300)), 0), Ok(300));
        assert_eq!(limit(Some(&json!(0)), 0), Ok(0));
        for bad in [json!(-5), json!(true), json!("2048"), json!(12.5)] {
            assert_eq!(limit(Some(&bad), 400), Err(()));
        }
    }
}
