//! `luoke-engine selftest`：在 GPU 上算一个小矩阵乘法，核对结果。嵌着的着色器库用不了时这里会失败。
use mlx_rt::{metal, Array, Worker};

const WANT: [f32; 4] = [19.0, 22.0, 43.0, 50.0];

/// 算一遍：对不对，和要打印的那一行。
pub fn check() -> (bool, String) {
    let product = Worker::spawn("selftest").and_then(|worker| {
        worker.run(|| {
            let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
            let b = Array::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2])?;
            a.matmul(&b)?.to_vec_f32()
        })
    });
    let device = metal::device_info().map_or_else(|_| "unknown".to_string(), |info| info.name);
    match product {
        Ok(got) => (got == WANT, format!("device={device} matmul={got:?}")),
        Err(e) => (false, format!("device={device} matmul failed: {e}")),
    }
}

pub fn run(args: &[String]) -> Result<(), (u8, String)> {
    if !args.is_empty() {
        return Err((2, "Usage: luoke-engine selftest".into()));
    }
    let (ok, detail) = check();
    println!("{detail}");
    if ok {
        Ok(())
    } else {
        Err((1, "the self-test failed".into()))
    }
}
