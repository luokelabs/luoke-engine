//! 第一次要用时才读的一样东西：只读一次；同时来要的几条请求等同一次读；读坏了不留下什么，下一条再读。
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

pub struct Later<T> {
    held: Mutex<Option<T>>,
    /// 读好了没有：不等正在读的那一次就能问
    ready: AtomicBool,
}

impl<T: Clone> Later<T> {
    /// 已经有了的。
    pub fn now(value: T) -> Later<T> {
        Later { held: Mutex::new(Some(value)), ready: AtomicBool::new(true) }
    }

    /// 还没读的。
    pub fn unread() -> Later<T> {
        Later { held: Mutex::new(None), ready: AtomicBool::new(false) }
    }

    /// 读好了没有。正在读时是 `false`。
    pub fn ready(&self) -> bool {
        self.ready.load(Ordering::SeqCst)
    }

    /// 有就给；没有就调 `load` 读，读好了留着。读的当中来要的在这里等，等到的是同一份。
    /// `load` 失败时把错交给这一条请求，什么也不留：下一条来要时再读一次。
    pub fn get<E>(&self, load: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        // 上一次读时崩了的线程留下的锁照常用：里面要么是读好的，要么是空的
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(value) = held.as_ref() {
            return Ok(value.clone());
        }
        let value = load()?;
        *held = Some(value.clone());
        self.ready.store(true, Ordering::SeqCst);
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    use super::*;

    #[test]
    fn what_is_there_already_is_not_read() {
        let later = Later::now(7);
        assert!(later.ready());
        assert_eq!(later.get(|| Err::<i32, &str>("read")), Ok(7));
    }

    #[test]
    fn requests_that_come_together_wait_for_one_read() {
        let later = Arc::new(Later::<usize>::unread());
        let reads = Arc::new(AtomicUsize::new(0));
        let together = Arc::new(Barrier::new(8));
        assert!(!later.ready());
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (later, reads, together) = (later.clone(), reads.clone(), together.clone());
                std::thread::spawn(move || {
                    together.wait();
                    later.get(|| {
                        std::thread::sleep(Duration::from_millis(50));
                        Ok::<usize, String>(reads.fetch_add(1, Ordering::SeqCst) + 40)
                    })
                })
            })
            .collect();
        for thread in threads {
            assert_eq!(thread.join().unwrap(), Ok(40));
        }
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert!(later.ready());
    }

    #[test]
    fn a_read_that_fails_leaves_nothing_and_the_next_request_reads_again() {
        let later = Later::<u8>::unread();
        assert_eq!(later.get(|| Err::<u8, &str>("no such file")), Err("no such file"));
        assert!(!later.ready());
        assert_eq!(later.get(|| Ok::<u8, &str>(3)), Ok(3));
        assert!(later.ready());
        // 读好以后不再读
        assert_eq!(later.get(|| Err::<u8, &str>("read twice")), Ok(3));
    }

    #[test]
    fn a_read_that_panics_does_not_block_the_next() {
        let later = Arc::new(Later::<u8>::unread());
        let broken = later.clone();
        let panicked = std::thread::spawn(move || broken.get(|| -> Result<u8, &str> { panic!("the read broke") }));
        assert!(panicked.join().is_err());
        assert!(!later.ready());
        assert_eq!(later.get(|| Ok::<u8, &str>(9)), Ok(9));
    }
}
