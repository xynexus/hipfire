//! Does a client disconnect drop a pending (non-streamed) handler future under
//! `axum::serve`? The blocking chat path and the rate limiter both assume so.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::AsyncWriteExt;

struct Flag(Arc<AtomicBool>);
impl Drop for Flag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn disconnect_drops_a_pending_handler() {
    let dropped = Arc::new(AtomicBool::new(false));
    let d = dropped.clone();
    let app = axum::Router::new().route(
        "/slow",
        axum::routing::post(move || {
            let d = d.clone();
            async move {
                let _f = Flag(d);
                tokio::time::sleep(Duration::from_secs(30)).await;
                "late"
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
    s.write_all(b"POST /slow HTTP/1.1\r\nhost: x\r\ncontent-length: 2\r\n\r\n{}")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!dropped.load(Ordering::SeqCst), "handler should be running");
    drop(s);
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        dropped.load(Ordering::SeqCst),
        "disconnect did not drop the handler"
    );
}
