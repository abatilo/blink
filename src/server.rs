use crate::chat::{DeviceFault, MODEL, Request, Session, Stream};
use crate::engine::{Configuration, Engine};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde_json::json;
use std::{
    convert::Infallible,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::{Mutex, mpsc};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

#[derive(Default)]
struct App {
    session: OnceLock<Arc<Mutex<Session>>>,
    failed: AtomicBool,
}

impl App {
    fn available(&self) -> bool {
        self.session.get().is_some() && !self.failed.load(Ordering::Acquire)
    }
}

fn error(status: StatusCode, message: &str) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(json!({"error":{"type":kind,"message":message,"code":status.as_u16()}})),
    )
        .into_response()
}

async fn completions(State(app): State<Arc<App>>, body: Bytes) -> Response {
    let lock = app
        .session
        .get()
        .map(|session| session.clone().try_lock_owned());
    let Some(lock) = lock.filter(|_| app.available()) else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model unavailable");
    };
    let Ok(session) = lock else {
        return error(StatusCode::TOO_MANY_REQUESTS, "generation already active");
    };
    let prepared = tokio::task::spawn_blocking(move || -> Result<_> {
        let request: Request = serde_json::from_slice(&body).context("invalid chat request")?;
        let request = session.prepare(request)?;
        Ok((session, request))
    })
    .await;
    let (mut session, request) = match prepared {
        Ok(Ok(pair)) => pair,
        Ok(Err(problem)) => return error(StatusCode::BAD_REQUEST, &problem.to_string()),
        Err(_) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "request preparation failed",
            );
        }
    };
    let (sender, receiver) = mpsc::channel::<String>(16);
    let Ok(stream) = Stream::new(sender) else {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "clock unavailable");
    };
    tokio::task::spawn_blocking(move || {
        if let Err(problem) = session.generate(request, &stream) {
            if problem.is::<DeviceFault>() {
                app.failed.store(true, Ordering::Release);
                eprintln!("device failure: {problem:#}");
                stream.fail("device unavailable");
            } else {
                eprintln!("generation interrupted");
                stream.fail("generation interrupted or invalid model output");
            }
        }
    });
    let events =
        ReceiverStream::new(receiver).map(|data| Ok::<_, Infallible>(Event::default().data(data)));
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn routes(app: Arc<App>) -> Router {
    Router::new()
        .route("/health",get(||async{StatusCode::OK}))
        .route("/ready",get(|State(app):State<Arc<App>>|async move{
            if app.available(){StatusCode::OK}else{StatusCode::SERVICE_UNAVAILABLE}
        }))
        .route("/v1/models",get(||async{Json(json!({"object":"list","data":[{"id":MODEL,"object":"model","created":0,"owned_by":"blink"}]}))}))
        .route("/v1/chat/completions",post(completions))
        .layer(DefaultBodyLimit::max(16<<20))
        .with_state(app)
}

async fn serve(settings: Configuration) -> Result<()> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
    eprintln!(
        "listening={:.6}",
        crate::PROCESS_START.elapsed().as_secs_f64()
    );
    let app = Arc::new(App::default());
    let router = routes(app.clone());
    tokio::task::spawn_blocking(move || {
        let result = std::thread::scope(|scope| -> Result<Session> {
            let tokenizer = scope.spawn(Tokenizer::new);
            let engine = Engine::new(settings)?;
            let tokenizer = tokenizer
                .join()
                .map_err(|_| anyhow::anyhow!("tokenizer initialization failed"))??;
            Session::new(engine, tokenizer)
        });
        match result {
            Ok(session) => {
                assert!(app.session.set(Arc::new(Mutex::new(session))).is_ok());
                eprintln!("ready={:.6}", crate::PROCESS_START.elapsed().as_secs_f64());
            }
            Err(problem) => {
                app.failed.store(true, Ordering::Release);
                eprintln!("startup failed: {problem:#}");
            }
        }
    });
    axum::serve(listener, router).await?;
    Ok(())
}

pub fn run(options: &[String]) -> Result<()> {
    let settings = Configuration::parse(options)?;
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(serve(settings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn health_precedes_readiness_and_loading_rejects_chat() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async{
            let listener=tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address=listener.local_addr().unwrap();
            let server=tokio::spawn(async move {
                axum::serve(listener,routes(Arc::new(App::default()))).await.unwrap();
            });
            tokio::task::spawn_blocking(move||{
                for (method,path,code) in [("GET","/health",200),("GET","/ready",503),("GET","/v1/models",200),("POST","/v1/chat/completions",503)] {
                    let mut socket=std::net::TcpStream::connect(address).unwrap();
                    write!(socket,"{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
                    let mut response=String::new();
                    socket.read_to_string(&mut response).unwrap();
                    assert!(response.starts_with(&format!("HTTP/1.1 {code} ")));
                }
            }).await.unwrap();
            server.abort();
        });
    }
}
