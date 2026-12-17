//! Embedded llama.cpp WebUI static asset server (with optional disk override).

use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::Embed;
use std::path::PathBuf;

#[derive(Embed)]
#[folder = "webui/dist"]
struct EmbeddedWebUi;

pub async fn serve_webui(uri: Uri, override_dir: Option<PathBuf>) -> Response {
    let raw = uri.path().trim_start_matches('/');
    let rel = if raw.is_empty() { "index.html" } else { raw };

    if let Some(dir) = override_dir {
        let p = dir.join(rel);
        if p.is_file() {
            if let Ok(bytes) = tokio::fs::read(&p).await {
                return asset_response(rel, bytes);
            }
        }
        let idx = dir.join("index.html");
        if let Ok(bytes) = tokio::fs::read(&idx).await {
            return asset_response("index.html", bytes);
        }
    }

    if let Some(file) = EmbeddedWebUi::get(rel) {
        return asset_response(rel, file.data.into_owned());
    }
    if let Some(index) = EmbeddedWebUi::get("index.html") {
        return asset_response("index.html", index.data.into_owned());
    }
    (StatusCode::NOT_FOUND, "WebUI assets not found").into_response()
}

fn asset_response(path: &str, bytes: Vec<u8>) -> Response {
    let mime = match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "json" => "application/json",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    };
    let mut resp = Response::new(axum::body::Body::from(bytes));
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    resp
}
