//! ListenBrainz scrobbler for the plug-in host (`docs/plugins.md`, kind `scrobbler`).
//!
//! The listen logic ([`body`], [`answer`]) is plain safe Rust and tested natively; the module
//! entry points and the host imports are in [`wasm`], the only place with `unsafe` (calling
//! the host's imports and exporting the entry points by name), checked by the host's sandbox.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![cfg_attr(not(target_arch = "wasm32"), forbid(unsafe_code))]

use serde_json::{Map, Value, json};

/// Where listens go.
pub const SUBMIT: &str = "https://api.listenbrainz.org/1/submit-listens";

/// The ListenBrainz document for one listen the host passed (`title`, `artist`, `album`,
/// `isrc`, `duration_ms`, `listened_at`, `client`, `client_version`); `None` when it has no
/// artist or title (ListenBrainz needs both).
pub fn body(listen: &Value) -> Option<String> {
    let text = |k: &str| listen.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let (artist, title) = (text("artist")?, text("title")?);
    let mut info = Map::new();
    if let Some(ms) = listen.get("duration_ms").and_then(Value::as_u64).filter(|ms| *ms > 0) {
        info.insert("duration_ms".into(), json!(ms));
    }
    if let Some(isrc) = text("isrc") {
        info.insert("isrc".into(), json!(isrc));
    }
    if let Some(client) = text("client") {
        info.insert("media_player".into(), json!(client));
        info.insert("submission_client".into(), json!(client));
        if let Some(v) = text("client_version") {
            info.insert("media_player_version".into(), json!(v));
            info.insert("submission_client_version".into(), json!(v));
        }
    }
    let mut meta = Map::new();
    meta.insert("artist_name".into(), json!(artist));
    meta.insert("track_name".into(), json!(title));
    if let Some(album) = text("album") {
        meta.insert("release_name".into(), json!(album));
    }
    meta.insert("additional_info".into(), Value::Object(info));
    let mut one = Map::new();
    if let Some(at) = listen.get("listened_at").and_then(Value::as_i64).filter(|t| *t > 0) {
        one.insert("listened_at".into(), json!(at));
    }
    one.insert("track_metadata".into(), Value::Object(meta));
    Some(json!({ "listen_type": "single", "payload": [Value::Object(one)] }).to_string())
}

/// What to tell the host about a request's status (negative: the host's own codes).
pub fn answer(status: i32) -> Value {
    match status {
        200..=299 => json!({ "ok": true }),
        -1 => json!({ "ok": false, "retry": false, "error": "api.listenbrainz.org is not granted to the plug-in" }),
        401 | 403 => json!({ "ok": false, "retry": false, "error": "ListenBrainz refused the token: check the plug-in's token setting" }),
        400 => json!({ "ok": false, "retry": false, "error": "ListenBrainz refused the listen as malformed" }),
        429 => json!({ "ok": false, "retry": true, "error": "ListenBrainz asks to slow down" }),
        s if s < 0 => json!({ "ok": false, "retry": true, "error": "ListenBrainz could not be reached" }),
        s => {
            let why = ["ListenBrainz answered ", &s.to_string()].concat();
            json!({ "ok": false, "retry": s >= 500, "error": why })
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::{SUBMIT, answer, body};
    use serde_json::{Value, json};

    #[link(wasm_import_module = "host")]
    unsafe extern "C" {
        fn emit(ptr: *const u8, len: usize);
        fn http_post(url: *const u8, url_len: usize, ty: *const u8, ty_len: usize, auth: *const u8, auth_len: usize, body: *const u8, body_len: usize) -> i32;
        fn setting_get(key: *const u8, len: usize) -> i32;
        fn result_read(ptr: *mut u8, cap: usize) -> i32;
    }

    fn out(v: &Value) {
        let s = v.to_string();
        // SAFETY: the pointer and length describe `s`, alive for the call; the host copies it.
        unsafe { emit(s.as_ptr(), s.len()) }
    }

    fn setting(key: &str) -> Option<String> {
        // SAFETY: `key` is alive for the call; the host answers a length or -1.
        let n = unsafe { setting_get(key.as_ptr(), key.len()) };
        let n = usize::try_from(n).ok()?;
        let mut buf = vec![0u8; n];
        // SAFETY: `buf` has room for `n` bytes; the host writes at most `cap` of them.
        let got = unsafe { result_read(buf.as_mut_ptr(), buf.len()) };
        buf.truncate(usize::try_from(got).unwrap_or(0));
        String::from_utf8(buf).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    }

    /// The host writes inputs into memory the module hands out.
    #[unsafe(no_mangle)]
    pub extern "C" fn alloc(len: usize) -> *mut u8 {
        let mut v = Vec::<u8>::with_capacity(len.max(1));
        let p = v.as_mut_ptr();
        core::mem::forget(v);
        p
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn scrobble(ptr: *const u8, len: usize) {
        // SAFETY: the host wrote `len` bytes at `ptr`, memory `alloc` handed out.
        let input = unsafe { core::slice::from_raw_parts(ptr, len) };
        let Ok(listen) = serde_json::from_slice::<Value>(input) else {
            return out(&json!({ "ok": false, "retry": false, "error": "the listen is not JSON" }));
        };
        let Some(token) = setting("token") else {
            return out(&json!({ "ok": false, "retry": false, "error": "enter your ListenBrainz user token in the plug-in's settings" }));
        };
        let Some(doc) = body(&listen) else {
            return out(&json!({ "ok": false, "retry": false, "error": "a listen needs an artist and a title" }));
        };
        let auth = ["Token ", token.as_str()].concat();
        let ty = "application/json";
        // SAFETY: every pointer and length describe strings alive for the call.
        let status = unsafe { http_post(SUBMIT.as_ptr(), SUBMIT.len(), ty.as_ptr(), ty.len(), auth.as_ptr(), auth.len(), doc.as_ptr(), doc.len()) };
        out(&answer(status));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_listen_becomes_a_listenbrainz_document() {
        let l = json!({ "title": "Night Drive", "artist": "Ada", "album": "", "isrc": "QZABC2100001", "duration_ms": 240000, "listened_at": 1_764_000_000, "client": "DJ App", "client_version": "1.2" });
        let v: Value = serde_json::from_str(&body(&l).unwrap_or_default()).unwrap_or_default();
        assert_eq!(v["listen_type"], "single");
        let p = &v["payload"][0];
        assert_eq!(p["listened_at"], 1_764_000_000);
        let m = &p["track_metadata"];
        assert_eq!((m["artist_name"].as_str(), m["track_name"].as_str()), (Some("Ada"), Some("Night Drive")));
        assert!(m.get("release_name").is_none(), "an empty album is left out");
        assert_eq!(m["additional_info"]["duration_ms"], 240000);
        assert_eq!(m["additional_info"]["submission_client"], "DJ App");
        assert_eq!(m["additional_info"]["isrc"], "QZABC2100001");
        assert!(body(&json!({ "title": "x", "artist": " " })).is_none());
    }

    #[test]
    fn statuses_say_whether_to_try_again() {
        assert_eq!(answer(200)["ok"], true);
        assert_eq!(answer(401)["retry"], false);
        assert_eq!(answer(429)["retry"], true);
        assert_eq!(answer(503)["retry"], true);
        assert_eq!(answer(-2)["retry"], true);
        assert_eq!(answer(-1)["retry"], false);
    }
}
