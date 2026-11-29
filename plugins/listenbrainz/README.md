# ListenBrainz scrobbler

A `scrobbler` plug-in: each listen the host passes to `scrobble` is posted to
`https://api.listenbrainz.org/1/submit-listens` with the user's token. Answers `{"ok": true}`,
or `{"ok": false, "retry": bool, "error": "…"}` — a missing or wrong token is not retried,
"too many requests", server errors and no network are.

Build: `cargo build --release --target wasm32-unknown-unknown` and copy
`target/wasm32-unknown-unknown/release/listenbrainz.wasm` next to `plugin.toml`. Install the
folder from Preferences › Plug-ins › Install from a folder…, turn it on, grant
api.listenbrainz.org and enter your token.
