# MixCraft plug-ins

Official plug-ins for [MixCraft](https://github.com/Signforest/mixcraft) (`docs/plugins.md` in
that repository describes the host, the kinds and the terms gate). Each folder is one package:
`plugin.toml`, the terms, the built `.wasm` module, its source and a `SHA256SUMS`.

Install: in MixCraft, `plugin.install {"path": "<folder or zip>"}` (the Preferences page comes
later), accept the terms, grant the hosts the plug-in asks for, switch it on.

| Folder | Kind | What | Hosts |
|---|---|---|---|
| `deezer-links` | `resolver` | Deezer track, album and playlist links in a request list → titles, artists, durations, ISRCs through Deezer's public API (no key, no account) | `api.deezer.com` |
| `spotify-links` | `resolver` | Spotify track, album and playlist links → titles, artists, durations read from Spotify's public embed pages (no key, no account). **Not an official API:** against Spotify's terms, breaks when the page changes, playlists cut at 100 tracks; its terms screen says so | `open.spotify.com` |
| `apple-music-links` | `resolver` | Apple Music song, album and playlist links → titles, artists, durations read from the public music.apple.com pages (no key, no account). **Not an official API:** against Apple's terms, breaks when the page changes, playlists cut at 100 songs; its terms screen says so | `music.apple.com` |
| `youtube-links` | `resolver` | YouTube and YouTube Music video links → title and channel through oEmbed (documented, keyless); playlist links → each video's title, channel and length from the public playlist page (first 100 videos). Artist and title are worked out from the video title. **Playlist pages are not an official API:** against YouTube's terms, brittle; its terms screen says so | `www.youtube.com` |
| `listenbrainz` | `scrobbler` | Every track that enters the history (a minute of play) → a listen on the user's ListenBrainz profile: title, artist, album, length, ISRC, start time. Needs the user's own token (setting `token`); off until turned on | `api.listenbrainz.org` |
| `lame-mp3` | `encoder` | MP3 files (recordings, tracks converted for a USB stick, `encode.file`): LAME's libmp3lame 3.100 compiled to WebAssembly, gapless (Xing/LAME header), CBR/VBR/ABR. **LGPL** (`LICENSE`, `COPYING`, `SOURCE.md`); C, built by its own `build.sh` (wasi-sdk), see its README | none |

## Building

Every plug-in except `lame-mp3` is a Rust `cdylib` for `wasm32-unknown-unknown` without WASI (the
link plug-ins `no_std` with a bump allocator, `listenbrainz` with `std` and `serde_json`, which touch no OS; the host offers none):

```sh
rustup target add wasm32-unknown-unknown
cd plugins/<name>
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/<crate name>.wasm ./<module name in plugin.toml>
sha256sum plugin.toml TERMS.md *.wasm > SHA256SUMS
```

`tools/build-plugins.sh` does this for every folder (and runs `lame-mp3/build.sh`, which fetches
LAME and wasi-sdk at pinned checksums and compiles the C library; see its README). The checked-in `.wasm` is what MixCraft
users install; rebuild it in the same commit as any source change.

Tests run on the build machine: `cd plugins/<name> && cargo test` (where a plug-in has them;
`spotify-links` tests its page parsing against small made-up fixture pages).
