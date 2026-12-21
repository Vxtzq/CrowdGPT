# CrowdGPT for iPad

A thin iPadOS app that lends an iPad's GPU to CrowdGPT. It runs the Rust client
(`crowdgpt_burn/`, Burn on Metal) inside the app and adds one screen: sign in, start,
pause, stop, and what the client is doing (round, step, loss, speed, uploads counted).

It trains, as every CrowdGPT client does: CrowdGPT has no inference work for volunteers.
Each task downloads the current weights, trains about an hour with one partner, and
uploads the weight delta.

## What it needs

- **An iPad with 16 GB of memory** (iPad Pro with 1 TB or 2 TB of storage, M1 or later).
  Training the 658M-parameter model takes about 11 GB (`placement.rs`: 16 bytes per
  parameter, plus activations), and the GPU shares that memory. The engram table adds at
  least 1.4 GB more (its fp32 rows; its optimizer state grows as rows are touched), so on
  an iPad turning it off may be what makes training fit. iPadOS caps every app below the
  iPad's physical memory; the app's entitlements ask for the higher cap. The screen shows
  how much the app may use.
- **About 5 GB of free storage**: about 2 GB of weights, the next version while it
  downloads, and one compressed delta while it uploads.
- **The app on screen.** iPadOS doesn't let a background app use the GPU, so training
  pauses when the app leaves the screen and goes on when it comes back. The screen stays
  awake while the client runs. Plug the iPad in.
- **A partner on the same backend.** The coordinator pools only clients with the same
  `X-Client-Backend`; this one reports `BURN-METAL`, like `crowdgpt-burn` on a Mac. With
  no such partner online the client waits.

No JIT is needed (StikJIT, StikDebug and the like): Burn compiles its Metal kernels with
Metal's own compiler, which iPadOS allows every app.

## Build and install

On a Mac with Xcode 16 or later:

1. Rust, and its iPad target:
   ```bash
   rustup target add aarch64-apple-ios          # the iPad
   rustup target add aarch64-apple-ios-sim      # only for the simulator
   ```
2. Open `ios/CrowdGPT.xcodeproj`.
3. Target CrowdGPT > Signing & Capabilities: pick your team. If Xcode says the bundle
   identifier `net.crowdgpt.ipad` is taken, change it to one of yours.
4. Pick your iPad as the run destination and press Run. The first build compiles the
   Rust client in release mode (the "Build Rust client" phase runs `ios/build-rust.sh`),
   which takes several minutes; later builds only recompile what changed.
5. On the iPad, the first time: Settings > General > VPN & Device Management, trust your
   developer certificate. On iPadOS 16 and later, also turn on Settings > Privacy &
   Security > Developer Mode.

The entitlements file asks for `increased-memory-limit` and `extended-virtual-addressing`.
If signing refuses one of them for your team, remove it from
`ios/CrowdGPT/CrowdGPT.entitlements`; the app then gets the default cap, which is too
small to train, and says so on screen.

`ios/build-rust.sh iphoneos` builds the Rust library alone, outside Xcode.

## Using it

Sign in with your CrowdGPT account (the session token is kept in the Keychain; the
password isn't kept), or turn on training without an account. Then Start. "Train the
engram table" is client.py's `--no-engram` when off: the table is neither downloaded nor
trained, and the coordinator pairs the iPad only with clients that also turned it off.
Advanced holds the coordinator's address and a cap on the memory the client plans with
(`--vram-gb`).

## How it fits together

| Path | What it is |
|---|---|
| `CrowdGPTCore/` | A Rust static library that compiles `crowdgpt_burn/src` with only Burn's Metal and CPU backends (feature `ipados`), plus `src/ffi.rs`: `cg_run`, `cg_stop`, `cg_set_paused`, `cg_login` |
| `CrowdGPTCore/include/crowdgpt_core.h` | The C interface the app calls, and the JSON events it gets back |
| `CrowdGPT/` | The SwiftUI app: `Worker.swift` runs `cg_run` on its own thread and turns its events into what the screen shows |
| `CrowdGPTCore/vendor/cubecl-wgpu/` | cubecl-wgpu 0.11.4, patched in through `[patch.crates-io]`: its native Metal (MSL) path was built only for `target_os = "macos"`, so on iPadOS the GPU refused to open (`MslCompiler … unavailable`). The patch widens those gates to `target_vendor = "apple"`; drop it once an upstream release does the same |
| `build-rust.sh` | Builds the library for the iPad or the simulator; Xcode runs it before compiling |

The run is `crowdgpt-burn run --device metal --no-tui` with the app's token: same
protocol, same training math, same uploads. The changes to `crowdgpt_burn/src` that the
app needs are small and leave the command line as it was: an event observer in `view.rs`,
stop and pause hooks in `client.rs`, the iPadOS memory budget (`os_proc_available_memory`)
in `memory.rs`, the app's folder in `weights.rs`, and Apple-platform switches in
`devices.rs`.

## Tests

```bash
cd ios/CrowdGPTCore
cargo test --lib                                   # the client's tests and the C interface's, on the CPU
cargo check --release --target aarch64-apple-ios   # the iPad build type-checks
```
