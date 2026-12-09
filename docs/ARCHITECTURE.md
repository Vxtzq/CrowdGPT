
<img src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/refs/heads/main/docs/diagram.jpeg" alt="The CrowdGPT architecture"/>


# System architecture
The CrowdGPT framework is Split into two parts:

- The server
- The client

The server exposes a simple api that allows any compatible client (having a GUI or not) to contribute

## Server architecture
The server acts as a centralized coordinator that assembles all the clients contributions, and merge these on the main model.

## Client architecture
The client is a simple pytorch training loop wrapper that trains the main model on provided data. It then bring back its updates on the main model to the server, which saves these updates after further verification.

The client trains for 1 hour, then sends back the trained model to the server as a weight delta.

**The client is therefore 100% auditable, opensource, and safe to use** (no arbitrary code coming from server is ever executed)

## Client code layout
`client.py` is the entry point: the file the installer and the updater fetch by name. It keeps the
release version, the signed-manifest check and the self-update, and it checks the
`crowdgpt_client/` package next to it against the signed release before importing it. Everything
else is in that package, one module per concern, listed here in import order (a module only imports
modules above it; `tests/test_client_package.py` enforces this):

| Module | Contents |
|---|---|
| `errors` | exceptions shared by the layers below |
| `config` | model hyperparameters, repository names, tunables |
| `storage` | `checkpoints/`, session token, device id, UI preferences, file locks |
| `filelog` | rotating log file with secrets redacted |
| `tokenizer` | tokenizer load and token decoding for the preview |
| `hardware` | backend and GPU discovery, device selection and pinning |
| `telemetry` | per-round timing and the tokens-per-second estimate |
| `placement` | memory budget, batch-size sizing, which layers fit on the GPU |
| `attention` | rotary positions, attention kernels, grouped-query attention |
| `transformer` | blocks, engram memory, `SotaGPT`, block compilation, flat parameter layout |
| `network` | coordinator API: login, heartbeat, rounds, retry and failover |
| `dataset` | streaming token-shard dataset |
| `upload` | chunked delta upload and the background uploader |
| `weights` | base-weight download and cache |
| `optim` | optimizers, gradient clipping, non-finite guard, warmup |
| `train` | one training step: loss, OOM ladder, MTP and paradigm hooks |
| `multigpu` | micro-batches of one window over several GPUs |
| `deltas` | weight-delta containers (dense, sparse, 1-bit, engram) |
| `autopause` | pause while another application uses the machine |
| `update_policy` | update consent and the between-rounds update check |
| `rounds` | one training round end to end |
| `icons` | embedded icon and logo, window icons |
| `webpage` | `client.html` loading and rendering |
| `doctor` | `--doctor` report |
| `jsapi` | the API object the dashboard page calls |
| `tui` | terminal dashboard |
| `gui` | desktop window |
| `cli` | argument parsing, runners, `main()` |

Two small modules tie the package to `client.py`: `launcher` gives the package access to the names
`client.py` keeps (version, manifest, update), and `webviewlib` imports pywebview before torch.
`client.<name>` still resolves names that live in the package, so tools and tests that
`import client` keep working.

## Website
The public site is `docs/`: GitHub Pages publishes this repository's `main`
branch from `/docs`. It is the only copy of the site. `docs/index.html` is the
landing page and `docs/status.html` is the network status page the navigation
links to.

There used to be a second copy under `website/`. Pages never served it, so a
change made only there passed CI and merged without ever appearing on the site —
which is exactly what happened to the status page. That directory was removed
rather than kept in step by hand; if a second copy is ever reintroduced, the
Pages source has to change with it.
