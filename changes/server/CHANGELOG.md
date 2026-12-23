# Changelog

Every version of the CrowdGPT server, newest first. Each merge into main bumps `SERVER_VERSION` in
server.py and adds its entry here, and the running server shows its version in `/health` and in
`/api/stats` (`serverVersion`). The format follows Keep a Changelog 1.1.0, with New in place of Added.

## 3.8 - 2026-12-22

### New
- `/api/stats` reports submitted and verified training throughput for the last hour separately, and the public log gives the work in each result and passed pool.

### Fixed
- A pool that lost a member keeps its replacement seat across a server restart, and a late first result can still bring in a replacement.

### Removed
- The temporary `[VOCAB-DIAG]` lines printed at startup. A checkpoint of the wrong size is still refused and logged when it is loaded.

## 3.7 - 2026-12-22

### Changed
- The server and Docker Compose now start Crowd-v1.7 when the model setting is missing or blank. Set `CROWDGPT_MODEL_VERSION=v1.6` before upgrading to continue a legacy run. Existing checkpoints stay in their respective directories.

## 3.6 - 2026-12-22

### Changed
- During Crowd-v1.7 startup, one new global step can trigger a weight upload once the configured cooldown has elapsed (25 minutes by default). After Hugging Face reaches step 20, the usual step threshold applies again. Setting `CROWDGPT_HF_UPLOAD_STEPS=0` still disables step-triggered uploads.

## 3.5 - 2026-12-21

### Fixed
- Optional SPK3 uploads preserve small Crowd v1.7 gate and normalisation updates that sparse selection could drop. Enable `CROWDGPT_V17_SPK3=1` after updating clients. The default stays off.

## 3.4 - 2026-12-20

### New
- Dormant Crowd-v1.7 model support behind `CROWDGPT_MODEL_VERSION` (`v1.6` remains the default with no behavioral change): 1.01B looped Gated DeltaNet + Engram architecture, 65k tokenizer, uint16 dataset chunks with periodic Hugging Face chunk discovery, DeltaNet kernel cohorting (`fla` vs `torch`), and v1.7 batch-size header support (#104).

## 3.3 - 2026-12-19

### Security
- Results from the members of a pool are now always compared with each other before they are merged, and are discarded if that can't be done.

## 3.2 - 2026-12-19

### Changed
- Pool step sizing, round-boundary caps, and rescue-seat checks now use each member's measured bf16 or fp32 speed matching the pool's precision, falling back to the legacy throughput header for older clients (#103).

## 3.1 - 2026-12-19

### Security
- The public round status no longer shows details that identify other members.
- Direct uploads are limited in size and number before the server stores anything.

## 3.0 - 2026-12-19

### New
- The server has a version number of its own, shown in `/health` and `/api/stats`, and this changelog. Earlier changes are in the git history (#102).
- `/api/stats` now says, under `poolTimes.missingDeltas`, how many pool members of the last 24 hours never sent their result and why. They stopped answering, gave the task back, the round ended, or they were still training when the pool closed. Pools where every member left before any result now count as `abandoned` in `poolTimes.outcomes` instead of not being counted at all (#101).
- Admins can create a password reset link for an account and pass it on themselves, so password recovery works without a mail server.

### Changed
- The pool hardware breakdown in `/api/stats` groups AMD cards by family, such as RDNA3 or integrated graphics, instead of putting them all under ROCm (#99).
