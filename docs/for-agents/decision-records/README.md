# Decision records

Design decisions taken while changing the client, written down so that agents and future
contributors can see why the code is the way it is before they change it, and so that the
maintainer can confirm or overturn each one.

One file per decision. Each record says what was decided, why, what else was considered, what it
costs, and how sure the reason is. Line links point at the code as it is in the commit that added
the record; when the code moves, update the links with the record.

## Status

| Status | Meaning |
|---|---|
| `proposed` | Written from the code and the discussion of the change. Not yet confirmed by the maintainer. |
| `confirmed` | The maintainer agreed with the decision and its reason. |
| `superseded` | Replaced by a later decision (the record names it). |

## How sure the reason is

| Grounding | Meaning |
|---|---|
| `stated` | The reason is written in the code (a docstring or comment) or in the change's own discussion. |
| `inferred` | The reason follows from how the code behaves, but nobody wrote it down at the time. |
| `not established` | The behaviour is deliberate but its reason is unknown. The record says what to find out. |

Before relying on a `proposed` record, check its grounding. Before changing the code a record
describes, read the record and update or supersede it in the same change.

## Records

87 records: 86 `proposed`, 1 `confirmed` (CD-085). By grounding: 79 `stated`, 5 `inferred`, 3 `not established`. A record whose reason is only partly grounded is counted by the part that matters most and says so in its Grounding line.

### Package layout

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-007](CD-007-core-modules-and-qualified-names.md) | core/ holds one-job modules; callers write module.name so patching reaches every caller | stated | Q008 |
| [CD-008](CD-008-device-modules-by-question.md) | device/ has fifteen modules, one per question (which device, how much memory, what fits where); thresholds unchanged and unexplained | stated | Q009 |
| [CD-009](CD-009-model-sotagpt-delegates.md) | SotaGPT keeps construction and forward; its former methods delegate to embedding, block_runner, base_weights and residency | stated | Q010 |
| [CD-010](CD-010-transfer-everything-that-crosses-the-network.md) | One module per network concern; the retry and failover policy is in code and comments, not in a doc | stated | Q011 |
| [CD-011](CD-011-training-steps-out-of-the-round.md) | Five steps with clear inputs and outputs left the round function; the loops sharing its counters stayed | stated | none |
| [CD-012](CD-012-app-mixins-for-large-classes.md) | Api and TerminalDashboard are mixin-assembled so methods move unchanged; reason inferred, rule for new methods open | inferred | Q012 |
| [CD-013](CD-013-client-py-stays-the-entry-point.md) | client.py keeps only what must run while the package is missing or unimportable, then imports the package | stated | none |
| [CD-014](CD-014-client-py-old-names-do-not-resolve.md) | The `client.<name>` forwarding layer was removed; callers use `client.<module>.<name>`; reason inferred | inferred | none |
| [CD-015](CD-015-web-ui-split-by-concern.md) | crowd_web.py became eight `web_*` modules by concern, plus web_runner for --web | stated | none |
| [CD-016](CD-016-dashboard-module-moved-unchanged.md) | dash.py is a byte-identical move; the client-side code that feeds it is dash_glue.py; why optional is open | inferred | Q013 |
| [CD-017](CD-017-domains-ng-hivemind-research.md) | `crowdgpt/<domain>/` says who code is for; research/ is tested but not wired into the client | stated | none |
| [CD-018](CD-018-sparse-codec-cut-in-two.md) | crowd_sparse.py split into sparse and spk2; both are signed package files, not pinned | stated | none |
| [CD-019](CD-019-paradigms-and-mx250-sub-areas.md) | paradigms/ and lowmem/mx250/ hold the old `crowd_*` and `mx250_*` files; `lowmem/<device>/` is the pattern for new devices | stated | none |
| [CD-020](CD-020-scripts-folder-and-manifest-from-git.md) | scripts/ holds maintainer tools; sign_release.py writes the manifest from git (ROOTS, FILES) and client.py names no path | stated | none |
| [CD-021](CD-021-docker-files-in-docker-folder.md) | Docker files left the root; run.sh keeps the project name and root .env; direct Compose users add flags | stated | Q014 |
| [CD-022](CD-022-delete-client-legacy-and-install-old.md) | Unused v3.2 client and the old installer were removed; installer.py covers gfx906 with the rocm6.0 index | stated | Q015 |
| [CD-023](CD-023-import-cycle-test.md) | A test sorts modules by their top-level imports and fails on a cycle; no hand-kept list | stated | none |

### Tests layout

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-024](CD-024-tests-mirror-the-package.md) | `tests/test_client/<area>/` mirrors crowdgpt/client/ and files are named after the module they test | stated | none |
| [CD-025](CD-025-tests-folder-per-domain.md) | One `test_<domain>` folder per other domain; the test_ prefix avoids shadowing client.py and crowdgpt | stated | none |
| [CD-026](CD-026-tests-never-import-tests.md) | Shared test code moved to tests/support/; the rule is by convention only, nothing enforces it | stated | Q038 |
| [CD-027](CD-027-tests-stub-and-real-client-loaders.md) | stub_client runs without torch; real_client loads real torch/numpy and is None without them | stated | Q039, Q041 |
| [CD-028](CD-028-tests-copy-client-with-its-manifest.md) | copy_client copies client.py, the package and the signed manifest; why the manifest is copied is not established (the docstring's reason contradicts _must_fetch); private_package isolates module state | not established (`private_package`: stated) | Q040 |
| [CD-029](CD-029-tests-shared-fake-model.md) | One fake trunk serves the paradigm tests; what keeps it in step with SotaGPT is not established | stated | Q042 |
| [CD-030](CD-030-coverage-config-follows-the-package.md) | Coverage matches temporary client copies by path and reports only crowdgpt/ and client.py | stated (reason for `include`: inferred) | Q043 |

### Developer tooling

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-031](CD-031-profiler-profile-log.md) | --profile-log starts a per-round profiler, off by default, added to show the refactor did not slow training | stated | none |
| [CD-032](CD-032-profiler-sections-in-the-step.md) | Existing calls are wrapped in profiler.section(); off, each wrapper is one lookup | stated | none |
| [CD-033](CD-033-profiler-never-stops-a-round.md) | begin() and end() swallow every error, so diagnostics cannot take down a training round | stated | none |
| [CD-034](CD-034-offline-round-script.md) | scripts/offline_round.py runs the unmodified client for one round against a fake coordinator and checks the delta | stated | none |
| [CD-035](CD-035-fake-coordinator.md) | A local HTTP server plays coordinator and Hugging Face, checks the uploaded delta, and has failure scenarios | stated | none |
| [CD-036](CD-036-offline-launcher-stops-the-client.md) | The launcher always stops the child (terminate, 10 s, kill) and turns SIGTERM/SIGHUP into clean exits | stated | Q035 |
| [CD-037](CD-037-offline-async-finalize.md) | The fake coordinator answers async finalize with 202 plus a poll; the script fails if the client does not use it | stated | Q036 |
| [CD-038](CD-038-offline-round-no-proxy-no-env.md) | The child gets NO_PROXY for localhost and no `CROWDGPT_*` variables, so a developer setup cannot leak in | stated | Q037 |
| [CD-039](CD-039-uv-project.md) | pyproject.toml and uv.lock add dependencies, one extra per torch build and commands for checkouts; volunteers unchanged | stated | none |
| [CD-040](CD-040-recorded-run-test.md) | One real task is recorded and replayed on a small seeded CPU model through the client's own training code | stated | none |

### Self-update and the release branch

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-002](CD-002-apply-update-takes-two-files.md) | `_apply_update` needs `client.py` and `client.html` and ignores anything after them | not established | Q017 |
| [CD-003](CD-003-update-screen-waits-for-its-port.md) | The browser update screen waits for its port instead of moving to another | inferred | Q018 |
| [CD-004](CD-004-desktop-update-screen-restarts.md) | The desktop update screen restarts the client to open the real window | stated | Q019 |
| [CD-005](CD-005-web-tab-reloads-on-new-process.md) | An open web tab reloads only when the client process changed | stated | Q020 |
| [CD-006](CD-006-docker-copies-the-package.md) | Docker copies the package into the data volume instead of linking it | stated | Q021 |
| [CD-041](CD-041-release-branch-for-updates.md) | The update addresses point at `release`, which receives only signed release commits, so downloads always match their manifest | stated | none |
| [CD-042](CD-042-package-checked-from-disk-before-import.md) | client.py decides release, update to finish or dev build from the disk alone; dev builds are never fetched, changed or stopped | stated | none |
| [CD-043](CD-043-handoff-file-carries-the-manifest.md) | release-pending.txt tells the new client.py it has an update to finish; release.txt is written last | stated | none |
| [CD-044](CD-044-package-installed-all-or-nothing.md) | Every file is verified in memory, then written through flushed temporary copies; dropped files go only if still the old release's | stated | none |
| [CD-045](CD-045-package-fetch-retries-with-pauses.md) | Six retries (5 to 300 s, about 9 minutes) outlast the CDN lag after a release; verified files are kept between tries | stated | none |
| [CD-046](CD-046-newer-release-replaces-unfinished-update.md) | When the manifest is newer, client.py installs that release's client.py and client.html and restarts, ignoring the update policy | stated | none |
| [CD-047](CD-047-update-screen-is-a-constant-in-client-py.md) | The page is a constant in client.py that loads nothing; its status carries steps, counts and version, never paths or errors | stated | none |
| [CD-048](CD-048-update-screen-follows-browser-language.md) | Five languages chosen by primary subtag from navigator.languages (system language in the window), English otherwise, no setting | stated | none |
| [CD-049](CD-049-headless-ask-logs-available-update.md) | With no dialog to ask in, the client logs the available version and how to install it, and installs nothing | stated | none |
| [CD-050](CD-050-installers-clone-release.md) | install.sh and install.bat run git clone -b release so a fresh install is a release whatever the default branch | stated | none |
| [CD-051](CD-051-installers-switch-old-installs.md) | An owned install, or one whose HEAD is in origin/release, is switched; a checkout with unreleased work stays on main with a warning | stated | none |
| [CD-052](CD-052-installer-messages-for-main-and-local-changes.md) | Warns that main is a development build; explains that client-updated files count as local changes and how to reset them | stated | none |
| [CD-085](CD-085-merge-and-release-together.md) | #256 is merged and released in one go: clients up to 4.36 fetch crowd_dash.py and mx250_*.py from main's root at first use | stated | none |
| [CD-086](CD-086-broken-release-fixed-by-the-next.md) | When the package does not import, a release install looks for a strictly newer signed release and moves to it; a dev build is never touched | stated | none |
| [CD-087](CD-087-auto-installs-while-idle.md) | With the policy `auto` the idle window installs a newer release and restarts; guards (training, upload, repair) are asked again right before the install; dev mode still offers only | stated | none |

### Signing and integrity

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-001](CD-001-package-signed-whole.md) | The package is signed and installed whole; no module is fetched at first use | stated | Q016 |
| [CD-053](CD-053-manifest-lists-every-file.md) | One `file` line per file and `root:` lines replace per-module keys; the manifest is the only source of truth | stated | none |
| [CD-054](CD-054-manifest-has-no-expiry.md) | A date would stop updates, first installs and --repair when no release is signed for a while; versions only go up anyway | stated | none |
| [CD-055](CD-055-bad-manifest-line-refuses-manifest.md) | An unsafe path, a non-folder root, a duplicate or a bad hash makes the parser raise and the manifest is refused whole | stated | none |
| [CD-056](CD-056-client-py-names-no-release-path.md) | client.py knows only what a release path may look like; the file list comes from the signed manifest | stated | none |
| [CD-057](CD-057-root-folders-make-added-file-a-change.md) | Root folders make an unlisted file a change, without counting data and checkpoints elsewhere in the install folder | stated | none |
| [CD-058](CD-058-saved-manifest-needs-valid-signature.md) | release.txt or docs/version.txt is trusted only if its version is CLIENT_VERSION and its signature verifies; CRLF retry for converted checkouts | stated | Q022 |
| [CD-059](CD-059-signing-lists-files-from-git.md) | ROOTS and FILES define a release; signing stops on a missing file, an untracked file in a root or a refused path | stated | none |
| [CD-060](CD-060-signing-refuses-crlf.md) | Clients hash downloaded bytes but compare local copies with CRLF ignored, so a CRLF-stored file cannot be signed and recognised | stated | none |
| [CD-061](CD-061-signing-leaves-out-deleted-files-and-commits-nothing.md) | Removed files are omitted with a note; the script prints an atomic push of main and release so release never lags | stated | none |
| [CD-062](CD-062-verify-reuses-client-parser.md) | verify executes client.py's signature, path and manifest code, so a green result means a real client accepts the release | stated | none |
| [CD-063](CD-063-ci-checks-signature-on-release-only.md) | The check runs on release and on pull requests into it, never on main or forks, where a mismatch is expected | stated | none |
| [CD-064](CD-064-image-workflows-publish-from-release.md) | Both image workflows trigger on release, and the ROCm cosign identity names refs/heads/release | stated | none |

### Dev mode and repair

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-065](CD-065-api-repair-refuses-unsafe-moments.md) | Api.repair itself refuses during training, over an upload or under --no-update; one repair at a time | stated | none |
| [CD-066](CD-066-dashboard-dev-notice.md) | In dev mode the dashboard shows a dismissible notice with the count, the file list on demand and a Repair button | stated | none |
| [CD-067](CD-067-dev-mode-offers-updates.md) | In dev mode auto updates behave as ask; a headless ask start logs that a release is available | stated | none |
| [CD-068](CD-068-doctor-reports-package-state.md) | --doctor adds a Client / package line from the start-up state, with no network | stated | none |
| [CD-069](CD-069-missing-client-html-reported.md) | A missing client.html is reported with a pointer to --repair, not downloaded; desktop and --web exit 4 | stated | none |
| [CD-070](CD-070-package-state-judged-at-start.md) | The client hashes its files against the saved signed manifest at every start and keeps release, dev or unknown; disk only | stated | none |
| [CD-071](CD-071-re-no-longer-abbreviates-register.md) | Adding --repair makes --re ambiguous, so it no longer abbreviates --register; no alias was kept | not established | Q023 |
| [CD-072](CD-072-release-or-dev-decided-from-disk.md) | Before importing the package, client.py decides release, update to finish or dev build from the disk only; dev builds are never touched | stated | none |
| [CD-073](CD-073-repair-answered-before-the-package-import.md) | --repair runs before the package import; a newer release is installed, an older or unreadable one changes nothing, unlisted files become .bak | stated | none |
| [CD-074](CD-074-repair-button-asks-twice.md) | The Repair button asks for confirmation and is disabled while the page shows training | stated | none |
| [CD-075](CD-075-repair-restores-from-the-network.md) | --repair restores differing files from the signed manifest read on the network, verifies hashes first and keeps .bak copies | stated | none |

### Behaviour changes and fixes

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-076](CD-076-client-version-test-removed.md) | test_client_version_is_4_24 is removed: it only pinned the version of the commit that added it | stated | Q034 |
| [CD-077](CD-077-gpu-reader-thread-stops.md) | The dashboard's GPU reader thread waits on a stop event and ends with the window or the web server | stated | Q033 |
| [CD-078](CD-078-installer-rocm-hints.md) | The installer reads rocminfo once and logs why gfx906 uses rocm6.0 and which HSA_OVERRIDE_GFX_VERSION to try; values ported from install_old.sh | stated | Q032 |
| [CD-079](CD-079-modeldata-endpoint-setting.md) | The Hugging Face address is one setting, CROWDGPT_MODELDATA_ENDPOINT; HF_ENDPOINT is deliberately not read | stated | Q028 |
| [CD-080](CD-080-modeldata-endpoint-validated.md) | An invalid endpoint value falls back to the default with one warning at start-up; importing config logs nothing | stated | Q029 |
| [CD-081](CD-081-weight-urls-on-the-set-endpoint.md) | Coordinator-named weight URLs may be on huggingface.co or on the origin of the user-set endpoint | stated | Q030 |

### Ported from main, with restorations

| ID | Decision | Grounding | Open question |
|---|---|---|---|
| [CD-082](CD-082-host-ram-guard-after-model-build.md) | The host-RAM guard is checked after the model build; a refusal ends the round or aborts the cohort | stated | Q025 |
| [CD-083](CD-083-host-ram-guard-at-ladder-rung-6.md) | The host-RAM guard is asked again at rung 6 of the OOM ladder; a refusal skips the rung | stated | Q024 |
| [CD-084](CD-084-update-screen-keeps-its-own-palette.md) | The update screen repeats eleven of the dashboard's colour values in client.py (seven under the same names, four under shorter ones) instead of sharing them with client.html | inferred | Q027 |

The question IDs refer to `docs/review/OPEN_QUESTIONS.md`, the audit of unexplained decisions
proposed in pull request #289. When a record is confirmed, mark its question `resolved` there with
a link to the record.

## Not recorded

Changes of the audit that were looked at and left without a record, with the reason.

- **bench_throughput.py follows the module names (Developer tooling):** Mechanical: each call was rewritten to name the module that now holds the function; no choice in it. The rule it follows is in the record for [CD-014](CD-014-client-py-old-names-do-not-resolve.md).
- **CROWDGPT_ROCM_AUTOUPDATE deprecation carried over:** The code moved to update_policy.py unchanged; no choice in it.
- **Extra modules fetched at first use are gone (Q016):** Already written as [CD-001](CD-001-package-signed-whole.md).
- **_apply_update refuses fewer than two files (Q017):** Already written as [CD-002](CD-002-apply-update-takes-two-files.md).
- **Update screen served in the browser for --web (Q018):** Already written as [CD-003](CD-003-update-screen-waits-for-its-port.md).
- **Update screen opens in the desktop window (Q019):** Already written as [CD-004](CD-004-desktop-update-screen-restarts.md).
- **Web tab reloads after the client restarts (Q020):** Already written as [CD-005](CD-005-web-tab-reloads-on-new-process.md).
- **Docker entrypoint keeps the crowdgpt package (Q021):** Already written as [CD-006](CD-006-docker-copies-the-package.md).
- **Overview dashboard module no longer fetched (Q026):** Covered by [CD-001](CD-001-package-signed-whole.md): crowd_dash.py was one of the helpers fetched at first use, and [CD-001](CD-001-package-signed-whole.md) already links dash_glue.py; the CROWDGPT_DASH=0 question stays with Q026.
- **Desktop window without pywebview names a way out (Q031):** One log line added to an unchanged error and exit status 4; no alternative was weighed or written down, so there is no decision to record.
- **installer.py embedded_ico_bytes reads icons.py first:** Follows the package move; the fallback is stated in its docstring.
