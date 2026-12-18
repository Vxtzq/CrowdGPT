# Changelog

Every version of the CrowdGPT client, newest first, as shown on https://www.crowdgpt.net/changelog/.
Notes for the next version go in changes/next/ (see changes/README.md) and are moved here when a
release is signed. The format follows Keep a Changelog 1.1.0, with New in place of Added.

## 4.31 - 2026-12-16

### New
- On the Overview, the daily and weekly leaderboard shows each person's average tokens a second and a line for everyone, and the network part gives the date the model would reach 100 billion tokens at the pace of the last 7 days (#323).
- The graphics card box in the side bar shows memory on AMD, Intel and Apple too, and the temperature where the system gives it (#321).

### Fixed
- After you press Stop, the Cross-check step finishes instead of waiting for your pool forever (#319).

## 4.30 - 2026-12-14

### Changed
- The window has the new logo and colours (#316).

## 4.29 - 2026-12-14

### New
- If training pauses because free memory is low, the list on the Overview page says why (#314).
- You can press Stop while the program waits for the server (#308).

### Fixed
- On Windows, the window no longer freezes at some starts (#313).
- Training doesn't pause any more when free memory drops for a moment (#315).
- Choosing Update automatically no longer starts training by itself (#298).
- `--no-tokenizer` also works when you start from the window (#312).

## 4.28 - 2026-12-13

### Changed
- The notice about a new version also appears while the window is open and not training (#297).

### Fixed
- Updates now arrive even when the program trains without a break. It waits for the upload in progress, then updates (#293).
- On Windows, a hidden check no longer opens a console window every few seconds (#291).
- The installer copes with a damaged download cache (#296) and no longer shows a needless error on Linux (#294).

## 4.27 - 2026-12-13

### New
- You can choose several graphics cards in the window (#290).
- Your username is at the top of the side menu (#285).

### Fixed
- The Overview page repairs itself when one of its files is missing or old (#288).

## 4.26 - 2026-12-13

### Fixed
- The Overview page fits in smaller windows (#279).

## 4.25 - 2026-12-13

### New
- A new Overview page with the task in progress, your last 12 hours, the network and the leaderboard (#268).
- Stop after current task (#266).
- A mode for NVIDIA cards with 2 GB of memory (#253).

### Changed
- Faster on Apple computers (#245) and when memory is tight (#243).

### Fixed
- A finished task is no longer lost when the server is briefly away (#270, #272, #273).
- AMD cards on Linux receive updates like the others (#257).

### Security
- The model is only accepted from Hugging Face's own address (#275).

## 4.24 - 2026-12-10

This is the oldest version the server still accepts.

### Changed
- Smaller uploads for the lookup table (#261).
