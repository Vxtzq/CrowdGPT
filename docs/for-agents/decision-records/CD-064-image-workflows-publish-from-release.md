# CD-064: the image workflows publish from `release`

- **Status:** proposed
- **Grounding:** stated (decided in the review of #256; the comments in the workflows; `DOCKER.md`)
- **Open question:** none

## Decision

The ROCm and the XPU/CUDA/CPU image workflows trigger on pushes to `release` and check
`github.ref == 'refs/heads/release'`. The cosign identity of a ROCm release image names
`refs/heads/release`, and the signature check inside the image job runs `scripts/sign_release.py verify`
from its new path.

## Why

- Release images were built when a push to `main` changed the signature file, because `main` was the
  release branch. `main` is now development, and only `release` holds signed releases.
- The cosign identity follows the branch the workflow runs from, so it now names `release` (commit
  `b6ea79b`).

## Alternatives considered

- **Keep `main` as the trigger:** the previous behaviour.

## Consequences

Anyone verifying an image with `cosign verify` must use the identity ending in `@refs/heads/release`.
A push to `release` that does not change `docs/version.txt.sig` publishes nothing.

## Explained in

[DOCKER.md](../../../DOCKER.md) (verifying an image) and
[docs/guides/release-signing.md](../../guides/release-signing.md) (step 3).

## Code

- [.github/workflows/rocm-images.yml:19-32](../../../.github/workflows/rocm-images.yml#L19-L32) (`branches: [release]`, the `release` job).
- [.github/workflows/rocm-images.yml:105-108](../../../.github/workflows/rocm-images.yml#L105-L108) (`verify` before publishing).
- [.github/workflows/xpu-cuda-cpu-images.yml:5](../../../.github/workflows/xpu-cuda-cpu-images.yml#L5) (`branches: [release]`).
- [.github/workflows/xpu-cuda-cpu-images.yml:44-53](../../../.github/workflows/xpu-cuda-cpu-images.yml#L44-L53) (the `ref` checks).
