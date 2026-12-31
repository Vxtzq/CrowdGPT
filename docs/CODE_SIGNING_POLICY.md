# Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## Scope

This policy applies to the official Windows installer bootstrap executable (`CrowdGPT-Installer-windows-x86_64.exe`) built from this repository (`Vxtzq/CrowdGPT`) and published on the `CrowdGPT-app` GitHub Release.

- Binaries are built exclusively on GitHub-hosted runners via [`.github/workflows/installer-bootstrap.yml`](../.github/workflows/installer-bootstrap.yml) from the `main` branch of `Vxtzq/CrowdGPT`.
- Pull requests, forks, and local developer builds are never signed.
- Unsigned build artifacts are uploaded via GitHub Actions and retrieved directly by SignPath's GitHub Trusted Build System connector (`github-artifact-id`) for origin verification.
- Self-signed test certificates are used strictly for internal CI verification and are never distributed to end users; only executables whose Authenticode signature validates as trusted (`Valid`) are promoted into the public release artifact.

## Team Roles

- **Authors / Committers:** `@Vxtzq`, `@jpmlima`, `@drluc1`
- **Reviewers:** `@Vxtzq`, `@jpmlima`, `@drluc1`, and many other
- **Approvers:** `@Vxtzq`, `@jpmlima`, `@drluc1`, and many others

All committers, reviewers, and approvers use multi-factor authentication (MFA) on GitHub and SignPath.

## Privacy Policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it (for example, downloading the CrowdGPT installer, client updates, and model weights from GitHub and Hugging Face, or participating in distributed training with the CrowdGPT coordinator when started by the user).

## SignPath Artifact Configuration Reference

GitHub Actions' `actions/upload-artifact` packages `CrowdGPT-Installer-windows-x86_64.exe` into a ZIP archive, so the corresponding SignPath Artifact Configuration uses `<zip-file>` as its root element:

```xml
<?xml version="1.0" encoding="utf-8"?>
<artifact-configuration xmlns="http://signpath.io/artifact-configuration/v1">
  <zip-file>
    <pe-file path="CrowdGPT-Installer-windows-x86_64.exe">
      <authenticode-sign />
    </pe-file>
  </zip-file>
</artifact-configuration>
```
