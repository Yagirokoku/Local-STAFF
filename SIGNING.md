# Code signing policy

**Status.** The [v0.1.0 preview](https://github.com/Yagirokoku/Local-STAFF/releases/tag/v0.1.0)
is unsigned. Keep Windows protections on. See [how to verify a download](SECURITY.md#before-opening-the-app).
The signing integration is disabled by default. Having a workflow does not
mean a certificate has been issued or a build has been approved.

**Proposed service for future Windows builds, subject to approval**

> Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

Only a release that explicitly lists signed files and passes signature
verification should be treated as signed. The Windows publisher for an
approved Foundation signature would be **SignPath Foundation**.

## Responsibilities

[**Yagirokoku**](https://github.com/Yagirokoku) is the independent maintainer,
committer, reviewer of outside contributions and release approver.
Changes from other contributors require maintainer review. People with
signing responsibilities must use multi-factor authentication on GitHub
and SignPath. Every signing request requires manual approval in SignPath.
The CI account may submit requests. It cannot approve them.

## Scope and verification

1. Review the commit, dependency pins, notices and [Windows build](https://github.com/Yagirokoku/Local-STAFF/actions/workflows/windows.yml).
   Build from reviewed source on GitHub-hosted runners. A normal build does
   not submit a signing request or publish a release.
2. The proposed [artifact configuration](.github/signpath/launcher.xml)
   covers only **Local STAFF.exe**, compiled from this repository. It checks
   the name, original filename and product and file versions against `VERSION`.
   No models, third-party installers or Microsoft binaries are submitted.
   The audio extension and the helper that links a modified Prism library
   are outside this initial request.
3. For a signing request, check the exact repository, branch, commit, run,
   version, unsigned file hash and request scope before approving in SignPath.
   Verify the timestamp, publisher and Windows trust chain on the returned file.
   A signature on the launcher does not cover the ZIP, scripts, models or other files.
4. The maintainer must separately review the final package, publish a SHA-256
   for the exact downloadable ZIP and link this policy from the release page.
   Hold the release if an artifact, signature or source revision is unexpected.
   Report problems using the [security instructions](SECURITY.md).

## Privacy and removal

Read the [privacy policy](SECURITY.md#privacy-policy), [network activity](SECURITY.md#network-activity)
and [uninstall instructions](SECURITY.md#uninstall). Signing applies to
software produced by the build. No user recordings or transcripts are
part of that process.
