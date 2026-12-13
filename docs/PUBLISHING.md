# Publishing the alpha candidate

The reviewed source tree is staged at `../releases/TernaryPEFT/public-source/` with a clean, single-commit Git history. The canonical research repository and its history are not the publication source. No GitHub repository was created and no package was uploaded during this release gate.

## GitHub snapshot commands (owner run only after review)

Create an empty public repository named `TernaryPEFT` under the chosen GitHub owner. Then run from the staging directory, replacing `OWNER`:

```sh
cd "releases/TernaryPEFT/public-source"  # from the Ultron repository root
git remote add origin https://github.com/OWNER/TernaryPEFT.git
git push -u origin main
git tag -a v0.1.0a1 -m "TernaryPEFT 0.1.0a1 source-only alpha"
git push origin v0.1.0a1
```

This publishes the prepared clean snapshot and its tag only. Do not push the canonical research repository history. Enable private vulnerability reporting, review Actions permissions, require reviewers for an environment named `pypi`, and configure the repository metadata in `.github/repository-metadata.md`.

## PyPI Trusted Publishing commands (owner run only after review)

Configure PyPI Trusted Publishing for the exact GitHub owner/repository, workflow file `release.yml`, and environment `pypi`. Do not create a long-lived API token. First run the artifact checks without publishing:

```sh
gh workflow run release.yml --repo OWNER/TernaryPEFT --ref v0.1.0a1 -f publish=false
gh run watch --repo OWNER/TernaryPEFT
```

Review the uploaded workflow artifact against the local `SHA256SUMS`. Only after the release owner approves the public release, request the actual PyPI publication:

```sh
gh workflow run release.yml --repo OWNER/TernaryPEFT --ref v0.1.0a1 -f publish=true
gh run watch --repo OWNER/TernaryPEFT
```

The `publish` job requires a tag ref, `publish=true`, and approval of the protected `pypi` environment. Confirm package name availability at publication time; a prior HTTP 404 does not reserve the name. After upload, verify PyPI hashes and install behavior, then create the GitHub release from the same tag and attach the source-only archive and `SHA256SUMS`.

See the [PyPI Trusted Publishers guide](https://docs.pypi.org/trusted-publishers/), [publisher setup instructions](https://docs.pypi.org/trusted-publishers/using-a-publisher/), and [GitHub OIDC guidance](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-pypi). These are instructions only; no external repository, GitHub push, release, or PyPI upload was performed here.
