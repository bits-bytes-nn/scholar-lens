# Third-party notices

Scholar-Lens's own code is under the [MIT License](./LICENSE). It depends on third-party packages under their own licenses (see `poetry.lock` for the exact set); the ones below carry obligations beyond MIT-style notice.

## PyMuPDF (AGPL-3.0 or commercial)

[PyMuPDF](https://github.com/pymupdf/PyMuPDF) (`pymupdf`, a runtime dependency that reads PDF text, pages and images and is the fallback PDF parser) is dual-licensed by Artifex Software: under the GNU Affero General Public License v3.0, or under an Artifex commercial license (the installed package's metadata reads "Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License").

What this means for you (not legal advice):

- Using the MIT-licensed source of this repository does not change its license.
- The Docker image built by `Dockerfile` (and pushed to your ECR by `cdk deploy`) contains PyMuPDF. Distributing that image, or any other combined work that includes PyMuPDF, to others carries the AGPL-3.0 obligations for the combined work (among them, offering the corresponding source), unless you hold a commercial license from Artifex. Running the image for yourself in your own account is not distribution; whether offering it as a network service to others triggers AGPL section 13 depends on your setup.
- To avoid the obligation, obtain a commercial license or replace PyMuPDF in the modules that import `pymupdf` (under `scholar_lens/adapters/` and `scholar_lens/sections_engine/`).

## Weak copyleft

These ship in the job image and are used unmodified: PyGithub (LGPL), certifi, tqdm and orjson (MPL-2.0, tqdm and orjson in part). Their licenses require keeping their notices and making the source of the package itself (not of this project) available when you distribute it, which the unmodified PyPI releases satisfy.

## Services

Upstage Document Parse, Amazon Bedrock and its models, AgentCore Web Search, Tavily, Brave Search, OpenAlex, Crossref and Semantic Scholar are services under their own terms; using them is between you and each provider.
