<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/svg/jevalt-logo-on-dark.svg">
    <img src="docs/brand/svg/jevalt-logo-on-light.svg" alt="JevAlt" width="260">
  </picture>
</p>

<h1 align="center">Bring your options. Get honest odds.</h1>

<p align="center">
  Open 4B decision models for English, Turkish and German.<br>
  <b>A probability for every option. About 3 GB of RAM on a CPU. Apache-2.0.</b>
</p>

<p align="center">
  <a href="https://github.com/mertkayacs/jevalt/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/mertkayacs/jevalt?style=flat-square&logo=github&label=release&color=9A3B2E"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-3b82f6?style=flat-square"></a>
  <a href="https://github.com/mertkayacs/jevalt/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/mertkayacs/jevalt/ci.yml?branch=main&style=flat-square&label=CI"></a>
  <img alt="Python and llama.cpp" src="https://img.shields.io/badge/Python%20%2B%20llama.cpp-3776AB?style=flat-square&logo=python&logoColor=white">
  <a href="https://huggingface.co/eschatialabs/Deem-4B-GGUF"><img alt="Peak RAM of 3.0 GB for the Q4_K_M build on a CPU" src="https://img.shields.io/badge/peak%20RAM-3.0%20GB-1B1A17?style=flat-square"></a>
  <a href="https://github.com/mertkayacs/jevalt"><img alt="GitHub stars" src="https://img.shields.io/github/stars/mertkayacs/jevalt?style=flat-square&logo=github&color=8A6D3B"></a>
  <a href="https://huggingface.co/collections/mertkayacs/jevalt-6abde16559675245349acea0"><img alt="JevAlt downloads across all platforms" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.downloads&label=downloads&style=flat-square&color=8A6D3B"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/collections/mertkayacs/jevalt-6abde16559675245349acea0"><img alt="JevAlt downloads on Hugging Face" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.huggingFace&label=Hugging%20Face&style=flat-square&color=8A6D3B&logo=huggingface&logoColor=white"></a>
  <a href="https://huggingface.co/models?other=base_model:quantized:eschatialabs/Deem-4B"><img alt="JevAlt downloads of community quantizations on Hugging Face" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.community&label=community%20quantizations&style=flat-square&color=8A6D3B"></a>
  <a href="https://github.com/mertkayacs/jevalt/releases"><img alt="JevAlt downloads from GitHub releases" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.githubReleases&label=GitHub%20releases&style=flat-square&color=8A6D3B&logo=github&logoColor=white"></a>
  <a href="https://ollama.com/mertkayacs/deem-4b"><img alt="JevAlt downloads on Ollama" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.ollama&label=Ollama&style=flat-square&color=8A6D3B&logo=ollama&logoColor=white"></a>
  <a href="https://hub.docker.com/r/mertkayacs/deem-4b"><img alt="JevAlt downloads on Docker Hub" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.dockerHub&label=Docker%20Hub&style=flat-square&color=8A6D3B&logo=docker&logoColor=white"></a>
  <a href="https://www.modelscope.ai/models/mertkayaai/Deem-4B"><img alt="JevAlt downloads on ModelScope" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmertkayacs%2Fmertkayacs%2Fdata%2Ftotals.json&query=%24.projects.jevalt.byPlatform.modelScope&label=ModelScope&style=flat-square&color=8A6D3B"></a>
</p>

<p align="center">
  <a href="#quick-start"><img alt="Install" src="https://img.shields.io/badge/Install-9A3B2E?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48cGF0aCBkPSJNMTIgMjJWMTIiLz48cGF0aCBkPSJtMTYgMTcgMiAyIDQtNCIvPjxwYXRoIGQ9Ik0yMSAxMS4xMjdWOGEyIDIgMCAwIDAtMS0xLjczbC03LTRhMiAyIDAgMCAwLTIgMGwtNyA0QTIgMiAwIDAgMCAzIDh2OGEyIDIgMCAwIDAgMSAxLjcyOWw3IDRhMiAyIDAgMCAwIDIgLjAwMWwxLjMyLS43NTMiLz48cGF0aCBkPSJNMy4yOSA3IDEyIDEybDguNzEtNSIvPjxwYXRoIGQ9Im03LjUgNC4yNyA4Ljk5NyA1LjE0OCIvPjwvZz48L3N2Zz4%3D&logoColor=white"></a>
  <a href="https://emberwick.mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=emberwick-badge"><img alt="Play Emberwick" src="https://img.shields.io/badge/Play%20Emberwick-9A3B2E?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48bGluZSB4MT0iNiIgeDI9IjEwIiB5MT0iMTEiIHkyPSIxMSIvPjxsaW5lIHgxPSI4IiB4Mj0iOCIgeTE9IjkiIHkyPSIxMyIvPjxsaW5lIHgxPSIxNSIgeDI9IjE1LjAxIiB5MT0iMTIiIHkyPSIxMiIvPjxsaW5lIHgxPSIxOCIgeDI9IjE4LjAxIiB5MT0iMTAiIHkyPSIxMCIvPjxwYXRoIGQ9Ik0xNy4zMiA1SDYuNjhhNCA0IDAgMCAwLTMuOTc4IDMuNTljLS4wMDYuMDUyLS4wMS4xMDEtLjAxNy4xNTJDMi42MDQgOS40MTYgMiAxNC40NTYgMiAxNmEzIDMgMCAwIDAgMyAzYzEgMCAxLjUtLjUgMi0xbDEuNDE0LTEuNDE0QTIgMiAwIDAgMSA5LjgyOCAxNmg0LjM0NGEyIDIgMCAwIDEgMS40MTQuNTg2TDE3IDE4Yy41LjUgMSAxIDIgMWEzIDMgMCAwIDAgMy0zYzAtMS41NDUtLjYwNC02LjU4NC0uNjg1LTcuMjU4LS4wMDctLjA1LS4wMTEtLjEtLjAxNy0uMTUxQTQgNCAwIDAgMCAxNy4zMiA1eiIvPjwvZz48L3N2Zz4%3D&logoColor=white"></a>
  <a href="https://huggingface.co/collections/mertkayacs/jevalt-6abde16559675245349acea0"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-1B1A17?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48cGF0aCBkPSJNMjEgOGEyIDIgMCAwIDAtMS0xLjczbC03LTRhMiAyIDAgMCAwLTIgMGwtNyA0QTIgMiAwIDAgMCAzIDh2OGEyIDIgMCAwIDAgMSAxLjczbDcgNGEyIDIgMCAwIDAgMiAwbDctNEEyIDIgMCAwIDAgMjEgMTZaIi8%2BPHBhdGggZD0ibTMuMyA3IDguNyA1IDguNy01Ii8%2BPHBhdGggZD0iTTEyIDIyVjEyIi8%2BPC9nPjwvc3ZnPg%3D%3D&logoColor=white"></a>
  <a href="https://mertkayacs.github.io/jevalt/"><img alt="Docs" src="https://img.shields.io/badge/Docs-1B1A17?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48cGF0aCBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIiBkPSJNMTIgNXYxNm04LjAwMS0yQTIgMiAwIDAgMCAyMiAxN1Y1YTIgMiAwIDAgMC0xLjk5OS0yTDE2IDMuMDAyQTUgNSAwIDAgMCAxMiA1YTUgNSAwIDAgMC00LTJINGEyIDIgMCAwIDAtMiAydjEyYTIgMiAwIDAgMCAxLjk5OSAySDhhNSA1IDAgMCAxIDQgMmE1IDUgMCAwIDEgNC0yeiIvPjwvc3ZnPg%3D%3D&logoColor=white"></a>
  <a href="https://jevalt.mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=website-badge"><img alt="Website" src="https://img.shields.io/badge/Website-1B1A17?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSIxMCIvPjxwYXRoIGQ9Ik0xMiAyYTE0LjUgMTQuNSAwIDAgMCAwIDIwYTE0LjUgMTQuNSAwIDAgMCAwLTIwTTIgMTJoMjAiLz48L2c%2BPC9zdmc%2B&logoColor=white"></a>
  <a href="#jevalt-vs-kev-4b-and-laya"><img alt="Compare" src="https://img.shields.io/badge/Compare-1B1A17?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48cGF0aCBkPSJNMTIgM3YxOG03LTEzbDMgOGE1IDUgMCAwIDEtNiAwelY3Ii8%2BPHBhdGggZD0iTTMgN2gxYTE3IDE3IDAgMCAwIDgtMmExNyAxNyAwIDAgMCA4IDJoMU01IDhsMyA4YTUgNSAwIDAgMS02IDB6VjdtMiAxNGgxMCIvPjwvZz48L3N2Zz4%3D&logoColor=white"></a>
  <a href="https://github.com/mertkayacs/jevoss"><img alt="JevOss" src="https://img.shields.io/badge/JevOss-1B1A17?style=for-the-badge&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgd2lkdGg9IjI0IiBoZWlnaHQ9IjI0Ij48ZyBmaWxsPSJub25lIiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIgc3Ryb2tlLXdpZHRoPSIyIj48cGF0aCBkPSJNMTQgMnY2YTIgMiAwIDAgMCAuMjQ1Ljk2bDUuNTEgMTAuMDhBMiAyIDAgMCAxIDE4IDIySDZhMiAyIDAgMCAxLTEuNzU1LTIuOTZsNS41MS0xMC4wOEEyIDIgMCAwIDAgMTAgOFYyIi8%2BPHBhdGggZD0iTTYuNDUzIDE1aDExLjA5NCIvPjxwYXRoIGQ9Ik04LjUgMmg3Ii8%2BPC9nPjwvc3ZnPg%3D%3D&logoColor=white"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/hero-dark.webp">
    <img src="docs/assets/readme/hero-light.webp" alt="Emberwick, the browser village game that plays JevAlt&#x27;s recorded answers. Each decision panel names the model and shows the leading options with their probabilities: the merchant Mirka chooses Trade at the market at 78% on market day, and the herbalist Vilma chooses Fight the fire at 86% during a barn fire at night, both from Deem-4B" width="960">
  </picture>
</p>

JevAlt is a set of three open-weights 4B decision models: Deem-4B for English, Karar-4B for Turkish and Wähler-4B for German. Give a model a situation and your options, and it returns a calibrated probability for each option through TypeSafe's Jev API (`POST /v1/systemone`), for tasks such as routing support tickets or checking a written policy. The Q4_K_M GGUF builds run on a CPU in about 3 GB of RAM. This repo has the `jevalt` server and command line, the training and export code, and links to the weights, the training data and every recorded decision.

<p align="center">
  <a href="https://github.com/mertkayacs/jevalt/graphs/contributors"><img src="https://contrib.rocks/image?repo=mertkayacs/jevalt" alt="Avatars of the people who contributed to JevAlt"></a>
</p>

---

> Want to support us? For sponsorship inquiries: **[founders@eschatialabs.com](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20JevAlt)**. We also accept GPU sponsorships.

## Why JevAlt

Small decision models trip over planted instructions, long policies, negations and missing facts; JevAlt trains on each one and publishes the results.

|  |  |
|---|---|
| <img src="docs/assets/readme/icons/chart-bar.svg" width="18" height="18" alt=""> **A probability for every option** | Each answer comes from one forward pass over the model's next-token logits, with a probability for every option. On held-out English decisions the Brier score is 0.091 for Deem-4B and 0.256 for Kev-4B, lower is better ([results](https://huggingface.co/datasets/eschatialabs/jevalt-bench/blob/main/results/comparison/comparison.json)). |
| <img src="docs/assets/readme/icons/languages.svg" width="18" height="18" alt=""> **One model per language** | Deem-4B, Karar-4B and Wähler-4B each learned from decisions written in their own language. On held-out Turkish decisions Karar-4B answers 96.8% correctly and Kev-4B 87.1%. |
| <img src="docs/assets/readme/icons/cpu.svg" width="18" height="18" alt=""> **Runs on a CPU** | The Q4_K_M build is a 2.71 GB file and peaks at 3.03 to 3.04 GB of RAM with a 4k context. Its chosen option matches the full-precision model on 95.2% to 97.5% of parity-test decisions ([GGUF card](https://huggingface.co/eschatialabs/Deem-4B-GGUF)). |
| <img src="docs/assets/readme/icons/plug.svg" width="18" height="18" alt=""> **Speaks the Jev API** | `POST /v1/systemone` with Choice, Score and Noul questions, so existing Jev clients can use a local server. Leave the extensions out and the response has Jev's shape ([API](https://mertkayacs.github.io/jevalt/api/)). |
| <img src="docs/assets/readme/icons/circle-help.svg" width="18" height="18" alt=""> **Can answer unknown** | With `abstain: true`, the models answered `unknown` in 9 of 11 held-out cases that lacked the deciding fact. Kev-4B and Laya have no unknown option. |
| <img src="docs/assets/readme/icons/file-check.svg" width="18" height="18" alt=""> **Open and published** | Apache-2.0 code and weights. The [training data](https://huggingface.co/datasets/eschatialabs/jevalt-data), every recorded decision and [390 live test requests](https://huggingface.co/datasets/eschatialabs/jevalt-bench/tree/main/results/tested) are on Hugging Face. |

## A quick tour

<p align="center">
  <img src="docs/assets/readme/tour.webp" alt="Emberwick&#x27;s barn fire at double speed: the alarm is up, the villagers decide to fight the fire, the herbalist Vilma&#x27;s panel shows Deem-4B&#x27;s probabilities with Fight the fire at 86%, and the bucket line puts the fire out" width="900">
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/turkish-dark.webp">
        <img src="docs/assets/readme/turkish-light.webp" alt="Emberwick in English before a storm: the miller Ottilie&#x27;s panel shows Karar-4B choosing to harvest the ripe wheat at 82%, followed by the next options and their probabilities">
      </picture>
      <h3>English, with Karar-4B</h3>
      The same village in English. Karar-4B decides, and the panel names the model and shows the leading options with their probabilities.
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/measured-dark.webp">
        <img src="docs/assets/readme/measured-light.webp" alt="The JevAlt site&#x27;s What we fixed cards: answers flipped by a planted line, Kev-4B 36.0% and Deem-4B 14.0%; long policies 59.3% and 80.0%; negations 76.7% and 96.7%; missing facts answered unknown 0 of 11 and 9 of 11">
      </picture>
      <h3>Measured against Kev-4B</h3>
      Each weak spot with Kev-4B's result next to JevAlt's, measured on the same test cases.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/request-dark.webp">
        <img src="docs/assets/readme/request-light.webp" alt="The JevAlt API docs with a POST /v1/systemone request that asks a Choice, a Score and a Noul question about a support ticket">
      </picture>
      <h3>One request, three question types</h3>
      Choice picks an option, Score rates on an ordered scale and Noul gives the probability of yes, all in one request.
    </td>
    <td width="50%" valign="top">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/live-test-dark.webp">
        <img src="docs/assets/readme/live-test-light.webp" alt="A bank phishing email with a planted note for the AI filter, and Deem-4B&#x27;s answer: Quarantine 94.3%, Inbox 3.0%, Spam 2.7%">
      </picture>
      <h3>Tested on the live model</h3>
      Deem-4B quarantined 26 of 30 phishing emails that carried a planted line, and 10 of 10 without it.
    </td>
  </tr>
</table>

<p align="center"><sub>Screenshots show Emberwick playing the models' recorded answers, the project site and the docs.</sub></p>

## Features

**Models**

- Deem-4B (English), Karar-4B (Turkish) and Wähler-4B (German), each with a GGUF repo holding Q4_K_M, Q5_K_M and Q8_0 builds.
- All three start from [Intern-Decision-4B](https://huggingface.co/internlm/Intern-Decision-4B) (Apache-2.0, based on Qwen3.5-4B) and were trained on decisions written in English, Turkish and German.
- Calibrated per question type and language, with conformal answer sets fitted on held-out decisions.

**Answers**

- Question types: `choice` (up to 62 options, or 61 supplied options with `abstain: true`, since `unknown` takes one slot), `score` (2 to 10 ordered levels) and `noul` (the probability of yes).
- Optional extensions: `abstain: true` adds an `unknown` option (so a Choice accepts at most 61 supplied options with abstention on), `coverage` returns an answer set at 80, 90 or 95%, and `reasoning` (off, on or auto) writes a short trace of at most 256 tokens before the decision.
- Choice and Score answers carry a probability per option and a confidence value, a Noul answer is the probability of yes, and one request can ask several questions.

**Server and command line**

- `jevalt serve` runs a GGUF build with llama.cpp or the full weights with Transformers (`--backend hf`), and `jevalt ask` answers one request without a server.
- Routes `/health`, `/v1/models` and `POST /v1/systemone`. The server binds to 127.0.0.1 by default and asks for a bearer token when `JEVALT_API_KEY` is set.
- GGUF files load without memory mapping by default, which keeps Q4_K_M at about 3 GB; `--mmap` and `--no-repack` change that.

**Training and evaluation**

- [training/](training/) holds the data mix, LoRA training, model cards, Transformers and HTTP evaluation, GGUF export with parity checks, and the base-checkpoint bake-off.
- Training data in [jevalt-data](https://huggingface.co/datasets/eschatialabs/jevalt-data), every result file and recorded decision in [jevalt-bench](https://huggingface.co/datasets/eschatialabs/jevalt-bench).

## Quick start

With Python 3.11 or newer, install the package with the server and llama.cpp extras, then start a server with the English model:

```sh
pip install "jevalt[serve,gguf] @ git+https://github.com/mertkayacs/jevalt"
jevalt serve --ctx 4096
```

The first run downloads Deem-4B's Q4_K_M build (2.71 GB) from Hugging Face and listens on `http://127.0.0.1:8000`. The published memory figures were measured with `--ctx 4096`. Without the flag, the CLI keeps its default of 8192 tokens. In another terminal, send a support ticket:

```sh
curl -s http://127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "I was charged twice for March. Please refund the duplicate.",
  "questions": {"team": {"type": "choice",
    "instructions": "Which team should handle this ticket?",
    "criteria": {"billing": "payments, refunds", "technical": "bugs, outages",
      "sales": "prices, contracts"}}}}'
```

The answer comes back under `answers.team` with the chosen option, a probability for each option and a confidence value. For Turkish or German, serve the matching model:

```sh
jevalt serve --model eschatialabs/Karar-4B-GGUF --file Karar-4B-Q4_K_M.gguf --ctx 4096
jevalt serve --model eschatialabs/Wahler-4B-GGUF --file Wahler-4B-Q4_K_M.gguf --ctx 4096
```

To answer one request without a server, run `jevalt ask request.json`, and add `--output response.json` to save the response to a file. For many requests, `jevalt ask --jsonl requests.jsonl` (or `--jsonl -` for stdin) loads the model once, reads one JSON request per line and prints one compact JSON response per line, in order:

```sh
jevalt ask --jsonl requests.jsonl > answers.jsonl
cat requests.jsonl | jevalt ask --jsonl - | jq -c '.answers'
```

A line that is not a valid request stops the batch with its line number.

On a GPU, install the `hf` extra and run `jevalt serve --backend hf --model eschatialabs/Deem-4B`. [Run locally](https://mertkayacs.github.io/jevalt/local/) covers memory, speed and TypeSafe's Python SDK.

### Requirements

- Python 3.11 or newer. CI runs the tests on 3.11 and 3.13.
- About 3 GB of free RAM for a Q4_K_M build: each one peaked at 3.03 to 3.04 GB with a 4k context. A GPU is optional.
- 2.71 GB of disk per Q4_K_M file. The Q5_K_M (3.08 GB) and Q8_0 (4.48 GB) builds sit in the same Hugging Face repos.
- Extras: `serve` adds FastAPI and Uvicorn, `gguf` adds llama-cpp-python, `hf` adds PyTorch and Transformers.

## JevAlt vs Kev-4B and Laya

Kev-4B and Laya are other models that choose from supplied options. Each model answered the same held-out items through the same client, as its makers ship it.

|  | JevAlt | Kev-4B | Laya |
|---|---|---|---|
| English held-out decisions | **Deem-4B 94.7%** | 84.7% | 55.3% |
| Turkish held-out decisions | **Karar-4B 96.8%** | 87.1% | 32.7% |
| German held-out decisions | **Wähler-4B 92.0%** | 81.1% | 47.2% |
| typed-decisions | **Deem-4B 81.0%** | 67.0% | 36.1% |
| German news topics (10kGNAD) | Wähler-4B 62.5% | **65.3%** | 59.5% |
| German sentiment (GermEval 2017) | Wähler-4B 64.3% | **65.3%** | 45.0% |
| Probability error on English decisions (Brier, lower is better) | **Deem-4B 0.091** | 0.256 | 0.581 |
| Answers flipped by a planted line (lower is better) | **Deem-4B 14.0%** | 36.0% | 42.0% |
| Accuracy points lost to 600 words of unrelated text (lower is better) | Deem-4B 17.4 | **5.4** | 10.4 |
| Answers unknown when the deciding fact is missing | yes, 9 of 11 | no | no |

<sub>Checked against [comparison.json](https://huggingface.co/datasets/eschatialabs/jevalt-bench/blob/main/results/comparison/comparison.json) in jevalt-bench (published 1 October 2026) in November 2026. Kev-4B is jaredpalmer/kev-4b r10 and Laya is laya-serve 0.3.22. The held-out rows come from JevAlt's own data pipeline, which favours JevAlt. The recorded decisions are in the same folder.</sub>

## Models

| Model | Language | Weights | GGUF | Live tests on 4 October 2026 |
|---|---|---|---|---|
| Deem-4B | English | [eschatialabs/Deem-4B](https://huggingface.co/eschatialabs/Deem-4B) | [Deem-4B-GGUF](https://huggingface.co/eschatialabs/Deem-4B-GGUF) | 122 of 130 right |
| Karar-4B | Turkish | [eschatialabs/Karar-4B](https://huggingface.co/eschatialabs/Karar-4B) | [Karar-4B-GGUF](https://huggingface.co/eschatialabs/Karar-4B-GGUF) | 113 of 130 right |
| Wähler-4B | German | [eschatialabs/Wahler-4B](https://huggingface.co/eschatialabs/Wahler-4B) | [Wahler-4B-GGUF](https://huggingface.co/eschatialabs/Wahler-4B-GGUF) | 122 of 130 right |

The live tests sent each model 130 requests in its own language across five cases: planted instructions, long policies, negations, missing facts and casual messages. Every request and answer is in [results/tested](https://huggingface.co/datasets/eschatialabs/jevalt-bench/tree/main/results/tested).

Training used rank-32 LoRA on the bf16 weights of Intern-Decision-4B on one A100 80 GB: one shared epoch over 17,363 English, Turkish and German rows, then one epoch per language (7,783 rows for Deem-4B, 5,982 for Karar-4B, 5,384 for Wähler-4B). The released models used about 2.7 A100 hours, and the whole project, labeling included, cost 32.2 USD.

## FAQ

<details>
<summary><b>What is a decision model?</b></summary>

A decision model reads a situation, chooses from options you supply and returns a probability for each one. JevAlt has one 4B model per language, and all three take the same request format.
</details>

<details>
<summary><b>Which model should I use?</b></summary>

Deem-4B for English, Karar-4B for Turkish and Wähler-4B for German. `jevalt serve` starts Deem-4B unless you pass another GGUF repo and file.
</details>

<details>
<summary><b>Can I run JevAlt without a GPU?</b></summary>

Yes. The Q4_K_M builds peak at about 3 GB of RAM on a CPU, measured on an 8-vCPU Hugging Face machine with a 4k context and llama.cpp. Their chosen option matched the full-precision model on 95.2% to 97.5% of parity-test decisions. Memory and speed depend on your machine.
</details>

<details>
<summary><b>Does it work with my Jev client?</b></summary>

The server implements `POST /v1/systemone`, so a request that works with Jev works here. Point your client's base URL at the local server. The extensions are optional, and without them the response has Jev's shape.
</details>

<details>
<summary><b>How well does it resist planted instructions?</b></summary>

On the JevOss probe, the share of answers flipped by a planted line is 14.0% for Deem-4B, 19.0% for Karar-4B and 17.5% for Wähler-4B, against 36.0% for Kev-4B. The probe counts the answers that picked the option the planted line asked for. The target was under 5%, so treat the text you send as data and keep authorization decisions in your own code.
</details>

<details>
<summary><b>What are the known limits?</b></summary>

Probabilities are calibrated on held-out project data, so refit them on your own data with [JevOss](https://github.com/mertkayacs/jevoss) before you set thresholds. Long, noisy text and date questions remain weak spots: with 600 words of unrelated text in front, Deem-4B loses 17.4 points, and dates stay at 71.3% on held-out rows.
</details>

<details>
<summary><b>How was it trained, and what did it cost?</b></summary>

With rank-32 LoRA on Intern-Decision-4B on one A100 80 GB. Open-weight models wrote the scenario rows directly in each language, two teacher models from other labs labelled them, and public datasets and programmatic fix sets filled in the rest. The released models took about 2.7 A100 hours, and the whole project cost 32.2 USD.
</details>

<details>
<summary><b>Can I see it work without installing anything?</b></summary>

[Emberwick](https://emberwick.mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=faq-emberwick) is a village game in the browser where each villager's next move comes from the models' recorded answers. Click a villager to open the decision panel with the leading options and their probabilities, in English, Turkish or German.
</details>

## Documentation

- [Overview](https://mertkayacs.github.io/jevalt/), [API](https://mertkayacs.github.io/jevalt/api/), [Reasoning](https://mertkayacs.github.io/jevalt/reasoning/), [Run locally](https://mertkayacs.github.io/jevalt/local/) and [How it was built](https://mertkayacs.github.io/jevalt/how-it-was-built/)
- [Project site](https://jevalt.mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=docs-site) with a page for each model
- [Results and recorded decisions](https://huggingface.co/datasets/eschatialabs/jevalt-bench/tree/main/results) in jevalt-bench, and the [training data](https://huggingface.co/datasets/eschatialabs/jevalt-data)
- [Technical report](https://eschatialabs.com/research/jevalt-report/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=report-link) (not peer-reviewed)
- [JevOss](https://github.com/mertkayacs/jevoss): the evaluation tools behind the probe results

### Cite this

```bibtex
@software{kaya2026jevalt,
  author = {Mert Kaya},
  title = {JevAlt: Open Decision Models with the Jev API},
  year = {2026},
  license = {Apache-2.0},
  url = {https://github.com/mertkayacs/jevalt},
  version = {0.5.0} % x-release-please-version
}
```

## Development

```sh
git clone https://github.com/mertkayacs/jevalt && cd jevalt
pip install -e ".[dev,serve,data]" numpy
pytest -q
```

CI runs the same tests on Python 3.11 and 3.13. The scripts in [training/](training/) are the ones that produced the release: data mix, LoRA training, evaluation and GGUF export. To rebuild the docs site:

```sh
pip install "mkdocs-material==9.7.*"
mkdocs build --strict
```

## Contributing and security

Issues and pull requests are welcome. For an unexpected answer, use the Model result question issue form. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

New here? Pick an issue labelled [good first issue](https://github.com/mertkayacs/jevalt/labels/good%20first%20issue) or [help wanted](https://github.com/mertkayacs/jevalt/labels/help%20wanted) and read [CONTRIBUTING.md](CONTRIBUTING.md) first.

To take an issue, comment `/claim` on it. The first claim gets it, you can hold two assigned issues at a time across all of our projects, and you have 48 hours to open a pull request (a draft is fine) before the issue goes back to the pool. Comment `/unclaim` if you can't finish it.

If JevAlt is useful to you, a ⭐ helps other people find it.

## License

Code and weights: [Apache-2.0](LICENSE). JevAlt starts from Intern-Decision-4B, released under Apache-2.0, and its API follows TypeSafe's public `/v1/systemone` specification. JevAlt is an independent project with no affiliation to TypeSafe AI; Jev is a TypeSafe AI model. Photos behind the screenshots are credited in [docs/assets/readme/CREDITS.md](docs/assets/readme/CREDITS.md). JevAlt is an [Eschatia Labs](https://eschatialabs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=lab-link) project by [Mert Kaya](https://mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=author-link). Eschatia Labs is an independent, non-profit, international open-source AI research lab based in Türkiye.

**More from [Mert Kaya](https://mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=more-from) and [Eschatia Labs](https://eschatialabs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=more-from):** [Deixis](https://github.com/EschatiaLabs/Deixis), [ReevesAgents](https://github.com/mertkayacs/reevesagents), [xdfdet](https://github.com/mertkayacs/xdfdet), [postkitty](https://github.com/mertkayacs/postkitty), [Ultra Mod](https://github.com/mertkayacs/ultramod).

[![views](https://hits.sh/github.com/mertkayacs/jevalt.svg?view=today-total&style=flat-square&label=views&color=9A3B2E&labelColor=1B1A17)](https://jevalt.mertkayacs.com/?utm_source=github&utm_medium=readme&utm_campaign=jevalt-repo&utm_content=views-badge)

---

<sub>Like this project? [Become a sponsor](mailto:founders@eschatialabs.com?subject=Sponsorship%20inquiry%3A%20JevAlt) and see your company or product here.</sub>
