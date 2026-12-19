# Attribution: GitHub Copilot Coding Agent Traces 2026

The trace replay in this folder reads a public dataset. The dataset is not
part of this repository. `scripts/fetch_copilot_traces.sh` downloads it to
a folder outside the repository.

| | |
|---|---|
| Dataset | GitHub Copilot Coding Agent Traces 2026 (June 1 to 7, 2026, UTC) |
| Publisher | Microsoft Azure, in the `Azure/AzurePublicDataset` repository |
| Description | <https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md> |
| Release | <https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026> |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/> |
| Licence text | The `LICENSE` file of the publisher's repository. The fetch script saves it beside the data and checks its SHA-256. |

## Citation

The publisher asks for this citation:

```
@article{liu2026agentic,
  title={Agentic Coding in the Wild: Characterizing GitHub Copilot Traces at Production Scale},
  author={Liu, Banruo and Qiu, Haoran and Goiri, {\'I}{\~n}igo and Fonseca, Rodrigo and Bianchini, Ricardo and Choukse, Esha},
  journal={arXiv preprint arXiv:2608.00101},
  year={2026}
}
```

## Archives

Sizes and SHA-256 values are the ones the GitHub release API listed on
2026-12-18. The fetch script checks both before it unpacks an archive.

| Archive | Bytes | SHA-256 |
|---|---|---|
| `date.2026-06-01.tar.gz` | 594,479,134 | `cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9` |
| `date.2026-06-02.tar.gz` | 621,345,734 | `95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240` |
| `date.2026-06-03.tar.gz` | 618,403,924 | `622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0` |
| `date.2026-06-04.tar.gz` | 572,771,629 | `fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028` |
| `date.2026-06-05.tar.gz` | 548,375,182 | `ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50` |
| `date.2026-06-06.tar.gz` | 124,247,983 | `9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182` |
| `date.2026-06-07.tar.gz` | 139,262,550 | `8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c` |

The seven archives are 3,218,886,136 bytes together. The fetch script takes
two days by default (2026-06-01 and 2026-06-02, 1,215,824,868 bytes). The
windows start on the first day. The second day is needed because a session
that ends after midnight is in the next day's archive.

## What this repository holds from the dataset

- `tests/data/workload/sessions-sample.jsonl`: 13 sessions of
  2026-06-01, for the unit tests. Changes against the published records:
  the `message_metadata` list of each LLM call is removed, to keep the file
  small. Nothing else is changed. The same licence and citation apply.
- `tests/data/workload/fleet-ghcp-sample-n8-s7.json`: a fleet file made
  from 8 of these sessions (adapted material, see the next point).
- `tests/data/workload/NOTICE.md` and `LICENSE.CC-BY-4.0.txt` beside them:
  the notice and the licence text.
- Fleet files made by `benchmarks/trace_replay/convert.py` are adapted
  material: token counts are capped and idle times are compressed as the
  file's `scaling` object and `source.name` state. Each agent's
  `session_ref` is the session id in the dataset.

The dataset holds no source code, prompts, model output, file paths or user
identifiers. Session, turn and message ids are salted hashes made by the
publisher.
