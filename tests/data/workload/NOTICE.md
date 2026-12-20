# Notice: data in this folder is CC BY 4.0, not Apache-2.0

Two files in this folder come from a public dataset. Its licence is
Creative Commons Attribution 4.0 International (CC BY 4.0). The licence of
the rest of this repository does not apply to them.

| File | What it is |
|---|---|
| `sessions-sample.jsonl` | 13 sessions of 2026-06-01 from the dataset. One change: the `message_metadata` list of each LLM call is removed. |
| `fleet-ghcp-sample-n8-s7.json` | Adapted material: a fleet file made from 8 of the 13 sessions. Token counts are capped and idle times are compressed, as its `scaling` object and `source.name` state. |
| `LICENSE.CC-BY-4.0.txt` | The licence text, as the publisher's repository holds it. |

Attribution: GitHub Copilot Coding Agent Traces 2026, published by
Microsoft Azure in the `Azure/AzurePublicDataset` repository,
<https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md>.
Licence: <https://creativecommons.org/licenses/by/4.0/>.

Cite: Liu, Qiu, Goiri, Fonseca, Bianchini and Choukse, "Agentic Coding in
the Wild: Characterizing GitHub Copilot Traces at Production Scale",
arXiv:2608.00101, 2026. The full citation is in
`benchmarks/trace_replay/ATTRIBUTION.md`.
