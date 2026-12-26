# Settings

Most settings are on the monitor page under "Settings". Each one has a short explanation there. A change is used after the engine restarts; the page offers that.

## The ones that matter most

| Setting | What it does |
| --- | --- |
| Context memory (tokens) | Memory for conversations, shared by all requests. Lower it when the card runs out of memory. For Qwen4, 100,000 tokens take about 1.1 GB, for Cascade 3 about 0.6 GB, for NemoChonk about 1.0 GB. |
| Max tokens per request | Stops one request from taking all of the context memory. |
| RAM for context that does not fit (Qwen4: RAM for idle agents), in GB | How much of the computer's memory may hold context that does not fit on the card. Muse uses up to 8 GB of it if needed, Qwen4 none unless you change it. |
| Decode share | What happens when one request sends a long prompt while others are writing. Higher: the others slow down less, the new prompt takes longer. |
| 8-bit activations | Reads prompts faster with slightly rougher math (P6000, P40, 1080 Ti). Off by default. |
| Card memory for experts, in GB (Cascade 3) | Experimental. Keeps only a part of the model on the card and the rest in RAM (up to 16.5 GB). This frees card memory, but reading and writing get slower. Empty: everything on the card. |
| fp16 attention | Writes a little faster with very long contexts, but reads a little slower, with slightly rougher math (P100, GP100). Off by default. |

## Cascade 3: let an idle P100 or GP100 help (experimental)

If the computer also has a P100 or GP100, it can take over part of the work while Cascade 3 reads long prompts. In our test, a GP100 with Muse Glimmer loaded on it made reading 26% faster with 60,000 tokens and 37% faster with 100,000. Prompts below about 6,000 tokens and writing stay the same.

It is off by default. To switch it on, open `~/.config/tenseries/config.json`, add `"helpers": true` to the entry of Cascade 3 and run `tenseries restart`.

- A card only helps if at least 2,000 MB of its memory are free after its own model has loaded. With Muse on a P100 that is usually not the case.
- While the other model is answering, Cascade works alone from its next step on. An answer that starts in the middle of a step can take a little longer: up to 0.5 seconds more in our test.
- The memory is given back after 30 seconds without a long prompt.
- After a start of the computer, Cascade 3 is started last, so that it sees how much room the other cards have. This order is not tested with a real restart yet. If `tenseries logs` says "helper cards none", restart Cascade 3 on the monitor page.

## Basic settings

These are set with `tenseries setup`. Run it again to change them; it keeps the rest.

| Option | What it does |
| --- | --- |
| `--model NAME` | choose the model; `tenseries models` lists the names |
| `--models-dir FOLDER` | where new model files are stored |
| `--have FOLDER` | use model files you already have |
| `--no-download` | stop if model files are missing, instead of downloading them |
| `--port NUMBER` | port of the server, 18100 if not set. The engines use the ports after it, on this computer only. |
| `--yes` | ask nothing and take the recommended answers. The server is then only reachable from this computer; add `--network` to change that. |

## Files

| Place | Content |
| --- | --- |
| `~/.config/tenseries/api_key` | the API key. To change it, write another text of your choice into the file and run `tenseries restart`. |
| `~/.config/tenseries/config.json` | which model runs on which card, and the engine settings |
| `~/.config/tenseries/settings.json` | port, network access, model folder |
| `~/.config/tenseries/logs/` | messages of the engines |
| `~/.local/share/tenseries/app/` | the program |
| `~/.local/share/tenseries/models/` | the models |

The last 100 requests, with their text, are kept in memory for the monitor page. They are not written to disk and are gone after a restart. tenseries sends nothing to the internet, apart from the downloads you start.
