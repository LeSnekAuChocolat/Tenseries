# Tenseries: LLM inference for NVIDIA Pascal GPUs

Run current large language models (LLMs) locally on NVIDIA Pascal cards. Cards such as the Tesla P100, the Quadro P6000 and the GeForce GTX 1080 Ti are from 2016 and 2017, but they still have plenty of memory and compute. Since I'm a proud owner of both archetypes of these cards of this generation, the sm_60 and sm_61, I decided to squeeze the most out of them, since in my opinion the world has left them behind for no reason. So what if they don't have tensor cores? I'll make them work their best anyway!

Tenseries is a standalone inference engine for Pascal GPUs, with its own CUDA kernels. It uses [llama.cpp](https://github.com/ggml-org/llama.cpp) as a library for tokenizing, sampling, chat templates and image encoding.

Four models run with it:

- **Qwen4 35B-A3B**: the all-rounder. Reads text, images and video.
- **Muse Glimmer 1.5 30B**: runs on every supported card. Reads text, images and video.
- **Nemotron Cascade 3 30B-A3B**: writes the fastest. Text only.
- **NemoChonk Nano 95B-A7B**: by far the biggest, with 95 billion parameters. Reads text and images. The card shares the work with your processor.

The cards come in two kinds, sm60 and sm61. In this README they are grouped by kind and memory:

| Group | Cards |
| --- | --- |
| **sm60 (16 GB)** | Tesla P100 16 GB, Quadro GP100 |
| **sm60 (12 GB)** | Tesla P100 12 GB |
| **sm61 (24 GB)** | Quadro P6000, Tesla P40 |
| **sm61 (16 GB)** | Quadro P5000 |
| **sm61 (12 GB)** | Titan X (Pascal), Titan Xp |
| **sm61 (11 GB)** | GeForce GTX 1080 Ti |

I own a P6000, a P100 16 GB and a GP100, so those are the tested cards. sm60 (12 GB) and sm61 (11 GB) were tested on these cards with limited memory. The other cards should work, but are not tested.

**About the speeds:** all speeds in this README are averages from my own system. Yours can be better or worse, depending on your RAM channels, processor and cooling.

What runs on which group, and how fast (tokens per second, without guessing):

| | sm61 (24 GB) | 2x sm60 (16 GB) | sm60 (16 GB) | sm61 (11 GB) |
| --- | --- | --- | --- | --- |
| **Qwen4** | reads 1590, writes 94, 4 together 197 | - | - | - |
| **Muse Glimmer** | reads 220, writes 26, 4 together 52 | **reads 445, writes 46, 4 together 97** | reads 240, writes 31, 4 together 57 | reads 220, writes 26, 3 together 27 |
| **Cascade 3** | reads 1760, writes 110, 4 together 252 | - | - | - |
| **NemoChonk** | reads 690, writes 40, 4 together 64 to 74 | - | - | - |

"-" means: not built yet. The goal is that every model runs on every combination of these cards. More numbers are under [Measured speeds](#measured-speeds).

You get:

- a server on your own computer that works with apps made for the OpenAI or Anthropic API
- several requests at the same time, and long contexts
- several agents with the same long system prompt: the shared part is read only once. With Muse Glimmer on one card, one of the conversations must still be short for that (up to about 1,000 tokens after the shared part)
- image input (all models except Cascade 3) and video input (Qwen4 and Muse Glimmer)
- a monitor page in the browser that shows the cards, the speed and every request

It is an early version. Currently Linux only, but a Windows release is also planned if enough people ask for it.

## Supported cards

| Group | Models |
| --- | --- |
| sm61 (24 GB) | Qwen4 35B-A3B, Muse Glimmer 1.5 30B, Nemotron Cascade 3 30B-A3B (text only) or NemoChonk Nano 95B-A7B |
| 2x sm60 (16 GB) | Muse Glimmer 1.5 30B, split over both cards |
| sm60 (16 GB), sm60 (12 GB) | Muse Glimmer 1.5 30B |
| sm61 (16 GB), sm61 (12 GB) | Muse Glimmer 1.5 30B |
| sm61 (11 GB) | Muse Glimmer 1.5 30B, up to 3 requests at the same time |

With more cards you can run one model on each group at the same time. If one of them is Cascade 3, an sm60 card with enough free memory can also help it to read long prompts, even while another model is loaded there. This is experimental and off by default; the setting is called `"helpers"`, see [Settings](docs/settings.md). On the smaller cards, the context that does not fit on the card goes to the RAM, so offloading is supported.

**Not supported:** cards with less than about 10.5 GB (GTX 1080, 1070 and so on), cards from other generations, Windows and macOS. I will eventually test if I can get acceptable speeds with 8GB cards of the same generation but that is not guaranteed.

**Not tested yet:** Currently only tested on my own barebones Ubuntu server 24.04. Reports and ideas are always appreciated, but as usual, try to think with your head before letting the AI decide what to write in the reports please. 

## What you need

- 64-bit Linux: Ubuntu 22.04, Debian 12, Fedora 36, or newer
- the NVIDIA driver, version 525 to 580 (580 is the last series for Pascal cards)
- enough memory (RAM), see the table below
- for Tesla cards: real cooling. They have no fan of their own, and the airflow of a normal case is **not** enough. They need an air duct with fans that push air straight through the card. My own setup is a 3D-printed duct with two 40 mm Delta fans (6000 rpm)
- free disk space: about 40 GB for Qwen4, about 17 GB for Muse Glimmer, about 19 GB for Cascade 3, about 30 GB for NemoChonk
- only for NemoChonk: a processor with AVX2 (Intel since about 2013, AMD since about 2015)
- only for video, and for images in the WebP format: the package `ffmpeg` (Ubuntu, Debian: `sudo apt install ffmpeg`)

No need for CUDA, a compiler or Docker.

### How much RAM

| What you run | Works from | Recommended | Why |
| --- | --- | --- | --- |
| Muse Glimmer on sm61 (24 GB) or 2x sm60 (16 GB) | 16 GB | 16 GB | the model fits on the cards; very long contexts can go to RAM, up to 8 GB if there is enough |
| Muse Glimmer on one smaller card | 16 GB | 32 GB | context that does not fit on the card goes to RAM, up to 8 GB |
| Cascade 3 | 16 GB, not tried | 32 GB | everything fits on the card; the RAM helps to load the 19 GB file faster |
| Qwen4 | 16 GB, but slower | 32 GB | its 22 GB table should fit into free memory; what does not fit is read from the disk. Context that does not fit on the card also goes to RAM |
| NemoChonk | 24 GB, calculated, not tried | 32 GB | about 10 GB of the model are in RAM; it does not start if too little memory is free |
| Qwen4 and Muse Glimmer at the same time | 32 GB, but slower | 48 GB, or 64 GB if Muse runs on a single small card | the needs of both add up |

Tenseries calculates before every start how much RAM a model can need in the worst case. If too little would stay free, it does not start and names the largest setting that fits.

Rule of thumb: a lot of VRAM and only Muse? 16 GB is fine. In all other cases, get at least 32 GB. The values are calculated from what the engines use on my computer with 54 GB; I have not tried smaller ones.

## Install

Open a terminal, copy this line into it and press Enter:

```sh
curl -fsSL https://github.com/LeSnekAuChocolat/Tenseries/releases/latest/download/install.sh -o install.sh && sh install.sh
```

The installer checks your computer, lets you choose a model that fits your cards, downloads it and starts it. If a download is interrupted, run `tenseries setup`: it continues where it stopped.

Everything goes into your home folder. The installer does not use `sudo`.

At the end you see the address of the monitor page, normally <http://127.0.0.1:18100/monitor>. The page asks for your API key. This command shows the key:

```sh
tenseries key
```

## First request

```sh
curl http://127.0.0.1:18100/v1/chat/completions \
  -H "Authorization: Bearer $(tenseries key)" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Write a haiku about old graphics cards."}]}'
```

## Connect an app

In apps that support the OpenAI API ("OpenAI compatible", "custom endpoint"), enter:

| Field | Value |
| --- | --- |
| Address (base URL) | `http://127.0.0.1:18100/v1` |
| API key | the output of `tenseries key` |
| Model | `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, `cascade-3-30b-a3b` or `nemochonk-nano-95b` |

Apps for the Anthropic API use the address `http://127.0.0.1:18100` without `/v1`, and the same key.

### Images and video

Images work as in the OpenAI API: a part `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` in the message. Video works the same way with `video_url`, for example `{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`. MP4, MOV, WebM, MKV and AVI are accepted, up to 10 minutes. Only the pictures are used, not the sound. Long videos in high resolution need a lot of memory: Muse Glimmer takes about 80 seconds of Full HD, Qwen4 more, because it makes the pictures smaller first. Qwen4 is also much faster with video: it answered most questions about our short test videos in 3 to 6 seconds. Muse Glimmer needed 13 to 36 seconds on one or two sm60 (16 GB) cards, and 24 to 72 on sm61 (24 GB). If several videos arrive at the same time, some of them wait.

### Other computers in the network

To use it from another computer, run `tenseries setup` again and answer yes to the network question. Then use the address of the computer with the cards instead of `127.0.0.1`. The connection is not encrypted, so do this only in a network you trust, and do not open the port to the internet.

## Commands

| Command | What it does |
| --- | --- |
| `tenseries setup` | choose another model or change the basic settings |
| `tenseries status` | show what is running |
| `tenseries start`, `stop`, `restart` | start or stop the server |
| `tenseries key` | show the API key |
| `tenseries logs` | show the last messages, useful when something fails |
| `tenseries autostart on` / `off` | start with the computer, or not |
| `tenseries update` | install the newest version |
| `tenseries uninstall` | remove it; asks before deleting models |

## Measured speeds

In tokens per second. "Reading" is the processing of your prompt, "writing" is the answer. They depend on the length of the context and on the temperature of the card.

My cards run with a lower power limit than they come with, so these numbers are not their full potential: 175 W for the GP100 (normally 235 W) and the P100 (normally 250 W), 225 W for the P6000 (normally 250 W). This applies to all measurements here, also to those of llama.cpp.

| Group and model | Reading | Writing, 1 request | Writing, 3 requests together | Writing, 4 requests together |
| --- | --- | --- | --- | --- |
| sm61 (24 GB), Qwen4 35B-A3B | 1600 (30,000-token prompt) | 90 to 94 with a short prompt, 86 after 30,000 tokens | 152 | 184 |
| sm61 (24 GB), Cascade 3 30B-A3B | 1760 (10,000-token prompt), 1330 (32,000) | 110 with a short prompt, 92 after 32,000 tokens | 216 | 252 |
| sm61 (24 GB), NemoChonk Nano 95B-A7B | 690 (7,900-token prompt), 650 (29,000) | 40 with a short prompt, 37 after 29,000 tokens | not measured | 64 to 74 |
| 2x sm60 (16 GB), Muse Glimmer 1.5 30B | 445 (6,400-token prompt), 425 (30,000) | 46 | 87 | 97 |
| sm61 (24 GB), Muse Glimmer 1.5 30B | 200 (35,000-token prompt) | 26 | 49 | 52 |
| sm60 (16 GB), Muse Glimmer 1.5 30B | 240 (8,000-token prompt) | 31 | 54 | 57 |
| sm61 (11 GB), Muse Glimmer 1.5 30B | 220 (8,000-token prompt) | 26 with a short prompt, 20 after 8,000 tokens | 27 | not possible, 3 at most |

**Several agents with the same long system prompt (Muse Glimmer):** with 8,900 shared tokens on 2x sm60 (16 GB), the second agent starts to answer after 0.3 seconds instead of 20, even if the first one has gone on with a long conversation. On one sm60 (16 GB) card it is 0.4 instead of 41 seconds, but only while one of the conversations is still short.

This also works when the agents start at the same moment: the first one reads the shared part, the others wait for it and copy it. Four agents with 4,000 shared tokens were all done after 13 instead of 33 seconds on 2x sm60 (16 GB), 24 seconds on one sm60 (16 GB) card and 26 on sm61 (24 GB).

With long contexts the smaller cards get slower, because more of the context is in RAM. On cards below 14 GB, images are processed by the CPU: one request with an image took 52 seconds (on my Xeon E5-2680 v3) instead of 12 on the GPU.

NemoChonk needs 90 seconds to start. It learns which parts of the model are used most and puts those on the card. Right after the very first start it therefore writes more slowly, 26 instead of 40 tokens per second in our test; after a few minutes of use it was at full speed. It remembers this for the next start.

The number of processor cores matters for NemoChonk. With the engine limited to 8 cores it wrote 29 tokens per second, with 4 cores 19 (one request, one run each, on the virtual machine we test on). A real small processor may behave differently.

After a start, Qwen4 first loads its n-gram table (22 GB) into free memory. That takes less than a minute from a fast SSD and longer from a hard disk. Until it is done, or if there is not enough free memory for all of it, Qwen4 writes more slowly. Put the model on an SSD if you have less than about 32 GB of memory, because the missing part is then read from the drive all the time. The monitor page shows the state.

### Even faster for agents and repeated text (Qwen4)

The setting "Guess the next words" lets Qwen4 guess up to three words ahead and check the guesses in the same step. The guesses come from the text so far and from a small trained helper (9 MB, included in the download, trained mostly on agent work with code). Wrong guesses are thrown away, so the answers do not get worse. The helper learned mostly from English text and code and some German, so these gain most. In other languages, for example Spanish, Chinese or Russian, it guesses right less often, so there is little or no extra speed there. Qwen4 notices that and then hardly guesses, so it does not get slower. A new installation has it switched on; after an update from version 0.2.0 or older it is off until you switch it on in the settings on the monitor page. Tokens per second, on a warm card:

| Text | Off | On |
| --- | --- | --- |
| Copying a list, one request | 86 | 168 |
| Agent-style tasks with code, one request (mean of 4) | 89 | 115 |
| The same, 2 requests together | 95 | 106 |
| The same, 3 requests together | 112 | 122 |
| The same, 4 requests together | 129 | 136 |
| Normal chat, one request (mean of 4) | 90 | 99 |
| Normal chat, 2 requests together | 136 | 141 |
| Normal chat, 3 or 4 requests together | 165 / 187 | 166 / 185 |

It works while up to three requests are writing; with four, it writes without guesses until one of them is done. It needs about 200 MB of card memory; a third of that is taken from the context memory (about 6,000 tokens).

### Even faster for agents and repeated text (Muse Glimmer)

Muse Glimmer has the same setting. Since version 0.5.0 it also has its own small trained helper (17 MB, included in the download); it needs about 15 MB of card memory. On sm60 cards it guesses while up to four requests are writing, on sm61 cards up to three. Like the helper of Qwen4, it learned mostly from English, code and some German; other languages gain little. A new installation has the setting switched on; after an update from a version that had it off, it stays off until you switch it on in the settings on the monitor page. Tokens per second of all requests together, off and on, on warm cards:

| Text | 2x sm60 (16 GB) | sm61 (24 GB) | sm60 (16 GB) |
| --- | --- | --- | --- |
| Agent-style tasks with code, one request | 43 → 61 | 24 → 36 | 28 → 40 |
| The same, 2 requests together | 60 → 82 | 36 → 45 | 39 → 51 |
| The same, 3 requests together | 74 → 97 | 43 → 49 | 47 → 59 |
| The same, 4 requests together | 80 → 101 | not measured | 50 → 62 |
| Normal answers, one request | 47 → 55 | 25 → 32 | 29 → 35 |
| Thinking, 2 requests together | 73 → 79 | 43 → 46 | 47 → 50 |
| Thinking, 3 requests together | 85 → 89 | 49 → 49 | 54 → 56 |
| Thinking, 4 requests together | 98 → 102 | not measured | 62 → 63 |

In this table, sm60 (16 GB) is the GP100; everywhere else it is the P100. These tasks suit guessing well; in real work the gain can be smaller.

The numbers with guessing were measured at temperature 0, where a model always takes the most likely word. At temperature 1, the value the makers of both models recommend, it guesses right a little less often. On sm61 (24 GB) we measured there, without and with guessing: Qwen4 87 → 107 for agent-style tasks and 90 → 98 for ordinary text with one request, 125 → 139 and 185 → 184 with 4 requests together; Muse Glimmer 24 → 35 and 25 → 30 with one request, 47 → 50 and 54 → 55 with 4.

### Even faster, slightly less exact

The numbers above are with the exact settings, which are the default. If you can live with a very small loss in accuracy, you can switch on more speed in the settings on the monitor page:

| Setting | Kind | What it brings |
| --- | --- | --- |
| 8-bit activations in prompt processing | sm61 | reads prompts faster: 1960 instead of 1590 tokens per second with Qwen4 (30,000-token prompt), 300 instead of 220 with Muse Glimmer (5,200 tokens). Writing speed stays the same |
| fp16 attention | sm60 | only for very long contexts: with 100,000 tokens on two cards, writes 5% faster (36 instead of 34.5 tokens per second), but reads 5% slower. No gain with short ones |

We have only checked the accuracy with short tests, so try them with your own work. Both can be switched off again at any time.

### Do the answers stay as good?

We gave the same questions to unmodified llama.cpp (b13793) and to Tenseries, both with their most accurate settings and the same model files, and found no loss of quality. Right answers to hard questions (maths, code, science, tasks with tools):

| Model | Questions | llama.cpp | Tenseries | Difference, 95% range |
| --- | --- | --- | --- | --- |
| Qwen4 | 499 | 75.4% | 77.4% | -0.5 to +4.5 points |
| Muse Glimmer | 299 | 81.9% | 82.9% | -1.6 to +3.6 points |
| Cascade 3 | 160 | 57.5% | 58.1% | -4.8 to +6.0 points |
| NemoChonk | 160 | 51.9% | 53.1% | -3.1 to +5.6 points |

The differences are small enough to be chance, so this does not mean that Tenseries answers better. It also does not prove that there is no loss at all: the last column shows how large one could still be. With 1,000 short questions per model, the two were between 0.8 points behind (Cascade 3) and 1.5 points ahead (Qwen4), also within chance. For Qwen4, Muse Glimmer and Cascade 3 we also compared the raw numbers with an exact calculation: Tenseries was closer to it than llama.cpp. For NemoChonk we could not check this.

### Compared with llama.cpp

Tokens per second, higher is better. Same cards, same model files, same prompts.

**About precision:** llama.cpp rounds the activations to 8 bits on sm61 cards. Tenseries works with 16 bits by default. That is more exact, but also more work for the card. You can set reading to llama.cpp's precision; both are shown below. When writing, Tenseries always uses the higher precision.

**About guessing:** guessing the next words is part of Tenseries and switched on in a new installation, so it is on in all tables here except the last one. It needs only a very small helper (9 MB for Qwen4, 17 MB for Muse Glimmer) and does not make the answers worse. llama.cpp can guess too, but it is off by default, and we left it off: its draft models take a lot of card memory, which is already scarce on these cards (for Muse Glimmer, the files alone are 1.6 to 3 GB). Just to make one fit, you would often have to give up context or move parts of the model to the RAM, which costs a lot of speed. Its simpler guessing without an extra model was not tested.

**Qwen4 on sm61 (24 GB), both with their default settings, Tenseries with guessing:**

| Test | llama.cpp | Tenseries | How much faster |
| --- | --- | --- | --- |
| reading 31,000 tokens, Tenseries set to llama.cpp's default precision (8 bits) | 660 | **1961** | 3.0x |
| reading 31,000 tokens, Tenseries at its own default: 16 bits, higher precision than llama.cpp | 660 | **1584** | 2.4x |
| writing text, 1 request | 51 | **102** | 2.0x |
| writing text, 4 requests together | 109 | **196** | 1.8x |
| agent work with code, 1 request | 49 | **115** | 2.3x |
| agent work with code, 4 requests together | 85 | **197** | 2.3x |

**Qwen4 on sm61 (24 GB), llama.cpp with the fastest settings we found (without its guessing), Tenseries with guessing:**

| Test | llama.cpp | Tenseries | How much faster |
| --- | --- | --- | --- |
| reading 31,000 tokens, Tenseries set to llama.cpp's default precision (8 bits) | 773 | **1961** | 2.5x |
| reading 31,000 tokens, Tenseries at its own default: 16 bits, higher precision than llama.cpp | 773 | **1584** | 2.0x |
| writing after that prompt (goes on with a list, easy to guess) | 40 | **126** | 3.1x |
| writing text, 1 request | 51 | **102** | 2.0x |
| writing text, 4 requests together | 108 | **196** | 1.8x |

**Muse Glimmer on 2x sm60 (16 GB), Tenseries with guessing:**

| Test | llama.cpp, default settings | llama.cpp, fastest settings we found | llama.cpp with P100 patches, fastest settings | Tenseries | How much faster |
| --- | --- | --- | --- | --- | --- |
| reading 5,200 tokens | 185 | 325 | 336 | **452** | 1.3x to 2.4x |
| writing text, 1 request | 13 | 21 | 26 | **52** | 2.0x to 4.1x |
| writing text, 4 requests together | 30 | 47 | 51 | **119** | 2.4x to 4.0x |
| agent work with code, 1 request | 13 | 20 | 26 | **63** | 2.5x to 4.9x |
| agent work with code, 4 requests together | 21 | 36 | 40 | **110** | 2.7x to 5.2x |

**Muse Glimmer on sm60 (16 GB), Tenseries with guessing:**

| Test | llama.cpp, default settings | llama.cpp, fastest settings we found | llama.cpp with P100 patches, fastest settings | Tenseries | How much faster |
| --- | --- | --- | --- | --- | --- |
| reading 5,200 tokens | 126 | 176 | 192 | **222** | 1.2x to 1.8x |
| writing text, 1 request | 13 | 12 | 18 | **34** | 1.9x to 2.7x |
| writing text, 4 requests together | 28 | 28 | 32 | **74** | 2.3x to 2.7x |
| agent work with code, 1 request | 11 | 11 | 16 | **42** | 2.6x to 3.7x |
| agent work with code, 4 requests together | 19 | 20 | 25 | **68** | 2.8x to 3.6x |

**On sm61 (24 GB), Tenseries without guessing** (older measurements; Cascade 3 has no guessing yet):

| Model | Test | llama.cpp | Tenseries |
| --- | --- | --- | --- |
| Cascade 3 | reading 8,192 tokens, Tenseries at its own default: 16 bits, higher precision than llama.cpp | 1594 | **1838** |
| | writing, 1 request | 83 | **110** |
| Muse Glimmer | reading 5,200 tokens, Tenseries set to llama.cpp's default precision (8 bits) | 267 | **300** |
| | reading 5,200 tokens, Tenseries at its own default: 16 bits, higher precision than llama.cpp | **267** | 220 |
| | writing, 1 request | 15.4 | **26** |
| | writing, 4 requests together | 36 | **52** |

How it was measured (December 2026): with llama.cpp b13793 and Tenseries 0.5.0 on warm cards, except for the last table. "Default settings" means: llama-server got only the model (and for Qwen4 its word table), Tenseries is a new installation (for the 8-bit row with that one option switched on and guessing off). The fastest settings for llama.cpp with Qwen4 were all layers on the card, flash attention, batches of 8,192 and 4,096 tokens, 4 threads and a context of 65,536 tokens shared by 4 requests. For Muse Glimmer, larger batches made the difference, and on two cards also sharing every layer between them (`--split-mode tensor`). With 4 requests, the number is the sum of their writing speeds. The agent answers were short, so those numbers are rougher.

The [patches](https://github.com/shinbunbun/llama-cpp-p100-patches) by shinbunbun are made for the P100, so we only show them for sm60 cards. They are made for llama.cpp v1.2.0, not for the newest version, and we used them unchanged with that version.

In the last table, reading with Muse Glimmer is also from b13793 and 0.5.0. The other numbers there are older, from llama.cpp b13604 and Tenseries 0.2.0; for Cascade 3, the llama.cpp numbers come from `llama-bench`. With 4 requests, our settings may have slowed llama.cpp down a little for Muse Glimmer there. For Qwen4, the n-gram table was in memory for both programs, for llama.cpp about 90% or more of it at the end. llama.cpp also runs on many other cards and with many other models; Tenseries does not.

## More

- [When something does not work](docs/troubleshooting.md)
- [Settings](docs/settings.md)
- [Building from source](docs/building.md)
- [Notes for developers](docs/developers.md)

## Licence

Copyright (c) 2026 LeSnekAuChocolat and the Tenseries devs.

Tenseries is open source under the [Mozilla Public License 2.0](LICENSE) (MPL 2.0). In short: you may use, change, share and sell it. If you pass on a version with changes to our files, you must make the source code of these files available under the same licence. The licence text is what counts, not this summary.

**Did you improve something? Please send it back as a pull request**, so that everyone with an old card benefits.

This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/. This notice applies to all files in this repository. The source code of the prebuilt release is at https://github.com/LeSnekAuChocolat/Tenseries.

Parts by others and their licences are listed in [THIRD_PARTY.md](THIRD_PARTY.md). The models are not part of this project; each has its own licence (Qwen4 and Muse Glimmer: Apache-2.0, Cascade 3: OpenMDW-1.1, NemoChonk: Mistral 5 Ecosystem Open-Weight License). The NemoChonk licence is free for most people, but companies with more than 1 billion US dollars of revenue and services that host models for others need a separate licence from Mistral.
