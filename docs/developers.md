# Notes for developers

## Parts

```
tenseries             command line: check, setup, download, service
install.sh            installer for the prebuilt release
build.sh, scripts/    toolchain, build, packaging
control/              front server (Python, standard library only)
  pe_control.py         API key, routing, request log, starts and watches the engines, settings
  catalog*.json         models, engines, options, recommended cards
  downloads.json        source, size and checksum of every model file
  web/                  monitor page
common/               kernels and HTTP server shared by the Muse engines
backends/
  muse_tp/              Muse on two sm_60 cards (P100, GP100), tensor parallel, 16-bit float matrix products
  muse_sm60/            Muse on one sm_60 card
  muse_sm61/            Muse on one sm_61 card (P6000, P40, 1080 Ti), 8-bit and 16-bit integer matrix products
  qwen4_sm61/           Qwen4 on one sm_61 card
  cascade_sm61/         Cascade 3 on one sm_61 card (Mamba-2, attention and MoE layers)
  nemo_sm61/            NemoChonk on one sm_61 card, with a part of the experts in RAM, computed by the processor (needs AVX2)
```

`sm_60` and `sm_61` are the two kinds of Pascal chips. The P100 kind (sm_60) is fast at 16-bit floats, all others (sm_61) are fast at 8-bit integers. Each engine is written for one kind.

## What is our own and what comes from llama.cpp

Tenseries is a standalone engine. The kernels and the whole run of the text model are its own code: attention, matrix products, reading prompts, writing answers, the shared context memory and the split over two cards. Context that does not fit on the card is moved to RAM in pages (`common/kvpager.hpp`, `common/tiermem.hpp`). The front server and the monitor page are own code too.

llama.cpp is linked as a library, unmodified, for the tokenizer, sampling and grammars, chat templates, server helpers and the image encoder. The engines read its GGUF files and include ggml's tables for the IQ formats.

## How it runs

The front server listens on one port. It starts one process per engine, each on its own local port with a random key, and sends each request to the engine that has the requested model. Engines never listen on the network.

An engine is a program in `bin/`:

- `pe-muse-tp`, `pe-muse-sm60`, `pe-muse-sm61`: `MODEL PORT POOL_TOKENS [MMPROJ]`
- `pe-qwen4-sm61`: `MODEL PORT POOL_TOKENS SLOTS [MMPROJ]`, with the n-gram file in the variable `PE_NGRAM`
- `pe-cascade-sm61`: `MODEL PORT POOL_TOKENS SLOTS`
- `pe-nemo-sm61`: `MODEL PORT POOL_TOKENS SLOTS [MMPROJ]`, with the chat template in the variable `PE_CHAT_TEMPLATE`. It counts which experts are used most (`~/.local/state/tenseries/`, or `PE_USAGE_FILE`) and puts those on the card at the next start

Video is decoded by the programs `ffmpeg` and `ffprobe` of the system, only through the two scripts in `bin/ffsafe/`. They allow nothing but video containers and WebP, and no other files or addresses. `PE_VIDEO_MAX_S` (default 600) limits the length, `PE_VIDEO_MAX_MB` (default 4096) the memory for the pictures of all requests together, and `PE_VIDEO_READ_S` (default 300) the time for reading one video.

Options are environment variables, listed in the catalog. Not in the catalog, for Cascade 3 only: `PE_HELPERS=1`, `PE_HELPERS_OF` and `PE_HELPERS_PORT` (cards that help to read long prompts; the front server sets them when the deployment has `"helpers": true`, and `CUDA_VISIBLE_DEVICES` then lists the helper cards after the own one) and `PE_GX` (experts with at most this many tokens use another kernel in short prompts, default 4, 0 = off). `GET /health` reports the state. SIGTERM ends the engine.

## API

All addresses except `/health`, `/monitor` and `/web/` need the key, as `Authorization: Bearer KEY` or `x-api-key: KEY`.

| Address | Purpose |
| --- | --- |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses` | OpenAI style |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic style |
| `/completion`, `/tokenize`, `/detokenize`, `/apply-template` | llama-server style |
| `/v1/models` | models that are ready |
| `/v1/status` | cards, engines, memory |
| `/api/requests`, `/api/settings`, `/api/deployments/ID/start`, `stop`, `restart` | used by the monitor page |

## Trying the front server without a card

`tests/run.sh` runs the installer, the setup and the server in a temporary folder with a stand-in for the driver and the engines. It needs no card and downloads no models.
