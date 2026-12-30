# Parts by others

Tenseries itself is under the Mozilla Public License 2.0 (see [LICENSE](LICENSE)). The following parts are not covered by it and keep their own licences. In the prebuilt release, the full licence texts are in the folder `licenses/`.

| Part | Licence | Use |
| --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | MIT, Copyright (c) 2023-2026 The ggml authors | linked into the engines: tokenizer, sampling, chat templates, server helpers, image encoder. The engines also use its quantization formats and tables. |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | MIT | HTTP server, part of the llama.cpp source |
| [nlohmann/json](https://github.com/nlohmann/json) | MIT | JSON, part of the llama.cpp source |
| [Wuffs](https://github.com/google/wuffs) | see `licenses/` | image decoding, part of the llama.cpp source |
| [xxHash](https://github.com/Cyan4973/xxHash) | BSD 2-Clause | hashing, part of the llama.cpp source |
| rotate-bits | see `licenses/` | hashing, part of the llama.cpp source |
| sha1 by Steve Reid, sha256 by Igor Pavlov, [subprocess.h](https://github.com/sheredom/subprocess.h), [miniaudio](https://github.com/mackron/miniaudio) | public domain | part of the llama.cpp source |
| CUDA runtime, cuBLAS (NVIDIA) | [CUDA EULA](https://docs.nvidia.com/cuda/eula/) | included unmodified in the prebuilt release. **Not free software**; these files may only be used together with Tenseries under NVIDIA's terms. |

## Credits

- [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) (MIT) and [RYMATKR/p100-ternary-swar](https://github.com/RYMATKR/p100-ternary-swar) (MIT or Apache-2.0): published findings about the P100 that were used in the design.
- [Strata](https://github.com/Niko1221/Strata) (MIT): layout idea for the monitor page.

## Trained helpers

The small helpers of "Guess the next words" (folder `heads/` of the release) were trained by us on answers that Qwen4 and Muse Glimmer wrote themselves. The prompts for these answers were selected from these public sets; the sets themselves are not included. The first eight were used for both helpers, the others only for the one of Qwen4.

| Prompts from | Licence |
| --- | --- |
| [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | ODC-BY 1.0 |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Apache-2.0 |
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Apache-2.0 |
| [agentica-org/DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) | MIT |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | MIT |
| [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | ODC-BY 1.0 |
| [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp) | CC-BY-4.0 |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Apache-2.0 |
| [nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1) | CC-BY-4.0 |
| [nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1) | CC-BY-4.0 |
| [nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1) | CC-BY-4.0 |
| [nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1) | CC-BY-4.0 |
| [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Apache-2.0 |
| [mkenfenheuer/homeassistant-tool-calling](https://huggingface.co/datasets/mkenfenheuer/homeassistant-tool-calling) | CC-BY-4.0 |
| [flozi00/german-function-calling](https://huggingface.co/datasets/flozi00/german-function-calling) | Apache-2.0 |
| [m-a-p/CodeFeedback-Filtered-Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) | Apache-2.0 |

## llama.cpp licence text

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
