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
