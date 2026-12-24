# Building from source

You need this only if you want to change the engines. You need a 64-bit Linux and about 6 GB of disk space. A card is not needed for building.

```sh
sudo apt-get install git curl cmake make binutils xz-utils zstd python3     # Ubuntu, Debian
git clone https://github.com/LeSnekAuChocolat/Tenseries.git
cd Tenseries
./build.sh
./tenseries setup
```

`sudo` is only used here to install the listed packages.

`build.sh` first runs `scripts/toolchain.sh`, which downloads into the folder `.toolchain`:

- the CUDA 12.8 compiler and libraries from NVIDIA (their [licence](https://docs.nvidia.com/cuda/eula/) applies)
- the compiler and C library of Ubuntu 22.04, so that the programs also run on older systems
- llama.cpp, version b13604

Nothing is installed on your system. To build only one engine, add its name: `./build.sh qwen4_sm61`. To use fewer cores: `JOBS=4 ./build.sh`. The messages of the compilers are in `obj/`.

**Keep llama.cpp at b13604.** `common/server.cpp` depends on the layout of a private structure of llama.cpp. Another version may compile and still give wrong results.

## Making a release

```sh
./build.sh && scripts/package.sh
```

This writes the archive, its checksum and the installer to `dist/`. All three belong into the same release. To test the installer with a local archive:

```sh
TENSERIES_PACKAGE=dist/tenseries-linux-x86_64.tar.xz sh dist/install.sh
```
