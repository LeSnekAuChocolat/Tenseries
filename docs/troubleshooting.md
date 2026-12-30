# When something does not work

Two commands help with most problems:

```sh
tenseries check     # can this computer run it?
tenseries logs      # what did the server say last?
```

## The installer

**"The NVIDIA driver is not installed or does not answer."**
On Ubuntu and Mint, open "Additional Drivers" (Mint: "Driver Manager"), choose version 580 or 535, and restart the computer. On other systems, follow the guide of your distribution. Do not install version 590 or newer: it no longer supports Pascal cards. Afterwards the command `nvidia-smi` must show your card.

**`tenseries`: command not found.**
Open a new terminal. If that does not help, use `~/.local/bin/tenseries` instead of `tenseries`.

**The download stops or is slow.**
Run `tenseries setup` again. It continues where it stopped.

**There is not enough space.**
Put the models on another disk: `tenseries setup --models-dir /path/on/the/other/disk`

**I already have the model files.**
Run `tenseries setup --have /folder/with/the/files`. They stay where they are. Only the exact files that tenseries was made for work; they are checked with a checksum, which takes a few minutes.

**The Qwen4 file is called "00001-of-00002". Where is the second part?**
The second part is the n-gram table, which has its own name (`...-ngram-Q8_0.gguf`). `tenseries setup` downloads both. Nothing is missing.

**Cascade 3 does not accept images.**
The model only reads text. Use one of the other models for images.

**Video or WebP images are refused.**
Install the package `ffmpeg` (`sudo apt install ffmpeg`). If the message says that the length of the video is unknown, convert it to MP4 first: `ffmpeg -i video.webm video.mp4`. If it says that the video is too large, make it shorter or smaller, for example `ffmpeg -i video.mp4 -vf scale=-2:480 small.mp4`.

**NemoChonk is not offered in the setup.**
It needs a 24 GB card and a processor with AVX2. `grep -c avx2 /proc/cpuinfo` shows 0 if the processor does not have it.

**NemoChonk does not start, or runs out of card memory.**
It fills a 24 GB card almost completely, only about 300 MB stay free. Connect the monitor to another card or to the mainboard, and close programs that use the card. If other programs must use the same card, raise "Video memory kept free" in the settings. NemoChonk then keeps less of the model on the card and gets slightly slower.

## Helper cards for Cascade 3

**The idle P100 or GP100 does not help.**
It needs `"helpers": true` in the entry of Cascade 3 in `config.json`, at least 2,000 MB of free memory on that card, and a prompt of more than about 6,000 tokens. The log says at the start of the engine which cards were chosen. See [Settings](settings.md).

## Cards

**A Tesla P40 or P6000 "reports less than 24 GB".**
Error correction (ECC) is probably on and takes a part of the memory. Muse Glimmer still works, Qwen4 and Cascade 3 do not fit. Turn it off with `sudo nvidia-smi -i 0 -e 0` (use the number of your card instead of `0`), restart the computer and run `tenseries setup`. This command needs `sudo` because it changes a setting stored in the card.

**"has too little memory".**
The smallest model needs a card with about 10.5 GB (12 GB for the P100 kind). It cannot be spread over several small cards.

**It is slow on a 1080 Ti or another 11 or 12 GB card.**
The model just fits. When the desktop or a browser uses the same card, parts of the model move to RAM and it gets much slower. Connect the monitor to another card or to the mainboard if you can, and close programs that use the card. A request with an image can take about a minute, because the computer's processor handles the image.

**Muse Glimmer on two cards: "card-to-card copies OFF" in the log.**
At every start the program copies test data directly from card to card and compares it. On some computers these copies arrive with errors, mostly when the IOMMU (a memory protection of the mainboard) is on. The program then copies through RAM instead: the answers are right, but it is a little slower. To get the direct copies back, start Linux with the kernel option `iommu=pt`, or turn the IOMMU off in the BIOS if you do not need it for virtual machines. The same helps if the start hangs before this line appears in the log.

**The card gets very hot.**
Tesla cards have no fan of their own, and the airflow of a normal case is not enough. They need an air duct with fans that push air straight through the card, for example a 3D-printed duct with two strong 40 mm fans. Watch the temperature on the monitor page. You can limit the power, for example to 180 W: `sudo nvidia-smi -i 0 -pl 180`. It is reset at every restart of the computer.

## Starting

**"not started: worst case ... GB".**
Before every start, Tenseries adds up how much memory (RAM) the model can need in the worst case, including context in RAM and video frames. If too little would stay free for the rest of the computer (a quarter of the memory, at least 3 and at most 6 GB), it does not start. Close other programs, or set a smaller value for the context in RAM; the message names the largest one that fits. It tries again by itself every minute.

**"could not start" with "out of memory".**
Something else is using the card, often the desktop or another AI program. `nvidia-smi` lists the programs. Close them, or lower "context memory" on the settings page of the monitor and restart the engine.

**"not started: ... GB RAM available".**
Too little free memory (RAM). Close other programs.

**"port ... is used by another program".**
Choose another one: `tenseries setup --port 18200`

**The server stops when I log out.**
Run `tenseries autostart on`.

**Qwen4 writes slowly.**
Qwen4 reads a 22 GB table from memory (RAM) for every token. After each start the table is loaded from the disk; until that is done, answers are written more slowly. This takes less than a minute on a fast SSD and several minutes on a hard disk. `tenseries status` and the monitor page show whether it is still loading, or whether there is not enough free memory for all of it. In that case, close other programs. About 24 GB must be free after the model has started.

## Asking for help

Open an issue and add the output of `tenseries check` and `tenseries logs`. Read the text before you post it. The API key is not in it. The monitor page shows your prompts, so be careful with screenshots.
