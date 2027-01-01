<p align="center"><img src="docs/banner.svg" alt="moe-scanner: look inside every expert of a mixture-of-experts model" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-3a7bd5">
<img alt="format: GGUF" src="https://img.shields.io/badge/format-GGUF-5fd0ff">
<img alt="no GPU needed" src="https://img.shields.io/badge/GPU-not%20needed-5fe08a">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**moe-scanner** looks inside every expert of a mixture-of-experts model without loading the model. It reads the GGUF file straight from disk, on the CPU, and writes a card for each expert: which words it pushes for, which experts resemble it, how its weights are distributed and how well they would take another quantization. The model file is never written.

<p align="center"><img src="docs/words-by-layer.svg" alt="Bar chart: share of experts of Qwen4-35B-A3B with a clear word signature, by layer" width="100%"></p>
<p align="center"><sub>A scan of Qwen4-35B-A3B: in the first layers few experts point at a clear word, near the output more than three out of four do.</sub></p>

[What a scan finds](#what-a-scan-finds) · [Quick start](#quick-start) · [Commands](#commands) · [How it works](#how-it-works) · [Limits](#limits) · [Credits](#credits)

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Why

A mixture-of-experts model can have tens of thousands of experts, and the file says nothing about any of them. Running the model shows a few at a time. Reading the weights shows all of them.

- **Light:** a 49 GB model with 10,240 experts took 5 minutes on a 32-thread machine, words and simulated quantization included, checksum not, with a peak of about 0.9 GB per process.
- **No GPU and no inference engine:** Python, numpy and the file are enough.
- **Checkable:** `check` recomputes a few experts another way and compares.

## What a scan finds

Everything below comes from one scan of Qwen4-35B-A3B (Q8_0, 40 layers, 256 experts per layer).

### Experts with a subject

Each expert writes into the model along many directions, and each direction raises some tokens. For some experts, the tokens of the strongest direction share an obvious subject:

| Layer | Expert | Tokens at one end of its main direction |
|---|---|---|
| 31 | 148 | yellow, blue, green, purple, grey, orange |
| 35 | 234 | July, March, April, October, September, February |
| 39 | 217 | Swedish, Indonesian, Danish, Romanian, Norwegian, Finnish |
| 29 | 229 | Europe, Canada, Australia, England, Germany, France |
| 36 | 67 | oxygen, sulfur, hydrogen, magnesium, chlorine, zinc |
| 37 | 235 | eye, bone, skin, heart, knee, shoulder |
| 37 | 148 | four, seven, thirteen, eight, six, twelve |

These were picked by hand because they are easy to read. Repeats of the same word and tokens off the subject were left out. Even the strongest direction holds only about 1% of what an expert writes, so this is a glimpse of it, not a full description.

### Who writes a word

The other way around: give a word and get the experts that push for it. ` July` is in 19 lists, and in layer 31 one expert holds the same month in several languages:

```
python moe_scanner.py show scans/qwen4 --word " July"

  layer 35 expert 234 direction 1+ place  1: ' July'  ' March'  ' April'  ' October'  ' September'  ...
  layer 31 expert 100 direction 2- place  1: ' July'  '七月'  'July'  ' julho'  ' seven'  '7'  ' июля'  '七'
```

### The last layers speak in words

Most experts are not that clear, and in the first layers few are. From layer 32 on, more than three out of four point at some token more sharply than random directions do (the chart at the top).

### Experts that stand out

559 of the 10,240 experts are far from the pattern of their own layer in at least one of 14 measures. `panel` draws one image per measure, so they show up as dark cells:

<p align="center"><img src="docs/panel.png" alt="Panel made by the program: one row per layer, one cell per expert, coloured by the distance from the layer median" width="100%"></p>

### Layers that repeat

`show` also compares the router keys of different layers. In Qwen4 only neighboring layers look alike (at most 0.56 median cosine, layers 22 and 23). An earlier scan, of Qwen3.8 Flash-Next, found something else: layers 24 to 39 choose their experts with almost the same keys as the layer 16 places before each of them. [llm-mri](https://github.com/adamczykpiotr/llm-mri) reported it first; we measured it again, on a copy of the model abliterated by Huihui.ai.

<p align="center"><img src="docs/router-keys.svg" alt="Heatmap of router keys of Qwen3.8 Flash-Next: layers 8 to 23 match layers 24 to 39" width="100%"></p>

## Quick start

You need Python 3. Tested on Linux and Windows 11 with Python 3.14; not tested on macOS.

```
git clone https://github.com/Aero-by-AI/moe-scanner
cd moe-scanner
pip install -r requirements.txt
python moe_scanner.py scan /path/to/MODEL-00001-of-00004.gguf --out scans/my-model
python moe_scanner.py show scans/my-model
```

For a split GGUF give any one part; the others are found by name. The scan resumes where it stopped: each finished layer is saved on its own.

The word signature and the SHA-256 of the files take extra time on top of the pass over the weights. To start small, scan a few layers with `--layers 0,1,2`, or skip the checksum with `--no-hash`. `python moe_scanner.py scan --help` lists the options for processes, threads and memory.

## Commands

| Command | What it gives |
|---|---|
| `show FOLDER` | One line per layer: rank of the writes, router keys, similarity between experts. |
| `show FOLDER --layer 12 --expert 345` | The card of one expert, with the words at both ends of its main directions. |
| `show FOLDER --word " July"` | The experts that have a word among the most written ones: the exact token, with its space, or its number. |
| `show FOLDER --outliers 30` | The experts furthest from the pattern of their own layer. |
| `show FOLDER --dist` | How the weights are distributed, per layer. |
| `show FOLDER --quant` | Simulated INT8, INT4 and FP8, signal to noise in dB. |
| `panel FOLDER` | One image per measure, layer by expert, in `FOLDER/panels`. |
| `check FOLDER` | Recomputes a few experts another way and compares. |
| `check FOLDER --hash` | Says whether the model files are still the ones that were scanned. |

<details>
<summary><b>What a card looks like</b></summary>

`python moe_scanner.py show scans/qwen4 --layer 35 --expert 234`, with the long lines cut:

```
layer 35, expert 234 of 256
  stable rank 84.34, effective rank 386.2, norm 27.724
  kurtosis 0.841, peak ratio 22.3, row peak 4.10, column peak 3.30, 884.1 per million beyond 4 deviations
  signal/noise if quantized again: INT8 41.57 dB, INT4 17.69 dB, FP8 31.53 dB
  most similar key: expert 248 (cosine 0.635); 133 keys with cosine above 0.5
  most similar write: expert 39 (|cos| 0.104); with the key neighbor: |cos| 0.080
  direction 1 (1.19% of the energy)
    +  ' July'(23.3)  ' March'(22.9)  ' April'(22.9)  ' October'(22.5)  ' September'(22.5)  ...
  direction 2 (0.85% of the energy)
    +  ' '(13.9)  '1'(9.0)  '7'(7.6)  '8'(7.5)  '3'(7.0)  '9'(6.9)  ...
    -  ' December'(-9.7)  'December'(-9.3)  ' October'(-9.2)  ' November'(-8.9)  ...
```

The number after each token is how far it sits from the average token, in standard deviations.
</details>

## How it works

<p align="center"><img src="docs/how-it-works.svg" alt="Diagram: from the GGUF file to a card for each expert" width="100%"></p>

- **What an expert writes.** The matrix that writes back into the model (`ffn_down_exps`) is reduced to its main directions. A low stable rank means the expert writes mostly in a few directions.
- **Words.** Each main direction is multiplied by the output matrix, which gives the tokens it raises and the tokens it lowers. Which end is "+" is arbitrary.
- **Router keys.** Cosine between the keys that choose the experts (`ffn_gate_inp`), and whether experts with similar keys also write in similar directions.
- **Outliers.** Distance from the median of the layer, in robust deviations (median absolute deviation). The count above uses more than 6.
- **Another quantization.** Signal to noise if the weights in the file were rounded to INT8, INT4 or FP8.

## Limits

- **Words are a hint, not what the expert does.** They assume the write goes straight to the output matrix, and ignore everything the later layers do to it.
- **Unusual is not the same as important.** Nothing here is run through the model.
- **The quantization numbers start from the weights already in the file.** They do not measure the damage of the quantization the file already has.
- **Dense models** also go through the scan, but each layer counts as a single expert, so the comparisons between experts and the images are left out.

<details>
<summary><b>Run the test</b></summary>

```
python test_moe_scanner.py
```

Builds a tiny random model with one planted outlier, runs every command on it and checks that the outlier is found.
</details>

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**moe-scanner** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). These parts are our own work:

| Tool | What it does |
| --- | --- |
| Scanner | Goes through every expert of a GGUF model straight from disk, and resumes where it stopped. |
| Who writes a word | Give a token and get every expert that has it among its most written ones. |
| Expert card | One card per expert: words, most similar experts, and its place in the layer. |
| Words by layer | Compares the words of each expert with random directions, to tell a clear signature from chance. |
| Router and write, side by side | Checks whether experts with similar keys also write in similar directions. |
| `check` | Recomputes a few experts another way and compares. |
| Test with a planted outlier | Builds a tiny model with one odd expert and checks that the scanner finds it. |

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

The code is our own; no third-party file was copied.

| Here | From | License |
| --- | --- | --- |
| The repeated layers of Flash-Next | [adamczykpiotr/llm-mri](https://github.com/adamczykpiotr/llm-mri) reported them first. We measured the router keys again, from the weights in our file. | none declared |
| `--dist`, `--outliers`, `--quant`, `panel` and the checksum | [Saga-AI-Labs/weight-atlas](https://github.com/Saga-AI-Labs/weight-atlas): the idea only, our own code | AGPL-3.0 |
| Reading weights as words | a known technique, described in [Analyzing Transformers in Embedding Space](https://arxiv.org/abs/2209.02535) | paper |
| Decoding the quantized weights | the [`gguf` package](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) of llama.cpp | MIT |
| The model scanned here | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by Qwen, converted to GGUF | Apache-2.0 |
| The earlier scan | [Qwen3.8 Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen, in the [GGUF by Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), altered by [Huihui.ai](https://huggingface.co/huihui-ai) (abliterated) | qwen-community-1.0 |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **27 Dec 2026:** License changed to MIT. Fixed: a matrix with no energy has rank zero and no write direction.
- **26 Dec 2026:** Search by word, and a new scan of Qwen4.
- **24 Dec 2026:** First public version.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
