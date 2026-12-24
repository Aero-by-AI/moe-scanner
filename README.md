# moe-scanner

Look inside every expert of a mixture-of-experts model without loading the model.

It reads the GGUF file straight from disk, on the CPU, and writes a card for each expert: which words it pushes for, which experts resemble it, how its weights are distributed and how well they would take another quantization. No GPU, no inference engine, and the model file is never written.

## Run it

Python 3 with numpy, `gguf` and Pillow. Tested on Linux and Windows 11 with Python 3.14; not tested on macOS.

```
pip install -r requirements.txt
python moe_scanner.py scan /path/to/MODEL-00001-of-00004.gguf --out scans/my-model
python moe_scanner.py show scans/my-model
```

For a split GGUF give any one part; the others are found by name. The scan resumes where it stopped: each finished layer is saved on its own.

On a 32-thread machine, the weights pass over a 111 GB model with 48 layers and 24,576 experts took 133 seconds, with a peak of about 0.5 GB per process. The word signature and the SHA-256 of the files come on top of that. To start small, scan a few layers with `--layers 0,1,2`, or skip the checksum with `--no-hash`.

## Commands

| Command | What it gives |
| --- | --- |
| `show FOLDER` | one line per layer: rank of the writes, router keys, similarity between experts |
| `show FOLDER --layer 12 --expert 345` | the card of one expert, with the words at both ends of its main directions |
| `show FOLDER --outliers 30` | the experts furthest from the pattern of their own layer |
| `show FOLDER --dist` | how the weights are distributed, per layer |
| `show FOLDER --quant` | simulated INT8, INT4 and FP8, signal to noise in dB |
| `panel FOLDER` | one image per measure, layer by expert, in `FOLDER/panels` |
| `check FOLDER` | recomputes a few experts another way and compares |
| `check FOLDER --hash` | says whether the model files are still the ones that were scanned |

`python moe_scanner.py scan --help` lists the options for processes, threads and memory.

## What it measures

- **What an expert writes.** The matrix that writes back into the model (`ffn_down_exps`) is reduced to its main directions. A low stable rank means the expert writes mostly in a few directions.
- **Words.** Each main direction is multiplied by the output matrix, which gives the tokens it raises and the tokens it lowers. Which end is "+" is arbitrary.
- **Router keys.** Cosine between the keys that choose the experts (`ffn_gate_inp`), and whether experts with similar keys also write in similar directions.
- **Outliers.** Distance from the median of the layer, in robust deviations (median absolute deviation).
- **Another quantization.** Signal to noise if the weights in the file were rounded to INT8, INT4 or FP8.

## What it does not tell you

- The words assume the write goes straight to the output matrix. Everything the later layers do to it is ignored, so read them as a hint, not as what the expert does.
- An outlier is unusual, not necessarily important. Nothing here is run through the model.
- The quantization numbers start from the weights already in the file. They do not measure the damage of the quantization the file already has.

Dense models also go through the scan: each layer then counts as a single expert, so the comparisons between experts and the images are left out.

## Test

```
python test_moe_scanner.py
```

Builds a tiny random model with one planted outlier, runs every command on it and checks that the outlier is found.

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)
