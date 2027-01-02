# MultiDems 2027

Submission by the **IRIT-D(r)E(a)MS team** for the [MultiDems shared task](https://github.com/SalimHFX/Multidems).

The system uses citizen proposals and votes to write an English summary of up to 250 words. It selects 18 representative proposals, groups related proposals using their text and voting patterns, and combines the group summaries.

## Setup

Install Git, Bash, Python 3, curl, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download).

If Ollama is not already running, start it in a separate terminal and leave it running.

```bash
ollama serve
```

Clone the repository and run setup once with internet access.

```bash
git clone https://github.com/juano-/multidems-final.git
cd multidems-final
bash setup.sh
```

Setup creates a Python 3.13 environment and downloads Qwen3-Embedding-0.6B and Qwen3-VL-8B-Instruct. Both models run locally.

## Summarise a discussion

Run `bash summarise.sh DATA_DIR OUTPUT_FILE` from the repository root. The input directory must contain `proposals_en.csv` and `participants_proposals_matrix.csv`.

For example, download the Eurhope discussion and generate a summary.

```bash
mkdir -p data/eurhope
base=https://raw.githubusercontent.com/SalimHFX/Multidems/master/data/eurhope
curl -fsSL "$base/proposals_en.csv" -o data/eurhope/proposals_en.csv
curl -fsSL "$base/participants_proposals_matrix.csv" -o data/eurhope/participants_proposals_matrix.csv

bash summarise.sh data/eurhope outputs/eurhope/summary.txt
cat outputs/eurhope/summary.txt
```

The output is a plain text file. If a step fails, check `logs/setup.log` or the `pipeline.log` path printed in the terminal.
