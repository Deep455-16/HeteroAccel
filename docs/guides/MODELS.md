# Models

HydroXL runs models in the GGUF format, one or more files that end in `.gguf`. It has none of its own, and does not download any by itself.

## Using models you already have

The first `hydroxl chat` or `hydroxl bench` offers to look for models of other programs. You can repeat that at any time:

```bash
hydroxl models scan                  # list the models, and look for more
hydroxl models scan ~/my-models      # use the models in this folder
```

It looks in these places, if they exist:

| Place | Folder |
|---|---|
| LM Studio | the folder set there, `~/.lmstudio/models` or `~/.cache/lm-studio/models` |
| Hugging Face | `HF_HUB_CACHE` or `HF_HOME`, otherwise `~/.cache/huggingface/hub` |
| Downloads | only if you say yes, and only two folders deep. macOS may show its own question. If you refuse, the search goes on without it |

- **Nothing is copied, moved or changed.** HydroXL remembers the folder and reads the files where they are.
- A folder is added only after you agree.
- You can also name a file directly: `hydroxl chat /path/to/model.gguf`.

Ollama keeps its models under other names, so they are not found.

## Getting a first model

If there is none, HydroXL shows this command for a small one (0.6 GB, Apache 2.0 licence):

```bash
curl -L --create-dirs -o ~/.local/share/hydroxl/data/models/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
```

In a source checkout, put files into `models/`. To look for others:

```bash
hydroxl models search qwen3                         # GGUF models on Hugging Face
hydroxl models discover Qwen/Qwen3-0.6B-GGUF        # files, formats, and what runs here
hydroxl models compatibility /path/to/model.gguf    # the same for a file you have
```

Every model has its own licence. Read it on the page where you download the model.

## Which one fits?

- **The file should be smaller than your free memory.** With 16 GB, start with files up to about 8 GB.
- **Larger than memory** works for mixture-of-experts models such as Qwen3 MoE and Qwen3-Next. It needs a fast disk. See the [expert cache](../design/EXPERT_CACHE.md).
- **Format:** `Q4_K_M` is a good start: small, with little loss. `Q8_0` is larger and more exact.
- On the GPU of a PC, HydroXL's own Vulkan code supports `F32`, `F16`, `Q5_1` and `Q8_0` only.

Which model types run: [compatibility matrix](../COMPATIBILITY_MATRIX.md).
