# Checking guessed tokens (`--speculate`)

`hydroxl chat --speculate` and `hydroxl bench --speculate` guess the next tokens and let the model check several at
once. It is off by default, because it only helps in some cases.

- **Guesses** continue the longest earlier occurrence of the latest tokens in the conversation. This suits answers that
  repeat their input, such as edited code. No second model is loaded.
- **Answers do not change.** Every token is still sampled from the model's own scores. On Apple Silicon the tests
  require the scores to be identical bit for bit, with and without guessing, for KV-cache models and for Qwen3-Next's
  recurrent state, on the CPU and the GPU.
- **Wrong guesses** are undone: KV caches are cut back; recurrent state is restored from a copy and the right tokens run
  again.
- **When to guess** is decided by measurement. The program tracks how often guesses would have been right, also while it
  is not using them, and how long a pass takes per number of tokens. It guesses only if that promises at least 10% more
  speed, and it picks the number of tokens the same way.

## Measured

24 GB M5 Pro. "Edit": rename two identifiers in a 45-line Python file and return all of it.

| Model | Backend | Text | Without | With |
|---|---|---|---|---|
| Qwen3 30B (IQ4_XS) | CPU | edit | 46.6–59.1 tok/s | 60.0–74.3 tok/s |
| Qwen3-Coder-Next 80B | Metal | edit | 41.3 tok/s | 40.4 tok/s |
| Qwen3-Coder-Next 80B | Metal | six new prompts | 54.5 tok/s | 54.5 tok/s |

- The 80B model does not gain: every token needs its own experts, and with a model larger than memory most of the time
  goes into loading them, in a pass over eight tokens as well.
- The 30B model on Metal does not use it: a pass over 10 tokens takes 88 ms there, as long as nine single tokens.
- A smaller draft model was not tried. None that shares a tokenizer with these models was available, and its memory
  would be taken from the expert cache.
