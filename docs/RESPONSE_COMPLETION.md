# How answers end

`hydroxl chat` has no fixed limit for the length of an answer. The model ends its answers itself, and if something else ends one, the chat says what it was. This works the same for every model and backend, because it is done on the text and on what the engines report, not on model names.

## One reply, step by step

```
ConversationManager   prompt from the conversation; older turns are condensed when it gets too long
  ConversationRecall  finds what the condensed turns said about the newest message
ResponseGenerator     generateReply(): runs the engine, several times if necessary, and decides how the reply ended
  IInferenceEngine    any backend; reports a finish reason and never cuts anything silently
  ReasoningStreamParser   separates reasoning from the answer
  RepetitionFilter    keeps repeated text out of the answer
    ListLoop          notices lists that go round in circles
    LoopGuard         notices loops of any other shape
Completion            the meaning of each finish reason
```

A new model needs nothing in these layers. Its stop tokens come from the GGUF metadata, its chat format from its template, its context from its metadata and the free memory.

## Status

`/context` shows the status of the last answer. Only the first two are complete answers.

| Status | Meaning | The chat prints |
|---|---|---|
| `COMPLETED_EOS` | The model produced its end token | nothing |
| `COMPLETED_STOP_SEQUENCE` | The answer reached a stop sequence of the chat format | nothing |
| `USER_INTERRUPTED` | Ctrl+C | `[interrupted]` |
| `USER_TOKEN_LIMIT_REACHED` | A limit that you set; there is none by default | `[incomplete: your limit of N tokens is reached …]` |
| `TIME_LIMIT_REACHED` | The caller set a time limit | `[incomplete: the time limit is reached …]` |
| `CONTEXT_EXHAUSTED` | No room left in the context window, or the message did not fit | `[incomplete: the context of N tokens is full …]` or `[not sent: …]` |
| `REPETITION_STOPPED` | The model only repeated itself and could not be brought back | `[incomplete: stopped because …]` |
| `BACKEND_ERROR` | The engine failed, or did not say why it stopped | `[not answered: the backend failed: …]`, or `[incomplete: …]` if part of the answer is there |

An incomplete answer stays in the conversation, so that "continue" goes on where it stopped.

## Limits

| | Default | Change |
|---|---|---|
| Answer length | `"unlimited"` | `--max-tokens N`, or `max_tokens` under `[runtime]`. Covers everything that the model generates for an answer, including reasoning |
| Context window | `"auto"`: 8,192 tokens, or what the model was trained for if that is less | `--n-ctx N`, or `context_length` under `[runtime]` |

An answer and the conversation before it share the context window, so it is the real limit. `auto` halves the window down to 2,048 tokens as long as its cache would take more than half of the free memory, more than 4 GiB, or push a model off the GPU that fits otherwise. A limit in the configuration is overridden by the command line; `--max-tokens unlimited` removes it. Neither changes the protection against repetition.

All of this goes through one value, `InferenceRequest::max_new_tokens`, where `generation::kUntilDone` (any negative number) means no limit. `generation::parseTokenLimit()` reads `2048`, `4096`, `8192` or `unlimited`; a later `/token` command needs nothing else.

## Repeated text

`RepetitionFilter` splits an answer into sentences, lines and code blocks while it is written. Text that begins like something earlier is held back until it turns out to be different, usually after a word or two. What turns out to be the same is not shown if it is

- a code block with four or more lines (`[the same code as above]`),
- whole paragraphs or lists with 20 or more words, or
- a sentence or a few that directly follow what they repeat.

Terms, headings, table rows, verse, short code, lines within a code block and single sentences may repeat. So may paragraphs in a section that begins with something new, like letters to several people.

A list can also go round in circles with new numbers, or in another order each time. Items that the same list had before are therefore held back until something new follows. Then they are shown: steps may be repeated, and so may lists under different headings. If the same items come yet again instead (four or more different ones, of six words or more), it is a loop, and none of the repeats has been on the screen.

If nothing but repeats comes, the model is in a loop. The run is stopped and the model goes on after what was shown, with a slightly higher repetition penalty and another seed; the repeated text is not part of its prompt. This happens at most twice per answer, and only if the text has grown since the last time. Otherwise the status is `REPETITION_STOPPED`. If you ask for repetition ("repeat", "ten times"), nothing is left out.

## A full context

- Before a turn: when the conversation takes more than its share of the window, the oldest exchanges are condensed into short notes, several at once, so that the next turns can reuse the cache. The newest message is never shortened.
- During an answer: older exchanges are condensed and the answer goes on. With nothing left to condense it ends as `CONTEXT_EXHAUSTED`.
- A message that does not fit is not sent, and the chat says how many tokens it has.

Condensed turns keep only the beginning of each message, and the end of the newest answer, so that "continue" works after an answer has filled the context. The messages themselves are not lost. For each new message, `ConversationRecall` looks through the condensed turns for passages that share rare words with it, and puts up to six of them, word for word, in front of the message. This takes no run of the model and at most 1,600 characters, and it stays in the prompt so that the next turn can reuse the cache.

It compares words, in any language, but not meanings: "Where do I live?" does not find "My home is in Lisbon". Mention a word of what you are looking for, or use a larger `--n-ctx`.

## A full GPU

Another program, such as a second model, can take the memory that the GPU needs. The step that failed is then repeated, after a short pause and a few times at most. Models with Gated DeltaNet layers (Qwen3-Next, Qwen3-Coder-Next) also give back half of the experts that they keep in memory each time and rebuild their state from the tokens so far, so the answer stays the same and only takes longer. The chat mentions it after the answer.

If that does not help, the answer ends as `BACKEND_ERROR` and the chat says that the GPU is out of memory and what to do about it. The model stays loaded; the next message works as soon as there is room.

## The older tool

`adaptive-gpu chat` has no limit of its own either; `--max-tokens N` sets one. With `--single-engine` it works as described here, with `--n-ctx` (4,096 tokens by default) for the context. In the collaborative mode each model writes its part until it is done, its context of 2,048 tokens is full, or the time of the task is over, and the chat says which part is incomplete.

## Programs

`ha_session_last_finish_reason()` (Python: `result["finish_reason"]`) gives the reason of the engine: `eos`, `stop_sequence`, `max_tokens`, `context_limit`, `time_budget`, `cancelled` or `error`. A negative `max_tokens` means no limit. The repetition filter and the recovery belong to the chat; the SDK returns what the model wrote.

## Tests

`test_response_completion` checks the rules above, and lets small models with random weights generate more than 1,024 tokens on every backend that runs on the machine. To look at an installed model:

```bash
build/tests/test_response_completion --reply model.gguf "Write a long story" [metal|cpu|llama-cpu] [context] [seed] [limit]
```
