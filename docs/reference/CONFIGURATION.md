# Configuration

## Where the settings are

| Installation | Folder |
|---|---|
| Package on macOS and Linux | `~/.local/share/hydroxl/data/` |
| Package on Windows | `%LOCALAPPDATA%\HydroXL\` |
| Source checkout | the folder of the repository |

The settings are in `.hydroxl/config.toml` in that folder. `hydroxl help` shows the full path in its last line. Paths in the file start at that folder unless they are complete.

- `HYDROXL_ROOT` names another folder.
- A package also uses a `.hydroxl/config.toml` that it finds in the current folder or up to five folders above.
- In a source checkout, folders that you add with `hydroxl models scan` go to `.hydroxl/local.toml`. Git ignores that file. Its settings count more than those in `config.toml`.

On Windows, write paths with two backslashes (`"D:\\Models"`), with slashes (`"D:/Models"`), or in single quotes.

## `[model]`

| Setting | Default | Meaning |
|---|---|---|
| `default_path` | empty in a package | Where the list of models starts. It is never used without asking |
| `directories` | `["models"]` | Folders with models |
| `external_directories` | `[]` | Folders of other programs, added by `hydroxl models scan` |
| `ask_to_search` | `true` after installing | The next chat offers to look for models, then sets this to `false` |

## `[runtime]`

| Setting | Default | Meaning |
|---|---|---|
| `default_backend` | `metal`; a package sets `cpu` where Metal does not work | See [backends](CLI.md#3-backend-name-mapping). If it does not exist here, the CPU is used, with a message |
| `context_length` | `"auto"` | How many tokens of the conversation the model sees: up to 8,192, as the model and the free memory allow, or a number |
| `max_tokens` | `"unlimited"` | Longest answer |
| `temperature` | `0.6` | 0 always takes the most likely word, higher values vary more |
| `top_p`, `top_k` | `0.9`, `20` | Leave out unlikely words |
| `repeat_penalty` | `1.05` | Above 1, repeated words become less likely |
| `seed` | `42` | Start value for chance |
| `threads` | `0` | CPU threads, 0 chooses by itself |
| `chat_mode` | `"auto"` | `"auto"`, `"chat"` or `"raw"` (the text as it is, without a chat format) |
| `think` | `false` | Let models that can do so think before they answer |
| `runtime_identity` | `true` | Tell the model that it runs in HydroXL |
| `math_assist` | `true` | Exact calculator and checked sums in the chat |
| `reuse_kv_prefix` | `true` | Do not read the earlier conversation again |
| `system_prompt` | empty | Instructions for every conversation |
| `verbose` | `false` | More messages |

## `[benchmark]`

| Setting | Default | Meaning |
|---|---|---|
| `prompt` | a question about mixture-of-experts | The text to answer |
| `context_length` | `2048` | |
| `max_tokens` | `256` | Length of the answer |
| `warmup_runs`, `measured_runs` | `1`, `5` | Runs that do not count, and runs that do |
| `output_dir` | `docs/benchmarks`; in a package `benchmarks` | Where records are saved |
| `log_dir` | `.hydroxl/logs` | |

## `[updates]`

<a id="updates"></a>

| Setting | Default | Meaning |
|---|---|---|
| `check` | `true` | In a package, the chat looks for a newer release at most once a day, and shows one line if there is one |

```toml
[updates]
check = false
```

Or set the environment variable `HYDROXL_NO_UPDATE_CHECK=1`. It reads one public file from GitHub and sends nothing about you. A source checkout never looks by itself.

## `[paths]`

`history_dir`, `log_dir` and `cache_dir`, by default folders inside `.hydroxl/`.

## Environment variables

| Variable | Meaning |
|---|---|
| `HYDROXL_ROOT` | Folder with the settings and data |
| `HYDROXL_NO_UPDATE_CHECK` | `1` turns off the daily look for a newer version |
| `HETEROACCEL_THREADS` | Number of CPU threads |
| `HYDROXL_EXPERT_CACHE_MB` | Memory for the [expert cache](../design/EXPERT_CACHE.md), in MB |
| `HYDROXL_MATRIX_UNITS` | `0` turns off the [matrix units](../design/MATRIX_UNITS.md) of M5 GPUs |
| `HETEROACCEL_MODEL_PATH` | A model for `adaptive-gpu`, examples and tests |
| `NO_COLOR` | Any value turns colours off |
| `HYDROXL_VERSION` | For the installers: install this version |
