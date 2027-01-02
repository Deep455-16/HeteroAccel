# Security

HeteroAccel is a program for your own computer. It opens no network port, and your conversations are not sent anywhere. It has had no security audit by others.

## Supported versions

| Version | Security fixes |
|---|---|
| The newest release, and the branch `main` | ✅ |
| Older releases | ❌ please update |

## Reporting a problem

**Please do not open a public issue for a security problem.** Use GitHub's private form instead:
[Report a vulnerability](https://github.com/Deep455-16/HeteroAccel/security/advisories/new).

If that page is not available, open an issue that says only that you have a security report, without any details, and wait for a private way to send it.

This is helpful in a report:

- what an attacker could do, and what they need for it
- version (`hydroxl version`), operating system, processor, and GPU if it matters
- the steps, and the smallest file or command that shows it
- an idea for a fix, if you have one

Please leave out passwords, private documents and conversations. This project is maintained by volunteers, so no answering time is promised.

## Where the risks are

### Model files

A GGUF file from a stranger is untrusted input, like any downloaded file.

- HydroXL checks sizes, counts and positions in the file before it uses them, and refuses model types and formats it does not know.
- llama.cpp reads files with its own code.
- Neither reader is proven to be safe, and there is no sandbox. HydroXL has not been tested with random damaged files on a large scale (*fuzzing*).
- **Download models only from sources you trust.** Run others in a virtual machine or under a separate user account.

A model can also write wrong or harmful text. HydroXL shows text only. It never runs code from an answer.

### Plugins

`src/plugin/` can load engines from shared libraries. Such a library **is a program and can do everything you can do**. Programs that use this part take plugins
from the folder in the variable `AGR_PLUGIN_DIR`, and without it from `plugins` in the **current** folder. Use only plugins you would also start as a program.
The command `hydroxl` loads none.

### The installers

`install.sh` and `install.ps1` install for one user, without administrator rights.

- They download over HTTPS and compare the package with the `SHA256SUMS` file of the same release. That finds damaged downloads. It does **not** protect you if somebody
  can change the release itself, because they could change the checksum too.
- They do not check the signature, and say so in the script.
- A command such as `curl … | sh` runs what the server sends. You can download the script first and read it.

To check where a package comes from, use GitHub's build record: `gh attestation verify FILE --repo Deep455-16/HeteroAccel`.

### Updates

`hydroxl update` downloads a list of packages (`manifest.json`), compares size and SHA-256, tries the new version, and only then replaces the old one.

- It also demands a valid Ed25519 signature of that list, and refuses the update without one. The public key is part of the program since 0.37.0.
- A program built without a release key cannot check this. Its updates are as safe as the GitHub account and HTTPS, and `hydroxl update` says so.
- In a source checkout, `update` uses Git and builds the new source. It never throws your changes away.

More: [installing, updating and releasing](docs/development/RELEASING.md#trust-model).

### What goes over the network

| When | To | What |
|---|---|---|
| Chat and benchmark | nowhere | – |
| Chat of an installed package, at most once a day | GitHub | A request for the public file `manifest.json`. [Turn it off](docs/reference/CONFIGURATION.md#updates) |
| `hydroxl update`, the installers | GitHub | Requests for the files of a release |
| `hydroxl models search`, `discover`, `compatibility OWNER/NAME` | Hugging Face | Your search words or the name of the model |
| Building from source | GitHub | The download of llama.cpp, fixed to one tag |

As with every request, the server sees your internet address. HydroXL uses the system's `curl` and ignores `~/.curlrc`.

### Files on your computer

- `/save` and the log files contain text in the clear: your conversation, or the text of benchmark runs. Look at them before you share them.
- The environment and the settings file decide which files and programs are used. Whoever can change them controls HydroXL.

## For contributors

- Never commit keys, tokens, or paths with personal names. The key for releases stays outside the repository.
- Code that reads files checks every number against the size of the file before it uses it.
- Changes to file reading, updates, installers or plugins need a test with damaged input.
