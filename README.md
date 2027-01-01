# Cove for the OpenAI Agents SDK

Run [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) sandbox agents in Cove VMs. The agent's commands
and files live in a Linux machine of its own, made for the run and deleted after it, not on your computer. The SDK does
keep a copy of the finished workspace on your computer unless you turn that off: see [What is saved, and
where](#what-is-saved-and-where).

**Only run code you trust in these VMs.** A VM can reach most of what the machine it runs on can reach, internal systems
included.

```python
import asyncio

from agents import RunConfig, Runner
from agents.sandbox import SandboxAgent, SandboxRunConfig
from runcove_openai_agents import CoveSandboxClient, CoveSandboxClientOptions

agent = SandboxAgent(name="Engineer", instructions="Work in the sandbox.")


async def main() -> None:
    async with CoveSandboxClient() as client:
        result = await Runner.run(
            agent,
            "Write a small Python script and run it.",
            run_config=RunConfig(
                sandbox=SandboxRunConfig(client=client, options=CoveSandboxClientOptions(cpus=2)),
            ),
        )
    print(result.final_output)


asyncio.run(main())
```

`pip install runcove-openai-agents` installs the newest version on the [releases page](https://github.com/runcove/openai-agents-cove/releases).
If that page is still empty, or to try the example below, install from a clone.

## Try it

This works on Linux and on Macs with Apple silicon (macOS 13 or newer). You need Git and Python 3.11 or newer. The
Python that comes with macOS is older: get a new one from [python.org](https://www.python.org/downloads/) or with
`brew install python`.

**1. Install.** From a clone of [the repository](https://github.com/runcove/openai-agents-cove), in this README's folder:

```sh
python3 --version
python3 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary :all: -r requirements-dev.lock
.venv/bin/pip install --no-deps --no-build-isolation .
```

The first line of output must say `Python 3.11` or higher. The last must start with `Successfully installed`; pip may
add a notice about a newer pip after it.

**2. Run the example on your own machine.** It needs no Cove server, no key and no model:

```sh
.venv/bin/python examples/sales_report.py
```

You should see exactly this, except that the ten characters after `agents-` differ each time:

```text
Created Cove VM agents-3f9c0a71be
Asked Cove to delete VM agents-3f9c0a71be
The command printed: (nothing)
The command printed: report.txt
sales.csv
Total: 42
The agent said: The total is 42. It is in report.txt.
```

A small stand-in for a Cove server made that output, so no VM was involved. The adapter and the commands were real; the
commands ran in a temporary folder on your machine.

**3. Run it in a real VM.** You need two things from a Cove server:

- **The address of its API.** It is not the address of the web app. Ask whoever runs the server.
- **A key** with five permissions: `vms:read`, `vms:write`, `vms:exec`, `files:read` and `files:write`. A key made with
  Cove's defaults has them. With the `cove` command signed in to that server, this puts one that lasts 90 days in a file
  that only you can read:

  ```sh
  cove login --reauth
  (umask 077; cove --no-json key create --label my-agent --quiet > "$HOME/.cove-agent-key")
  ```

  The first line asks you to confirm in the browser. Without it, Cove may ask in the middle of the second, and its question
  would end up in the file.

Then:

```sh
export COVE_API_URL="https://<cove-host>"
export COVE_API_KEY_FILE="$HOME/.cove-agent-key"
.venv/bin/python examples/sales_report.py --live
```

If your server's certificate comes from a private authority, also point `SSL_CERT_FILE` at that authority's certificate.
Python does not use the ones in the macOS keychain.

The output is the same. If the server is older or newer than the Cove SDK, you also see a `CoveApiVersionWarning`, which
is harmless.
Making the VM can take a minute or more. The example deletes it at the end, and Cove deletes it after an hour if the
example could not.

The model in this example is scripted, so it always gives the same answers and costs nothing. To use a real one, set
`OPENAI_API_KEY` and build a `SandboxAgent` as at the top of this page.

## Settings

| Variable | Meaning |
|---|---|
| `COVE_API_URL` | The address of the Cove API, starting with `https://` |
| `COVE_API_KEY` | A Cove API key |
| `COVE_API_KEY_FILE` | Instead: a file holding the key |

You can also build the connection yourself, and close it yourself: `CoveSandboxClient(AsyncCoveClient(url, token=key))`.

The key needs the five permissions named in step 3 above.

| Option | Default | Meaning |
|---|---|---|
| `image`, `cpus`, `memory_mb`, `disk_size_gb` | the server's | The machine to make |
| `team` | none | Charge the VM to a team's quota |
| `max_lifetime_secs` | 14400 (4 hours) | Cove deletes the VM this long after making it. At least 3600 |
| `pause_on_exit` | `False` | Stop the VM at the end of a run instead of deleting it |
| `name_prefix` | `agents` | What the VM's name starts with |
| `ready_timeout_s` | 300 | How long to wait for a VM to be ready |
| `max_file_bytes` | 104857600 (100 MiB) | The largest file read into your program's memory; a larger one is an error |
| `max_workspace_bytes` | 104857600 (100 MiB) | The largest workspace that is saved, as a tar file |

The image needs `sh`, `tar` and the usual small Unix commands. The ones that Alpine has (BusyBox) are enough.

## Who makes and deletes the VM

- **A run makes its own VM** and deletes it at the end, also when the run fails or is cancelled.
- **If your program is killed,** nothing is left to delete the VM. Cove does it when `max_lifetime_secs` is up.
- **An idle VM is paused by Cove,** after 30 minutes by default. The next command or file call wakes it, and goes on
  where it was. A VM that you stop yourself stays stopped.
- **If a delete fails,** the adapter logs a warning with the VM's name, and your run's result still reaches you.
- **To keep one VM over several runs,** make the session yourself with `await client.create(options=...)`. Use it as
  `async with session:` and pass it as `SandboxRunConfig(session=session)`. Leaving the block deletes the VM, and so does
  a start that fails.
- **To come back later,** set `pause_on_exit=True` and pass the saved session state as
  `SandboxRunConfig(client=client, session_state=state)`. The VM starts again with its files, which are never
  replaced by an older saved copy. If the VM is gone by then, the adapter makes a new one and restores the workspace from
  the saved copy, if there is one.
- **If the workspace cannot be saved,** or a pre-stop hook fails before the save, the VM is stopped instead of deleted,
  because it has the only copy. The same happens when you cancel a run while it is saving. A warning gives its name and
  the reason. Resume the session to get the files, or let the VM expire.
- **To get rid of a kept VM before it expires,** resume it once more with `pause_on_exit` off. This saves the workspace
  and then deletes the VM:

  ```python
  state.pause_on_exit = False
  async with await client.resume(state):
      pass
  ```

  To delete it without saving, delete the VM itself: `cove rm <name>`, with the name in `state.vm_name`.
  `client.delete()` on a resumed session that was never started only stops the VM.

## What is saved, and where

- **The workspace, on your computer.** At the end of a run the SDK saves the whole workspace folder as a tar file, in
  `~/.local/state/openai-agents-python/sandbox/snapshots` on Linux (or under `XDG_STATE_HOME`) and
  `~/Library/Application Support/openai-agents-python/sandbox/snapshots` on macOS. Nothing removes these files later;
  delete them yourself. Anything the agent wrote to the workspace is in there, secrets too. To save nothing, pass
  `SandboxRunConfig(..., snapshot=NoopSnapshotSpec())` (from `agents.sandbox.snapshot`); to save elsewhere, pass
  `LocalSnapshotSpec(base_path=...)`.
- **The session state, wherever you put it.** It has **the manifest in clear text: the values of its environment variables,
  and the contents of files given inline** (`File(content=...)`). Keep it as you would keep those, or leave secrets out of
  the manifest. Your Cove key is not in it.
- **A workspace over `max_workspace_bytes` is not saved,** and the VM is kept, as above. The SDK takes no hard links, so
  each one is saved, and counted, as a file of its own. To save it after all, raise
  `state.options["max_workspace_bytes"]` and resume, but not above your server's own limit for one file: a larger copy
  could be saved, but not loaded into a new VM.
- **Some symbolic links cannot be saved,** because the SDK refuses to restore them: links that lead out of the workspace,
  and links with an absolute path to a folder (`ln -s /workspace/data current`) or to nothing. The save then fails and the
  VM is kept, as above. Relative links inside the workspace are fine (`ln -s data current`), and so are absolute ones to
  a file in it. A Python virtual environment has a link that leads out (`bin/python`), so make it outside the workspace,
  for example with `python3 -m venv /opt/venv`.

## Commands

- **Long commands work.** After `yield_time_ms` the model gets the output so far and a session number, and can ask for
  more later. A command still running at the end of the run is stopped.
- **Cancelling stops the command** in the VM too, and what it started, except what moved to a session of its own
  (`setsid`, or a daemon).
- **If contact with a command is lost,** the agent is told that it may have run. The adapter never sends it twice.
- **Long output:** for a command nobody reads, up to 4 MiB is kept and the oldest goes first. `session.exec()` in your own
  code keeps the first 10 million characters of each output. Both say so in the text. A folder too long to list is an error.
- **A command that a signal ends** has exit code -1. Cove does not say which signal.
- **Commands run as root** unless the agent names another user.

## What it cannot do

- **Terminal programs, and typing into a running command.** Cove has no such call. The model is told so, and what to do
  instead.
- **Output that is not text.** Bytes that are not UTF-8 are replaced in command output. Files are exact.
- **Exposed ports.** A Cove VM's web addresses need a Cove sign-in, which the SDK has no place for.
- **Cloud storage mounts** made for one provider.
- **Files over 100 MiB,** the server's default limit. A saved workspace is one file, so the limit covers it as a whole.
  If your server allows more, raise `max_file_bytes` and `max_workspace_bytes` too.
- **`~` in a path is refused**, in a manifest and in the file tools, because only a command knows it.

## Development

```sh
.venv/bin/ruff format --check . && .venv/bin/ruff check . && .venv/bin/mypy
.venv/bin/pytest
```

From the top of the Cove repository, `scripts/test-integration-openai-agents.sh` does the same from a clean install.

The tests use the stand-in server in `examples/stand_in.py`: real commands and files in a temporary folder, no network,
no key. They show how the adapter behaves against the API as documented, not that a given server behaves that way; for
that, run the example with `--live`.
