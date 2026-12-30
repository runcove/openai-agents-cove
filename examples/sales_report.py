"""An agent adds up a sales file inside a Cove VM.

A scripted model stands in for a real one, so no model key is needed and the run is always the
same. The sandbox is real: the adapter makes a VM, puts the file in it, runs the commands there
and deletes the VM.

    python examples/sales_report.py          against a stand-in server, on your own machine
    python examples/sales_report.py --live   against the Cove server in COVE_API_URL
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from agents import RunConfig, Runner, ToolCallOutputItem
from agents.sandbox import Manifest, SandboxAgent, SandboxRunConfig
from agents.sandbox.entries import File
from agents.testing import ScriptedModel, assistant_message, function_call
from stand_in import StandInCove

from runcove_openai_agents import CoveSandboxClient, CoveSandboxClientOptions

SALES = b"apples,10\npears,20\nplums,12\n"
ADD_UP = "awk -F, '{ total += $2 } END { print \"Total: \" total }' sales.csv > report.txt"


def agent() -> SandboxAgent[None]:
    # For a real agent, leave out this model or name one, and set OPENAI_API_KEY.
    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": ADD_UP}, call_id="1")],
            [function_call("exec_command", {"cmd": "ls; cat report.txt"}, call_id="2")],
            [assistant_message("The total is 42. It is in report.txt.")],
        ]
    )
    return SandboxAgent(
        name="Analyst",
        instructions="Work on the files in the sandbox.",
        model=model,
        default_manifest=Manifest(entries={"sales.csv": File(content=SALES)}),
    )


async def run(client: CoveSandboxClient, options: CoveSandboxClientOptions) -> None:
    result = await Runner.run(
        agent(),
        "Add up sales.csv and write the total to report.txt.",
        run_config=RunConfig(
            sandbox=SandboxRunConfig(client=client, options=options),
            tracing_disabled=True,
        ),
    )
    for item in result.new_items:
        if isinstance(item, ToolCallOutputItem):
            output = str(item.output).partition("Output:\n")[2].strip()
            print(f"The command printed: {output or '(nothing)'}")
    print(f"The agent said: {result.final_output}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Add up a sales file in a Cove VM.")
    parser.add_argument("--live", action="store_true", help="use the server in COVE_API_URL")
    parser.add_argument("--image", help="the VM image (default: the server's)")
    parser.add_argument("--name-prefix", default="agents", help="what the VM's name starts with")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("runcove_openai_agents").setLevel(logging.INFO)
    options = CoveSandboxClientOptions(
        image=args.image,
        cpus=2,
        memory_mb=2048,
        max_lifetime_secs=3600,
        name_prefix=args.name_prefix,
    )
    if args.live:
        async with CoveSandboxClient() as client:
            await run(client, options)
    else:
        async with StandInCove() as server:
            await run(CoveSandboxClient(server.client()), options)


if __name__ == "__main__":
    asyncio.run(main())
