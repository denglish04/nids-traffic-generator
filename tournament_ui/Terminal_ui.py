#!/usr/bin/env python3
"""Terminal UI for the synthetic NIDS training data generator.

Setup:
    pip install textual
    sudo -v            # cache sudo credentials (Mininet needs root)
    python tui.py

The UI only collects settings and launches your existing simulation script as
a subprocess, streaming its output into the log pane. Edit ATTACKS below
to match the attack names your launch_attacks() hook understands.
"""

import asyncio
import os
from datetime import datetime

from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    RichLog,
    SelectionList,
)

# --- EDIT THESE ------------------------------------------------------------

ATTACKS = [  # MHDDoS methods; trim to the ones you actually use
    "GET", "POST", "STRESS", "SLOW", "COOKIE", "BYPASS", "APACHE",  # layer 7
    "TCP", "UDP", "SYN", "ICMP", "NTP", "DNS", "VSE",               # layer 4
]

SIM_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../netgen/router_wsl_topo.py")


def build_command(switches: str, hosts: str, attacks: list[str], duration: int, outdir: str) -> list[str]:
    """Turn the form values into the command that runs the simulation."""
    cmd = [
        "python3", SIM_SCRIPT,
        "--switches", switches,
        "--hosts-per-switch", hosts,
        "--duration", str(duration),
        "--output", os.path.abspath(outdir),
        "--headless",  # no keyboard in the TUI, so skip the Mininet CLI
    ]
    if attacks:
        cmd += ["--attacks", ",".join(attacks)]
    if os.geteuid() != 0:
        cmd = ["sudo", "-n"] + cmd  # -n: fail instead of prompting (run `sudo -v` first)
    return cmd


# ---------------------------------------------------------------------------


class DataGenApp(App):
    TITLE = "NIDS Data Generator"
    CSS = """
    #form { width: 38; padding: 1 2; border-right: solid $primary; }
    #form Label { margin-top: 1; }
    #attacks { height: 10; }
    #buttons { height: auto; margin-top: 1; }
    #buttons Button { margin-right: 1; }
    #log { padding: 0 1; }
    """
    BINDINGS = [("q", "quit", "Quit"), ("ctrl+l", "clear_log", "Clear log")]

    proc: asyncio.subprocess.Process | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="form"):
                yield Label("Switches (subnets)")
                yield Input("4", type="integer", id="switches")
                yield Label("Hosts per switch (3 or 3,5,2,4)")
                yield Input("3", id="hosts")
                yield Label("Attacks (space to toggle, none = benign only)")
                yield SelectionList(*[(a, a, False) for a in ATTACKS], id="attacks")
                yield Label("Duration per run (seconds)")
                yield Input("60", type="integer", id="duration")
                yield Label("Output folder")
                yield Input("../netgen/groundtruth/captures", id="outdir")
                with Horizontal(id="buttons"):
                    yield Button("Start", variant="success", id="start")
                    yield Button("Stop", variant="error", id="stop", disabled=True)
                    yield Button("mn -c", id="cleanup")
            yield RichLog(id="log", wrap=True, markup=False, highlight=False)
        yield Footer()

    def log_line(self, text: str) -> None:
        self.query_one("#log", RichLog).write(text)

    def action_clear_log(self) -> None:
        self.query_one("#log", RichLog).clear()

    def set_running(self, running: bool) -> None:
        self.query_one("#start", Button).disabled = running
        self.query_one("#stop", Button).disabled = not running
        self.query_one("#cleanup", Button).disabled = running

    @on(Button.Pressed, "#start")
    def start(self) -> None:
        switches = self.query_one("#switches", Input).value or "4"
        hosts = self.query_one("#hosts", Input).value or "3"
        attacks = list(self.query_one("#attacks", SelectionList).selected)
        duration = self.query_one("#duration", Input).value or "60"
        outdir = self.query_one("#outdir", Input).value or "captures"
        self.run_simulation(build_command(switches, hosts, attacks, int(duration), outdir))

    @on(Button.Pressed, "#stop")
    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.log_line("Stopping...")
            self.proc.terminate()

    @on(Button.Pressed, "#cleanup")
    def cleanup_button(self) -> None:
        self.run_simulation(["sudo", "-n", "mn", "-c"])

    @work(exclusive=True)
    async def run_simulation(self, cmd: list[str]) -> None:
        self.set_running(True)
        self.log_line(f"[{datetime.now():%H:%M:%S}] $ {' '.join(cmd)}")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                stdin=asyncio.subprocess.DEVNULL,
            )
            assert self.proc.stdout is not None
            async for line in self.proc.stdout:
                self.log_line(line.decode(errors="replace").rstrip())
            code = await self.proc.wait()
            self.log_line(f"[{datetime.now():%H:%M:%S}] finished with exit code {code}")
            if code != 0 and cmd[:2] == ["sudo", "-n"]:
                self.log_line("If this was a sudo error, run `sudo -v` in your terminal and try again.")
        except FileNotFoundError as e:
            self.log_line(f"Could not start command: {e}")
        finally:
            if cmd[-1] != "-c":  # after a real run, clear leftover Mininet state
                cleanup = await asyncio.create_subprocess_exec(
                    "sudo", "-n", "mn", "-c",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                await cleanup.wait()
            self.proc = None
            self.set_running(False)


if __name__ == "__main__":
    DataGenApp().run()
