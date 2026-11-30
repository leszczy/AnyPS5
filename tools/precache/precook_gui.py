import argparse
from collections import deque
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, ttk


BG = "#101821"
PANEL = "#192632"
TEXT = "#eff6fd"
MUTED = "#a7bbcd"
TRACK = "#304352"
COLORS = ("#54c3ee", "#60d7a9", "#ffae73")
SERIES = ("compute", "graphics", "pipelines")
LABELS = ("Compute modules", "Graphics modules", "Vulkan pipelines")
GIB = 1024 ** 3
PROGRESS = "precook-progress "
SAVED = re.compile(r"Vulkan pipeline cache: saved ([\d.]+) MB")
MAX_WORKERS = 32
MAX_DRIVER_JOBS = 12 if os.name == "nt" else 6


def duration(seconds):
    if seconds is None:
        return "—"
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def defaults():
    root = Path(__file__).resolve().parents[2]
    name = "kyty_precache.exe" if os.name == "nt" else "kyty_precache"
    return root / "build-windows" / "precache-tool" / name


def find_title(work):
    manifest_dir = work / "_PipelineCache"
    stems = set()
    for manifest in manifest_dir.glob("*.kpm"):
        name = manifest.name.removesuffix(".kpm")
        for suffix in (".shared", ".compute", ".graphics"):
            name = name.removesuffix(suffix)
        if (manifest_dir / (name + ".code")).is_file() and "_" in name:
            stems.add(name)
    if len(stems) != 1:
        raise ValueError("Select a runtime folder with one matching manifest and .code pair under _PipelineCache.")
    return stems.pop().rsplit("_", 1)


def lock_cache(stream):
    if os.name == "nt":
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def cook(events, params, stop_signal):
    binary, work, title, version, workers, jobs, limit, log = params
    try:
        with (work / "_PipelineCache" / ".precook.lock").open("a+b") as lock:
            try:
                lock_cache(lock)
            except OSError as exc:
                raise OSError("Shader preparation already has this cache open.") from exc
            env = os.environ.copy()
            env.pop("ANYPS5_NO_SHADER_CACHE", None)
            env.update(KYTY_PRECACHE_CPUS=str(2 * workers), KYTY_PRECACHE_DRIVER_JOBS=str(jobs),
                       KYTY_PRECACHE_STOP_MARKER=str(stop_signal), KYTY_SHADER_CACHE="1",
                       KYTY_PIPELINE_MANIFEST="1", KYTY_RECORD_PIPELINE_MANIFEST="0",
                       KYTY_GRAPHICS_DEBUG_DUMP="0")
            command = [str(binary), str(work), title, version, str(limit)]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with log.open("x", encoding="utf-8") as output:
                output.write(f"{datetime.now().isoformat()} title={title} version={version} "
                             f"workers={workers} driver_jobs={jobs} limit={limit}\n")
                output.flush()
                with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      encoding="utf-8", errors="replace", creationflags=flags) as proc:
                    for line in proc.stdout:
                        output.write(line)
                        output.flush()
                        if line.startswith(PROGRESS):
                            try:
                                events.put(("sample", json.loads(line[len(PROGRESS):])))
                            except json.JSONDecodeError:
                                events.put(("log", line.strip()))
                        elif line.strip():
                            events.put(("log", line.strip()))
                    status = proc.wait()
                output.write(f"precook-exit {status}\n")
            events.put(("exit", status))
    except OSError as exc:
        events.put(("error", str(exc)))


class Dashboard:
    def __init__(self, app, args):
        self.app = app
        self.args = args
        self.events = queue.SimpleQueue()
        self.samples = deque()
        self.batches = deque(maxlen=6)
        self.milestones = {}
        self.sample = None
        self.active = False
        self.closing = False
        self.stop_directory = None
        self.log = None

        app.title("AnyPS5 Shader Preparation")
        app.geometry("1090x740")
        app.minsize(930, 710)
        app.configure(bg=BG)
        app.protocol("WM_DELETE_WINDOW", self.close)
        app.columnconfigure(0, weight=1)
        app.rowconfigure(1, weight=1)

        control = self.panel(app)
        control.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        control.columnconfigure(1, weight=1)
        self.work = tk.StringVar(value=str(args.work or ""))
        self.label(control, "Runtime folder").grid(row=0, column=0, padx=(14, 10), pady=12)
        self.path_entry = ttk.Entry(control, textvariable=self.work)
        self.path_entry.grid(row=0, column=1, pady=12, sticky="ew")
        self.browse_button = ttk.Button(control, text="Browse…", command=self.browse)
        self.browse_button.grid(row=0, column=2, padx=(8, 12))
        self.worker_count = tk.StringVar(value=str(args.workers))
        self.driver_jobs = tk.StringVar(value=str(args.jobs))
        self.spinners = []
        for column, title, setting, maximum in ((3, "Workers", self.worker_count, MAX_WORKERS),
                                                 (5, "Driver jobs", self.driver_jobs, MAX_DRIVER_JOBS)):
            self.label(control, title).grid(row=0, column=column, padx=(0, 5))
            spin = ttk.Spinbox(control, from_=1, to=maximum, textvariable=setting, width=3)
            spin.grid(row=0, column=column + 1, padx=(0, 14))
            self.spinners.append(spin)
        self.start_button = ttk.Button(control, text="Prepare shaders", command=self.start)
        self.start_button.grid(row=0, column=7, padx=(0, 12))
        self.stop_button = ttk.Button(control, text="Stop and save", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=8, padx=(0, 14))

        columns = tk.Frame(app, bg=BG)
        columns.grid(row=1, column=0, sticky="nsew", padx=20)
        columns.columnconfigure(0, weight=3)
        columns.columnconfigure(1, weight=4)
        columns.rowconfigure(1, weight=1)
        columns.rowconfigure(2, weight=1)

        header = self.panel(columns)
        header.grid(row=0, column=0, columnspan=2, pady=(0, 10), sticky="nsew")
        header.columnconfigure(1, weight=1)
        self.percent = self.label(header, "0%", size=42, bold=True, color=COLORS[0])
        self.percent.grid(row=0, column=0, rowspan=2, padx=14, pady=8, sticky="w")
        self.phase = self.label(header, "Ready to prepare shaders", size=16, bold=True)
        self.phase.grid(row=0, column=1, pady=(13, 0), sticky="sw")
        self.run_title = self.label(header, "", color=MUTED)
        self.run_title.grid(row=1, column=1, pady=(0, 10), sticky="nw")
        self.timing = self.label(header, "Elapsed —    Remaining —    Estimated finish —", color=MUTED)
        self.timing.grid(row=1, column=2, sticky="nw", padx=16, pady=(0, 10))
        self.total = self.bar(header)
        self.total.grid(row=2, column=0, columnspan=3, padx=14, pady=(0, 13), sticky="ew")

        kinds = self.section(columns, "Work remaining", 1, 0)
        self.category = {}
        for name, text, color in zip(SERIES, LABELS, COLORS):
            line = tk.Frame(kinds, bg=PANEL)
            line.pack(fill="x", padx=14, pady=(4, 1))
            self.label(line, text, color=color, bold=True).pack(side="left")
            counts = self.label(line, "—", color=MUTED)
            counts.pack(side="right")
            bar = self.bar(kinds, height=6)
            bar.pack(fill="x", padx=14, pady=(0, 1))
            rate = self.label(kinds, "—", color=MUTED, size=9)
            rate.pack(anchor="w", padx=14)
            self.category[name] = (counts, bar, rate)

        chart = self.section(columns, "Throughput over the last 30 minutes", 1, 1)
        legend = tk.Frame(chart, bg=PANEL)
        legend.pack(fill="x", padx=14)
        for text, color in zip(("Compute", "Graphics", "Pipelines"), COLORS):
            self.label(legend, text, color=color, size=9).pack(side="left", padx=(0, 12))
        self.chart = tk.Canvas(chart, bg=PANEL, bd=0, highlightthickness=0, height=130)
        self.chart.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.chart.bind("<Configure>", lambda _event: self.draw_chart())

        live = self.section(columns, "System and compiler load", 2, 0)
        self.activity = self.label(live, "Waiting for shader preparation", size=13, bold=True)
        self.activity.pack(anchor="w", padx=14)
        self.ram = self.label(live, "Available RAM —", color=MUTED)
        self.ram.pack(anchor="w", padx=14, pady=(8, 1))
        self.ram_bar = self.bar(live, height=6)
        self.ram_bar.pack(fill="x", padx=14)
        self.cpu = self.label(live, "CPU —", color=MUTED)
        self.cpu.pack(anchor="w", padx=14, pady=(8, 1))
        self.cpu_bar = self.bar(live, height=6)
        self.cpu_bar.pack(fill="x", padx=14)
        self.memory = self.label(live, "", color=MUTED, size=9)
        self.memory.pack(anchor="w", padx=14, pady=6)

        reports = tk.Frame(columns, bg=BG)
        reports.grid(row=2, column=1, padx=(5, 0), pady=(0, 10), sticky="nsew")
        reports.columnconfigure((0, 1), weight=1)
        reports.rowconfigure(0, weight=1)
        batch = self.section(reports, "Recent batches", 0, 0)
        events = self.section(reports, "Milestones", 0, 1)
        self.batch_text = self.label(batch, "", size=9, color=MUTED)
        self.batch_text.configure(justify="left")
        self.batch_text.pack(anchor="w", padx=14, pady=(0, 10))
        self.event_text = self.label(events, "", size=9)
        self.event_text.configure(justify="left")
        self.event_text.pack(anchor="w", padx=14, pady=(0, 10))

        footer = self.label(app, "", color=MUTED, size=9)
        footer.grid(row=2, column=0, padx=20, pady=(0, 12), sticky="w")
        self.footer = footer
        self.app.after(160, self.poll)
        if args.start:
            self.app.after(0, self.start)

    @staticmethod
    def panel(parent):
        return tk.Frame(parent, bg=PANEL, highlightbackground=TRACK, highlightthickness=1)

    @staticmethod
    def label(parent, text, *, size=10, bold=False, color=TEXT):
        return tk.Label(parent, text=text, font=("Segoe UI", size, "bold" if bold else "normal"),
                        bg=parent.cget("bg"), fg=color, borderwidth=0, anchor="w")

    def section(self, parent, caption, row, column):
        panel = self.panel(parent)
        panel.grid(row=row, column=column, padx=(0, 5) if column == 0 else (5, 0),
                   pady=(0, 10) if parent.master == self.app else 0, sticky="nsew")
        self.label(panel, caption, size=12, bold=True).pack(anchor="w", padx=14, pady=(9, 5))
        return panel

    @staticmethod
    def bar(parent, height=11):
        bar = tk.Canvas(parent, bg=TRACK, height=height, bd=0, highlightthickness=0)
        bar.bind("<Configure>", lambda _event: Dashboard.paint_bar(bar, *getattr(bar, "value", (0, COLORS[0]))))
        return bar

    @staticmethod
    def paint_bar(bar, value, color):
        bar.value = (value, color)
        bar.delete("fill")
        bar.create_rectangle(0, 0, bar.winfo_width() * min(1.0, max(0.0, value)), bar.winfo_height(),
                             fill=color, outline="", tags="fill")

    def browse(self):
        if selected := filedialog.askdirectory(initialdir=self.work.get() or None):
            self.work.set(selected)

    def start(self):
        try:
            if not self.work.get().strip():
                raise ValueError("Select the runtime folder first.")
            work = Path(self.work.get()).expanduser().resolve(strict=True)
            binary = self.args.binary.expanduser().resolve(strict=True)
            if not binary.is_file():
                raise ValueError("Select the native kyty_precache executable with --binary.")
            title, version = find_title(work)
            workers, jobs = int(self.worker_count.get()), int(self.driver_jobs.get())
            if not 1 <= workers <= MAX_WORKERS or not 1 <= jobs <= min(workers, MAX_DRIVER_JOBS):
                raise ValueError(
                    f"Use 1–{MAX_WORKERS} workers and 1–{MAX_DRIVER_JOBS} driver jobs, with jobs at most equal to workers."
                )
            log = self.args.log or work / f"precook-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            log = log.expanduser().resolve()
        except (OSError, ValueError) as exc:
            self.phase.config(text=str(exc))
            return

        self.log = log
        self.stop_directory = tempfile.TemporaryDirectory(prefix="kyty-precook-")
        self.stop_signal = Path(self.stop_directory.name) / "stop"
        self.active = True
        self.samples.clear()
        self.batches.clear()
        self.milestones.clear()
        self.sample = None
        self.phase.config(text="Opening the Vulkan cache")
        self.run_title.config(text=f"{title}  •  {version}")
        self.footer.config(text=str(log))
        self.percent.config(text="0%")
        self.paint_bar(self.total, 0, COLORS[0])
        self.batch_text.config(text="")
        self.event_text.config(text="")
        self.set_controls()
        params = (binary, work, title, version, workers, jobs, self.args.limit, log)
        threading.Thread(target=cook, args=(self.events, params, self.stop_signal), daemon=False).start()

    def set_controls(self):
        for widget in (self.start_button, self.path_entry, self.browse_button, *self.spinners):
            widget.config(state="disabled" if self.active else "normal")
        self.stop_button.config(state="normal" if self.active else "disabled")

    def stop(self):
        if self.active and not self.stop_signal.exists():
            try:
                self.stop_signal.touch()
            except OSError as exc:
                self.phase.config(text=f"Cannot request stop: {exc}")
            else:
                self.phase.config(text="Stopping and saving the cache")
                self.stop_button.config(state="disabled")

    def close(self):
        if self.active:
            self.closing = True
            self.stop()
        else:
            self.app.destroy()

    def poll(self):
        for _ in range(250):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "sample":
                self.update_sample(value)
            elif kind == "log":
                if value == "kyty_precache: draining and saving":
                    self.phase.config(text="Finishing active work and saving the cache")
                elif match := SAVED.search(value):
                    self.batches.appendleft(f"Cache saved · {match[1]} MB")
                    self.batch_text.config(text="\n".join(self.batches))
            else:
                self.active = False
                self.stop_directory.cleanup()
                self.set_controls()
                finish = {0: "Shader preparation complete", 124: "Preparation incomplete — see log",
                          130: "Preparation stopped and saved"}
                status = finish.get(value, f"Preparation exited with code {value}") if kind == "exit" else value
                self.phase.config(text=status)
                if value == 0:
                    self.percent.config(text="100%")
                    self.paint_bar(self.total, 1, COLORS[1])
                if self.closing:
                    self.app.destroy()
                    return
        self.app.after(160, self.poll)

    def update_sample(self, sample):
        second = sample["seconds"]
        counts = [sample[key] for key in SERIES]
        done = sum(pair[0] for pair in counts)
        total = max(done, sum(pair[1] for pair in counts))
        fraction = done / total if total else 0
        self.percent.config(text=f"{min(99, int(fraction * 100))}%")
        self.paint_bar(self.total, fraction, COLORS[0])
        if not self.stop_signal.exists():
            phase = "Reading manifests" if sample["scanning"] else "Building modules and pipelines"
            self.phase.config(text=f"{phase}    {done:,} / {total:,}")

        self.samples.append((second, *(pair[0] for pair in counts)))
        while len(self.samples) > 1 and self.samples[1][0] <= second - 1800:
            self.samples.popleft()
        previous = next((point for point in reversed(self.samples) if point[0] <= second - 60), self.samples[0])
        span = second - previous[0]
        rates = [max(0, pair[0] - count) * 60 / span if span else 0
                 for pair, count in zip(counts, previous[1:])]
        remaining = (total - done) * 60 / sum(rates) if sum(rates) and total > done and not sample["scanning"] else None
        finish = (datetime.now() + timedelta(seconds=remaining)).strftime("%H:%M") if remaining is not None else "—"
        self.timing.config(text=f"Elapsed  {duration(second)}    Remaining  {duration(remaining)}    Finish  {finish}")

        for name, color, (count, planned), rate in zip(SERIES, COLORS, counts, rates):
            label, bar, note = self.category[name]
            label.config(text=f"{count:,} / {planned:,}")
            self.paint_bar(bar, count / planned if planned else 0, color)
            remaining_item = max(0, planned - count)
            estimate = duration(remaining_item * 60 / rate if rate and remaining_item else None)
            note.config(text=f"{remaining_item:,} remaining    {rate:.0f}/min    ETA {estimate}")

        for name, boundary, message in (("half", .50, "50% of known work processed"),
                                        ("ninety", .90, "90% of known work processed")):
            if name not in self.milestones and fraction >= boundary and not sample["scanning"]:
                self.milestones[name] = f"{duration(second)}   {message}"
        if sample["memory_paused"] and "ram" not in self.milestones:
            self.milestones["ram"] = f"{duration(second)}   Memory pause"
        self.event_text.config(text="\n".join(reversed(self.milestones.values())))

        if self.sample is None or second - self.sample["seconds"] >= 10:
            if self.sample is not None:
                deltas = [max(0, count - self.sample[key][0]) for key, (count, _) in zip(SERIES, counts)]
                self.batches.appendleft(f"{duration(second)}   +{deltas[0]+deltas[1]} modules · +{deltas[2]} pipelines")
                self.batch_text.config(text="\n".join(self.batches))
            self.sample = sample

        self.activity.config(text=f"{sample['running']} active jobs on {sample['workers']} workers")
        self.ram.config(text=f"Available RAM {sample['ram_free']/GIB:.1f} GiB   ·   Precook {sample['process_ram']/GIB:.1f} GiB")
        if sample["ram_total"]:
            self.paint_bar(self.ram_bar, 1 - sample["ram_free"] / sample["ram_total"], COLORS[1])
        self.cpu.config(text=f"CPU {sample['system_cpu']:.0f}% of {sample['system_cores']} threads   ·   Precook {sample['process_cpu']:.0f}%")
        self.paint_bar(self.cpu_bar, sample["system_cpu"] / 100, COLORS[0])
        state = "Waiting for available memory" if sample["memory_paused"] else "Memory admission open"
        self.memory.config(text=f"{state}   ·   {sample['failures']} failed records")
        if second % 4 == 1:
            self.draw_chart()

    def draw_chart(self):
        chart = self.chart
        chart.delete("all")
        w, h = chart.winfo_width(), chart.winfo_height()
        left, bottom = 36, max(22, h - 21)
        top, right = 7, max(left + 1, w - 19)
        latest = self.samples[-1][0] if self.samples else 0
        minutes = min(30, max(1, (latest + 59) // 60))
        for position in (0, 1 / 3, 2 / 3, 1):
            x = left + (right - left) * position
            seconds_ago = round(minutes * 60 * (1 - position))
            label = "Now" if position == 1 else f"−{seconds_ago // 60}m" if seconds_ago % 60 == 0 else f"−{seconds_ago}s"
            chart.create_text(x, bottom + 10, text=label, fill=MUTED)
        buckets = {}
        for point in self.samples:
            buckets[point[0] // min(15, minutes * 2)] = point
        points = []
        for before, after in zip(list(buckets.values()), list(buckets.values())[1:]):
            span = after[0] - before[0]
            points.append((after[0], *(max(0, y - x) * 60 / span for x, y in zip(before[1:], after[1:]))))
        limit = max(4, max((value for point in points for value in point[1:]), default=0))
        for step in range(5):
            y = bottom - (bottom - top) * step / 4
            chart.create_line(left, y, right, y, fill=TRACK)
            chart.create_text(left - 7, y, text=f"{limit * step / 4:.0f}", fill=MUTED, anchor="e")
        if len(points) > 1:
            for i, color in enumerate(COLORS, 1):
                coords = []
                for point in points:
                    coords.extend((right - (latest - point[0]) * (right - left) / (60 * minutes),
                                   bottom - point[i] / limit * (bottom - top)))
                chart.create_line(coords, fill=color, width=2)


def main():
    parser = argparse.ArgumentParser(description="Prepare AnyPS5 Vulkan caches and monitor shader compilation.")
    parser.add_argument("--binary", type=Path, default=defaults())
    parser.add_argument("--work", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=28_800, metavar="SECONDS")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    root = tk.Tk()
    Dashboard(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
