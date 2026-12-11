#!/usr/bin/env python3
"""A/B benchmark harness for Spectral Tracing in `tela` (run on h3box; --dry-run needs no GPU).

Arms per preset:
  base                       --spectral-trace off
  fixed_<k>                  --spectral-trace fixed --spectral-schedule <WxH@step,...>   (Phase 1)
  online_d<delta>            --spectral-trace on --spectral-delta <d> --spectral-calib <json> (Phase 2)

Inputs are never invented: pass --case-json (h3-model-eval/cases/*/case.json) or
--prompt-file (+ --ref/--seed). A canonical_scenes.md prompt file yields the Nth fenced block
and the seed/refs declared in its scene section.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TELA = r"C:\Users\user\AppData\Local\tela\bin\tela.exe"
DWD4 = "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"
PIH3_CKPT = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
BASE_CKPT = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
SPARK_TOPK = 0.05  # "Spark 95%" = 95% sparsity = keep the top 5% (tela --spark-topk is the KEPT fraction)
SPARK_WARMUP = 0

PIH3_COMMON = ["--sampler", "piflow", "--steps", "4", "--shift", "12/3", "--cfg", "1.0", "--lora", "none",
               "--dwd-adapter", DWD4, "--pih3-f1-audio", "on", "--audio", "generate"]


@dataclass(frozen=True)
class Preset:
    name: str
    width: int
    height: int
    frames: int
    checkpoint: str
    flags: tuple[str, ...]
    quant: tuple[str, ...]
    steps: int
    fixed_schedules: tuple[tuple[str, str], ...]  # (label, schedule) with steps for a 4-step run
    ext: str = "mp4"


def scale_schedule(schedule: str, steps: int, base_steps: int = 4) -> str:
    """Rescale '@step' indices from a 4-step schedule to `steps` (proportional)."""
    def sub(m: re.Match) -> str:
        return f"{m.group(1)}@{round(int(m.group(2)) * steps / base_steps)}"
    return re.sub(r"(\d+x\d+)@(\d+)", sub, schedule)


_S720 = (("a", "30x54@0,38x68@1,46x80@2"), ("b", "32x56@0,46x80@2"))
_S1080 = (("a", "46x80@0,58x102@1,68x120@2"),)

PRESETS: dict[str, Preset] = {
    "pih3_720p": Preset("pih3_720p", 1280, 736, 362, PIH3_CKPT, tuple(PIH3_COMMON),
                        ("dit=int8", "attn=fp4"), 4, _S720),
    "pih3_1080p": Preset("pih3_1080p", 1920, 1088, 362, PIH3_CKPT, tuple(PIH3_COMMON),
                         ("dit=int8", "attn=fp4"), 4, _S1080),
    "base16_720p": Preset("base16_720p", 1280, 736, 362, BASE_CKPT, ("--steps", "16", "--audio", "generate"),
                          ("dit=int8",), 16, tuple((k, scale_schedule(v, 16)) for k, v in _S720)),
    "base16_1080p": Preset("base16_1080p", 1920, 1088, 362, BASE_CKPT, ("--steps", "16", "--audio", "generate"),
                           ("dit=int8",), 16, tuple((k, scale_schedule(v, 16)) for k, v in _S1080)),
    "h3image_2k": Preset("h3image_2k", 2048, 2048, 1, BASE_CKPT, ("--audio", "none"),
                         ("dit=int8",), 16, (), ext="png"),
}


# ----------------------------------------------------------------------------- inputs


@dataclass
class Case:
    name: str
    prompt: str
    seed: int
    refs: list[str] = field(default_factory=list)
    duration_s: float | None = None


def _resolve_ref(case_dir: Path, ref: str) -> str:
    for cand in (Path(ref), case_dir / ref, case_dir / "refs" / ref, case_dir.parent.parent / "refs" / ref):
        if cand.exists():
            return str(cand)
    return str(case_dir / ref)  # keep a deterministic path; existence is checked on a real run


def load_case_json(path: Path) -> Case:
    d = json.loads(path.read_text())
    clip = d["clips_json"][0]
    refs = d.get("ref_images") or d.get("refs") or []
    dur = clip.get("duration")
    return Case(
        name=slugify(str(d.get("id", path.parent.name))),
        prompt=clip["prompt"],
        seed=int(clip.get("seed", d.get("seed", 42))),
        refs=[_resolve_ref(path.parent, r) for r in refs],
        duration_s=float(dur) if dur not in (None, "") else None,
    )


def slugify(text: str, limit: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:limit] or "case"


def load_prompt_file(path: Path, block: int, seed: int | None, refs: list[str]) -> Case:
    text = path.read_text()
    if path.suffix.lower() != ".md":
        if seed is None:
            raise SystemExit("--prompt-file (non-.md) needs --seed (never invent a seed)")
        return Case(path.stem, text.strip(), seed, refs)
    fences = list(re.finditer(r"```(?:text)?\n(.*?)```", text, re.S))
    if block >= len(fences):
        raise SystemExit(f"{path} has only {len(fences)} fenced blocks (asked for {block})")
    m = fences[block]
    head = text[: m.start()]
    section = head[head.rfind("\n## ") + 1:] if "\n## " in head else head
    found = re.findall(r"--seed\s+(-?\d+)", section)
    use_seed = seed if seed is not None else (int(found[-1]) if found else None)
    if use_seed is None:
        raise SystemExit(f"no --seed in the section above block {block}; pass --seed")
    title = re.match(r"#+\s*(.+)", section)
    return Case(slugify(title.group(1)) if title else f"block{block}", m.group(1).strip(), use_seed, refs)


# ----------------------------------------------------------------------------- command matrix


@dataclass
class Arm:
    key: str
    mode: str  # off | fixed | on
    schedule: str | None = None
    delta: float | None = None


def build_arms(preset: Preset, deltas: list[float], include: set[str]) -> list[Arm]:
    arms = [Arm("base", "off")]
    if "fixed" in include:
        arms += [Arm(f"fixed_{k}", "fixed", schedule=s) for k, s in preset.fixed_schedules]
    if "online" in include:
        arms += [Arm(f"online_d{d:g}", "on", delta=d) for d in deltas]
    return arms


def build_command(tela: str, preset: Preset, case: Case, arm: Arm, out: Path, prompt_path: Path, *, spectral_calib: str | None,
                  frames: int | None, spark_topk: float, spark_warmup: float, checkpoint: str | None) -> list[str]:
    cmd = [tela, "render", "--checkpoint", checkpoint or preset.checkpoint]
    for q in preset.quant:
        cmd += ["--quant", q]
    cmd += list(preset.flags)
    cmd += ["--spark", "on", "--spark-topk", f"{spark_topk:g}",
            "--spark-warmup", f"{spark_warmup:g}"]
    cmd += ["--width", str(preset.width), "--height", str(preset.height),
            "--frames", str(frames or preset.frames), "--seed", str(case.seed)]
    for r in case.refs:
        cmd += ["--ref", r]
    cmd += ["--prompt", f"@{prompt_path}", "-o", str(out)]
    cmd += ["--spectral-trace", arm.mode]
    if arm.mode == "fixed":
        cmd += ["--spectral-schedule", arm.schedule or ""]
    if arm.mode == "on":
        cmd += ["--spectral-delta", f"{arm.delta:g}", "--spectral-calib", spectral_calib or "<spectral_calib.json>"]
    return cmd


# ----------------------------------------------------------------------------- stderr parsing

_PERF = re.compile(r"\[tela:perf\].*")
_KV_S = re.compile(r"\b(enc|dit|vae|total|wall)=([0-9.]+)s")
_SPEC = re.compile(r"(?:\[spectral\]|^\s*spectral(?=\s))(?P<body>.*)")
_SIZE_CHG = re.compile(r"(?P<a>\d+)x(?P<b>\d+)\s*(?:->|→|=>)\s*(?P<c>\d+)x(?P<d>\d+)")
_STEP = re.compile(r"\bstep[ =:]+(\d+)")
_TIME = re.compile(r"\bt[ =:]+([0-9.]+)")
_TV = re.compile(r"\btv=(?:[0-9.]+\s*(?:->|→|=>)\s*)?([0-9.]+)")


def parse_tela_log(text: str) -> dict:
    """Pull stage timings and [spectral] transitions out of tela's stderr."""
    out: dict = {"stages": {}, "transitions": [], "spectral_lines": []}
    for line in text.splitlines():
        if _PERF.search(line):
            for k, v in _KV_S.findall(line):
                out["stages"][k] = float(v)
        m = _SPEC.search(line)
        if m:
            out["spectral_lines"].append(line.strip())
            ch = _SIZE_CHG.search(m.group("body"))
            if ch:
                st = _STEP.search(m.group("body"))
                tm = _TV.search(m.group("body")) or _TIME.search(m.group("body"))
                out["transitions"].append({
                    "from": f"{ch['a']}x{ch['b']}", "to": f"{ch['c']}x{ch['d']}",
                    "step": int(st.group(1)) if st else None,
                    "t": float(tm.group(1)) if tm else None,
                })
    out["dit_s"] = out["stages"].get("dit")
    out["total_s"] = out["stages"].get("total")
    return out


# ----------------------------------------------------------------------------- metrics (no GPU)


def _optional_cv2():
    try:
        import cv2  # noqa: PLC0415
    except ImportError:
        return None
    return cv2


def _read_image_gray(path: Path):
    import numpy as np  # noqa: PLC0415

    cv2 = _optional_cv2()
    if cv2 is not None:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return None if img is None else img
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def _gray_frames(path: Path, max_frames: int):
    import numpy as np  # noqa: PLC0415

    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        img = _read_image_gray(path)
        return [] if img is None else [img]
    cv2 = _optional_cv2()
    if cv2 is None:
        return []
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = set(np.linspace(0, max(total - 1, 0), min(max_frames, max(total, 1))).astype(int).tolist()) if total else None
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if idx is None or i in idx:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        i += 1
        if len(frames) >= max_frames:
            break
    return frames


def laplacian_variance(gray) -> float:
    import numpy as np  # noqa: PLC0415

    g = np.pad(gray.astype(np.float64), 1, mode="reflect")
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def resize_gray(gray, height: int, width: int):
    import numpy as np  # noqa: PLC0415

    cv2 = _optional_cv2()
    if cv2 is not None:
        return cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    from PIL import Image  # noqa: PLC0415

    return np.asarray(Image.fromarray(gray).resize((width, height), Image.BOX), dtype=np.uint8)


def acutance_half(gray) -> float:
    """Fraction of spectral power above half the Nyquist radius (higher = more fine detail)."""
    import numpy as np  # noqa: PLC0415

    g = gray.astype(np.float64)
    g = g - g.mean()
    p = np.abs(np.fft.fft2(g)) ** 2
    h, w = g.shape
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])  # cycles/pixel, Nyquist = 0.5
    tot = p.sum()
    return float(p[r > 0.25].sum() / tot) if tot > 0 else 0.0


def psnr(a, b) -> float:
    import numpy as np  # noqa: PLC0415

    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(255.0**2 / mse)


def audio_rms_db(path: Path) -> float | None:
    import shutil  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    if not shutil.which("ffmpeg") or path.suffix.lower() in (".png", ".jpg"):
        return None
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True)
    if r.returncode != 0 or not r.stdout:
        return None
    x = np.frombuffer(r.stdout, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
    return 20.0 * math.log10(max(rms, 1e-9))


def compute_video_metrics(path: Path, base: Path | None = None, max_frames: int = 12) -> dict:
    """lap_sharpness (mean Laplacian variance), acut_half, psnr_vs_base, audio_rms_db. CPU only."""
    import numpy as np  # noqa: PLC0415

    frames = _gray_frames(path, max_frames)
    if not frames:
        return {"lap_sharpness": None, "acut_half": None, "psnr_vs_base": None, "audio_rms_db": None}
    res = {
        "lap_sharpness": float(np.mean([laplacian_variance(g) for g in frames])),
        "acut_half": float(np.mean([acutance_half(g) for g in frames])),
        "psnr_vs_base": None,
        "audio_rms_db": audio_rms_db(path),
    }
    if base is not None and base != path:
        bf = _gray_frames(base, max_frames)
        n = min(len(bf), len(frames))
        if n:
            vals = []
            for a, b in zip(frames[:n], bf[:n]):
                if a.shape != b.shape:
                    b = resize_gray(b, a.shape[0], a.shape[1])
                vals.append(psnr(a, b))
            res["psnr_vs_base"] = float(np.mean(vals))
    return res


# ----------------------------------------------------------------------------- scoreboard

COLUMNS = ["arm", "wall_s", "dit_s", "speedup", "transitions", "lap_sharpness", "acut_half", "psnr_vs_base",
           "audio_rms_db"]


def _fmt(v, nd=2) -> str:
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def fmt_transitions(trs: list[dict]) -> str:
    if not trs:
        return "-"
    return " ".join(f"{t['to']}@{t['step'] if t['step'] is not None else '?'}" for t in trs)


def scoreboard_rows(results: list[dict]) -> list[dict]:
    base = next((r for r in results if r["arm"] == "base"), None)
    base_wall = base.get("wall_s") if base else None
    rows = []
    for r in results:
        wall = r.get("wall_s")
        rows.append({**r, "speedup": (base_wall / wall) if base_wall and wall else None})
    return rows


def markdown_table(results: list[dict]) -> str:
    rows = scoreboard_rows(results)
    out = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] * len(COLUMNS)) + "|"]
    for r in rows:
        cells = [
            r["arm"], _fmt(r.get("wall_s"), 1), _fmt(r.get("dit_s"), 1),
            "-" if r["speedup"] is None else f"{r['speedup']:.2f}x",
            fmt_transitions(r.get("transitions") or []),
            _fmt(r.get("lap_sharpness"), 1), _fmt(r.get("acut_half"), 4),
            _fmt(r.get("psnr_vs_base"), 2), _fmt(r.get("audio_rms_db"), 1),
        ]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- run


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), required=True)
    ap.add_argument("--tela-bin", default=DEFAULT_TELA)
    ap.add_argument("--case-json")
    ap.add_argument("--prompt-file")
    ap.add_argument("--prompt-block", type=int, default=0, help="Nth fenced block when --prompt-file is .md")
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--frames", type=int, help="override preset frame count (e.g. 125)")
    ap.add_argument("--arms", default="fixed,online", help="comma list from: fixed,online (base always runs)")
    ap.add_argument("--delta", type=float, action="append", help="online delta (repeatable); default 0.01")
    ap.add_argument("--delta-sweep", action="store_true", help="shorthand for --delta 0.005 0.01 0.02")
    ap.add_argument("--spectral-calib", default="spectral_calib.json")
    ap.add_argument("--spark-topk", type=float, default=SPARK_TOPK)
    ap.add_argument("--spark-warmup", type=float, default=SPARK_WARMUP)
    ap.add_argument("--checkpoint")
    ap.add_argument("--outdir", default="bench_spectral_out")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def resolve_case(args: argparse.Namespace) -> Case:
    if args.case_json:
        case = load_case_json(Path(args.case_json))
        if args.seed is not None:
            case.seed = args.seed
        if args.ref:
            case.refs = list(args.ref)
        return case
    if args.prompt_file:
        return load_prompt_file(Path(args.prompt_file), args.prompt_block, args.seed, list(args.ref))
    raise SystemExit("provide --case-json or --prompt-file (prompts are never invented)")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    preset = PRESETS[args.preset]
    case = resolve_case(args)
    deltas = [0.005, 0.01, 0.02] if args.delta_sweep else (args.delta or [0.01])
    include = {x.strip() for x in args.arms.split(",") if x.strip()}
    if bad := include - {"fixed", "online"}:
        raise SystemExit(f"unknown --arms {sorted(bad)}")
    arms = build_arms(preset, deltas, include)
    root = Path(args.outdir) / f"{preset.name}__{case.name}"
    prompt_path = root / "prompt.txt"

    plan = []
    for arm in arms:
        out = root / arm.key / f"out.{preset.ext}"
        plan.append((arm, out, build_command(args.tela_bin, preset, case, arm, out, prompt_path,
                                             spectral_calib=args.spectral_calib, frames=args.frames,
                                             spark_topk=args.spark_topk, spark_warmup=args.spark_warmup, checkpoint=args.checkpoint)))

    print(f"# preset={preset.name} {preset.width}x{preset.height} frames={args.frames or preset.frames} "
          f"seed={case.seed} case={case.name!r} refs={len(case.refs)} arms={[a.key for a, _, _ in plan]}")
    if args.dry_run:
        print(f"# output layout: {root}/<arm>/{{out.{preset.ext},stderr.log,result.json}}, {root}/scoreboard.{{md,json}}")
        for arm, out, cmd in plan:
            print(f"[{arm.key}] {' '.join(shlex.quote(c) for c in cmd)}")
        print("# dry-run: nothing executed")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(case.prompt)
    results: list[dict] = []
    base_out = root / "base" / f"out.{preset.ext}"
    for arm, out, cmd in plan:
        out.parent.mkdir(parents=True, exist_ok=True)
        walls = []
        parsed: dict = {}
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            walls.append(time.perf_counter() - t0)
            (out.parent / "stderr.log").write_text(proc.stderr)
            if proc.returncode != 0:
                print(f"[{arm.key}] tela exited {proc.returncode}; see {out.parent / 'stderr.log'}", file=sys.stderr)
                break
            parsed = parse_tela_log(proc.stderr)
        rec = {"arm": arm.key, "cmd": cmd, "wall_s": min(walls) if walls else None,
               "dit_s": parsed.get("dit_s"), "transitions": parsed.get("transitions", []),
               "stages": parsed.get("stages", {})}
        if out.exists():
            rec.update(compute_video_metrics(out, base_out if arm.key != "base" else None))
        (out.parent / "result.json").write_text(json.dumps(rec, indent=1))
        results.append(rec)
    table = markdown_table(results)
    (root / "scoreboard.md").write_text(table + "\n")
    (root / "scoreboard.json").write_text(json.dumps(scoreboard_rows(results), indent=1))
    print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
