"""Demo overlay frames and mp4 writer for the MuJoCo conveyor demo.

Frame layout (1280x720), after the proposal's demo mock-up (slide 11):
  (0, 0)     demo camera view resized to 960x540
  (960, 0)   right column, 320 px: 자연어 지시 / 선택한 행동 (pick · sweep · ignore chips) /
             구간별 처리 시간 (전처리 · 추론 · 실행) / 분류 성공률 / footer (sim time, belt speed, model)
  (0, 540)   bottom strip, 180 px: top-camera thumbnail (VLM input, if given) and a success progress bar
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.config import ROOT

FRAME_W, FRAME_H = 1280, 720
CAM_W, CAM_H = 960, 540
PANEL_X, PANEL_W = CAM_W, FRAME_W - CAM_W     # right column
PAD = 16
FONT_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_CJK_INDEX = 1                            # face 1 of the collection = Noto Sans CJK KR
FONT_FALLBACK = "DejaVuSans.ttf"
ACTIONS = ("pick", "sweep", "ignore")

# palette (RGB): dark panels, light text, one accent per action, green for success
BG = (22, 24, 28)
PANEL = (33, 36, 42)
LINE = (58, 62, 70)
TEXT = (236, 238, 241)
MUTED = (152, 158, 168)
ACTION_RGB = {"pick": (64, 156, 255), "sweep": (255, 160, 48), "ignore": (140, 146, 156)}
OK_RGB = (52, 199, 120)


@dataclass
class StepInfo:
    instruction: str
    action: str | None              # pick | sweep | ignore | None (nothing chosen yet)
    target_label: str | None        # e.g. "red box"
    t_preprocess: float | None      # seconds, None = not yet
    t_infer: float | None
    t_exec: float | None
    success: int
    total: int
    sim_time: float                 # s
    belt_speed: float               # m/s
    model_name: str


# --- text helpers ---------------------------------------------------------------------------
_fonts: dict[int, ImageFont.FreeTypeFont] = {}


def font(size: int) -> ImageFont.FreeTypeFont:
    """Noto Sans CJK KR at `size` px; DejaVu Sans when it is missing (cached per size)."""
    f = _fonts.get(size)
    if f is None:
        try:
            f = ImageFont.truetype(FONT_CJK, size, index=FONT_CJK_INDEX)
        except OSError:
            try:
                f = ImageFont.truetype(FONT_FALLBACK, size)
            except OSError:
                f = ImageFont.load_default(size)
        _fonts[size] = f
    return f


def wrap(text: str, f: ImageFont.FreeTypeFont, max_w: float, max_lines: int = 0) -> list[str]:
    """Greedy word wrap; a word wider than max_w (e.g. Korean without spaces) is split per character.
    With max_lines > 0 the text is cut at that many lines and the last one ends with an ellipsis."""
    lines: list[str] = []
    cur = ""
    for word in text.split():
        cand = f"{cur} {word}" if cur else word
        if f.getlength(cand) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        for ch in word:
            if not cur or f.getlength(cur + ch) <= max_w:
                cur += ch
            else:
                lines.append(cur)
                cur = ch
    if cur:
        lines.append(cur)
    if max_lines and len(lines) > max_lines:
        last = lines[max_lines - 1]
        while last and f.getlength(last + "…") > max_w:
            last = last[:-1].rstrip()
        lines = lines[: max_lines - 1] + [last + "…"]
    return lines


def fmt_t(t: float | None) -> str:
    """Seconds -> 'xx ms' below 1 s, 'x.xx s' otherwise, '—' when None."""
    if t is None:
        return "—"
    return f"{t * 1000:.0f} ms" if t < 1.0 else f"{t:.2f} s"


def _label(d: ImageDraw.ImageDraw, x: int, y: int, text: str) -> int:
    """Small muted section header; returns the y below it."""
    d.text((x, y), text, font=font(12), fill=MUTED)
    return y + 20


# --- frame ---------------------------------------------------------------------------------
def compose_frame(camera_img: Image.Image, top_img: Image.Image | None, info: StepInfo) -> Image.Image:
    """Compose one 1280x720 RGB demo frame from the demo-camera image, the optional top-camera
    image (what the VLM saw) and the current step info."""
    frame = Image.new("RGB", (FRAME_W, FRAME_H), BG)
    frame.paste(camera_img.convert("RGB").resize((CAM_W, CAM_H), Image.BILINEAR), (0, 0))
    d = ImageDraw.Draw(frame)

    # ---- right column -----------------------------------------------------------------------
    d.rectangle([PANEL_X, 0, FRAME_W, FRAME_H], fill=PANEL)
    d.line([PANEL_X, 0, PANEL_X, FRAME_H], fill=LINE, width=1)
    x0, x1 = PANEL_X + PAD, FRAME_W - PAD
    cw = x1 - x0
    y = PAD

    # 자연어 지시
    y = _label(d, x0, y, "자연어 지시 · Instruction")
    f = font(17)
    for line in wrap(info.instruction, f, cw, max_lines=5):
        d.text((x0, y), line, font=f, fill=TEXT)
        y += 24
    y += 14

    # 선택한 행동: three chips, the chosen one filled
    y = _label(d, x0, y, "선택한 행동 · Action")
    gap, chip_h = 8, 36
    chip_w = (cw - 2 * gap) // 3
    f = font(16)
    for i, a in enumerate(ACTIONS):
        cx0 = x0 + i * (chip_w + gap)
        box = [cx0, y, cx0 + chip_w, y + chip_h]
        if a == info.action:
            d.rounded_rectangle(box, radius=8, fill=ACTION_RGB[a])
            col = BG
        else:
            d.rounded_rectangle(box, radius=8, outline=LINE, width=2)
            col = MUTED
        d.text((cx0 + chip_w / 2, y + chip_h / 2), a, font=f, fill=col, anchor="mm")
    y += chip_h + 8
    f = font(14)
    sub = info.target_label if info.target_label else ("대기 중 · waiting" if info.action is None else "")
    for line in wrap(sub, f, cw, max_lines=2):
        d.text((x0, y), line, font=f, fill=MUTED)
        y += 20
    y += 14

    # 구간별 처리 시간
    y = _label(d, x0, y, "구간별 처리 시간 · Latency")
    rows = (("전처리", "preprocess", info.t_preprocess), ("추론", "inference", info.t_infer),
            ("실행", "execute", info.t_exec))
    f, fs = font(16), font(12)
    for ko, en, t in rows:
        d.text((x0, y + 15), ko, font=f, fill=TEXT, anchor="lm")
        d.text((x0 + 56, y + 16), en, font=fs, fill=MUTED, anchor="lm")
        d.text((x1, y + 15), fmt_t(t), font=f, fill=TEXT if t is not None else MUTED, anchor="rm")
        y += 30
        d.line([x0, y, x1, y], fill=LINE)
    # stacked bar: share of the total per segment
    seg = [(ACTION_RGB["ignore"], info.t_preprocess), (ACTION_RGB["pick"], info.t_infer), (OK_RGB, info.t_exec)]
    tot = sum(t for _, t in seg if t)
    y += 10
    d.rectangle([x0, y, x1, y + 8], fill=LINE)
    bx = x0
    for col, t in seg:
        if t and tot > 0:
            w = cw * t / tot
            d.rectangle([bx, y, bx + w, y + 8], fill=col)
            bx += w
    y += 8 + 16

    # 분류 성공률 k / n (xx %)
    y = _label(d, x0, y, "분류 성공률 · Success")
    pct = f"({100 * info.success / info.total:.0f} %)" if info.total else "(— %)"
    d.text((x0, y + 20), f"{info.success} / {info.total}", font=font(28), fill=TEXT, anchor="lm")
    d.text((x1, y + 22), pct, font=font(18), fill=OK_RGB, anchor="rm")
    y += 48

    # footer: sim time, belt speed, model (bottom-anchored)
    fs = font(13)
    fy = FRAME_H - PAD - 4
    for line in reversed(wrap(info.model_name, fs, cw, max_lines=2)):
        d.text((x0, fy), line, font=fs, fill=MUTED, anchor="ls")
        fy -= 18
    d.text((x0, fy), f"t = {info.sim_time:.2f} s    belt {info.belt_speed:.2f} m/s", font=fs, fill=MUTED, anchor="ls")
    d.line([x0, fy - 22, x1, fy - 22], fill=LINE)

    # ---- bottom strip ------------------------------------------------------------------------
    sy = CAM_H
    d.rectangle([0, sy, CAM_W, FRAME_H], fill=BG)
    d.line([0, sy, CAM_W, sy], fill=LINE)
    bx = PAD
    ty = sy + PAD + 20                         # thumbnail / bar top, under a label row
    th = FRAME_H - PAD - ty                    # 128 px
    if top_img is not None:
        _label(d, PAD, sy + PAD, "카메라 영상 (top) · VLM input")
        thumb = top_img.convert("RGB")
        s = min(400 / thumb.width, th / thumb.height)
        thumb = thumb.resize((max(1, round(thumb.width * s)), max(1, round(thumb.height * s))), Image.BILINEAR)
        frame.paste(thumb, (PAD, ty))
        d.rectangle([PAD, ty, PAD + thumb.width, ty + thumb.height], outline=LINE, width=1)
        bx = PAD + thumb.width + 24
    k, n = info.success, info.total
    _label(d, bx, sy + PAD, f"분류 진행 · Progress   {k} / {n}   {pct}")
    by = ty + th // 2 - 10
    d.rounded_rectangle([bx, by, CAM_W - PAD, by + 20], radius=6, fill=LINE)
    if n and k > 0:
        d.rounded_rectangle([bx, by, bx + (CAM_W - PAD - bx) * min(k / n, 1.0), by + 20], radius=6, fill=OK_RGB)
    return frame


# --- video ---------------------------------------------------------------------------------
class VideoWriter:
    """mp4 writer (imageio + imageio-ffmpeg, libx264 / yuv420p). Frames must be 1280x720 RGB."""

    def __init__(self, path: str | Path, fps: int = 30, quality: int = 8) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.frames = 0
        self._writer = imageio.get_writer(str(self.path), fps=fps, codec="libx264", pixelformat="yuv420p",
                                          macro_block_size=None, quality=quality)

    def add(self, frame: Image.Image | np.ndarray) -> None:
        arr = np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame, dtype=np.uint8)
        if arr.shape != (FRAME_H, FRAME_W, 3):
            raise ValueError(f"frame must be {FRAME_W}x{FRAME_H} RGB, got shape {arr.shape}")
        self._writer.append_data(arr)
        self.frames += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --- self-test -----------------------------------------------------------------------------
def _selftest() -> None:
    from sim.config import INSTRUCTIONS

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    mp4, png = out / "demo_overlay_test.mp4", out / "demo_overlay_test.png"
    cam = Image.new("RGB", (640, 480), (70, 110, 150))     # placeholder demo camera (4:3 -> stretched to 16:9)
    top = Image.new("RGB", (1024, 512), (180, 180, 180))   # placeholder top camera (2:1)
    instr_ko = "빨간 박스는 담고, 파란 박스는 밀어내라. 나머지 물체는 그대로 지나가게 둔다."
    instr_en = INSTRUCTIONS["color"][0]
    model = "Qwen/Qwen3-VL-8B-Instruct"

    fps, secs = 30, 2
    n_frames = fps * secs
    with VideoWriter(mp4, fps=fps) as vw:
        for i in range(n_frames):
            p = i / n_frames
            info = StepInfo(
                instruction=instr_ko if i < n_frames // 2 else instr_en,
                action=(None, "pick", "sweep", "ignore")[(i // 15) % 4],
                target_label=("red box", "blue cylinder", None, "green box")[(i // 15) % 4],
                t_preprocess=0.012 if p > 0.1 else None,
                t_infer=1.84 if p > 0.4 else None,
                t_exec=2.31 if p > 0.7 else None,
                success=min(i // 10, 6), total=8,
                sim_time=i / fps * 5, belt_speed=0.10, model_name=model,
            )
            frame = compose_frame(cam, top if i % 40 < 30 else None, info)
            assert frame.size == (FRAME_W, FRAME_H) and frame.mode == "RGB", (frame.size, frame.mode)
            vw.add(frame)
    frame.save(png)
    assert vw.frames == n_frames

    # read the file back
    rd = imageio.get_reader(str(mp4))
    n_read = rd.count_frames()
    first = rd.get_data(0)
    rd.close()
    assert n_read == n_frames, (n_read, n_frames)
    assert first.shape == (FRAME_H, FRAME_W, 3), first.shape

    # text helpers
    f = font(17)
    lines = wrap(instr_ko, f, PANEL_W - 2 * PAD)
    assert len(lines) >= 2 and all(f.getlength(ln) <= PANEL_W - 2 * PAD for ln in lines), lines
    assert fmt_t(None) == "—" and fmt_t(0.012) == "12 ms" and fmt_t(1.84) == "1.84 s"
    # the camera image must sit at (0,0) and the panel must contain text (not a flat colour)
    arr = np.asarray(frame)
    assert tuple(arr[10, 10]) == tuple(np.asarray(cam)[0, 0]), arr[10, 10]
    assert arr[:, PANEL_X + PAD:].std() > 10

    print(f"font: {font(17).getname()}")
    print(f"frame: {frame.size[0]}x{frame.size[1]} {frame.mode}; wrapped instruction: {lines}")
    print(f"video: {mp4} frames={n_read} fps={fps} size={mp4.stat().st_size} B first_frame={first.shape}")
    print(f"png: {png}")
    print("selftest OK")


if __name__ == "__main__":
    _selftest()
