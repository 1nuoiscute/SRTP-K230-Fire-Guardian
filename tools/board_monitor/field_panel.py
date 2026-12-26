"""Tk field view. No device writes, even when exporting calibration."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from field_session import config, live_state, packet, preview, read_session
from fusion import outside_fraction

COLORS = ("#39d6ce", "#ffad65")


class FieldPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=10)
        self.sessions = []
        self.roi = None
        self.capture = self.photo = self.image = self.start = self.timer = None
        self.live = (None, None, "")
        self.probe = self.loaded = None
        top = ttk.Frame(self)
        top.pack(fill="x")
        for label, fn in (("实时 / 监控录像", self.reset), ("打开 VIS2 / JSON", self.load),
                          ("双 ABI 对比", lambda: self.load(True)), ("视频 / 截图", self.media),
                          ("播放 / 暂停", self.play), ("导出 roi.conf", self.export)):
            ttk.Button(top, text=label, command=fn).pack(side="left", padx=3)
        self.lights = {}
        for name in ("FAULT", "VIS_STALE", "BRIDGE_FREEZE"):
            light = tk.Label(top, text="● "+name, fg="#75869a")
            light.pack(side="right", padx=4)
            self.lights[name] = light
        self.notice = ttk.Label(self, text="选择视频或截图，在原画面拖选灶台。青色 v25，橙色 v24。")
        self.notice.pack(anchor="w", pady=5)
        self.detail = tk.Label(self, justify="left", anchor="w", height=4, font=("Microsoft YaHei UI", 10))
        self.detail.pack(side="bottom", fill="x")
        self.scale = tk.Scale(self, orient="horizontal", from_=0, to=0, command=self.draw)
        self.scale.pack(side="bottom", fill="x")
        self.canvas = tk.Canvas(self, bg="#101e30", highlightthickness=0, height=310)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.bind("<Map>", self.draw)
        self.canvas.bind("<Button-1>", self.begin)
        self.canvas.bind("<Button-3>", self.begin)
        self.canvas.bind("<B3-Motion>", lambda e: self.drag(e, True))
        self.canvas.bind("<ButtonRelease-3>", lambda e: self.drag(e, True))
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.drag)

    def pause(self):
        if self.timer:
            self.after_cancel(self.timer)
            self.timer = None

    def reset(self):
        self.pause()
        self.sessions = []
        self.loaded = None
        if self.capture is not None:
            self.capture.release()
        self.capture = self.image = self.roi = self.probe = None
        self.scale.config(to=0)
        self.draw()

    def update_raw(self, raw):
        e = None
        try:
            e, progress = live_state(raw)
            line = raw.get("vision_v2", "")
            self.live = (packet(line) if line else None, e, progress)
        except (ValueError, OverflowError) as exc:
            self.live = (None, e, str(exc))
        if self.winfo_ismapped() and not self.sessions and self.capture is None and self.image is None:
            self.draw()

    def load(self, compare=False):
        name = self.loaded if compare and self.loaded else filedialog.askopenfilename(title="选择 vision.v2 或离线 JSON")
        if not name:
            return
        path = Path(name)
        paths = [path]
        if compare:
            paths = [Path(str(path).replace("vendor80_640", "native1_640x384")),
                     Path(str(path).replace("native1_640x384", "vendor80_640"))]
            if paths[0] == paths[1] or not all(p.exists() for p in paths):
                other = filedialog.askopenfilename(title="选择同视频的另一会话")
                if not other:
                    return
                paths = [path, Path(other)]
        try:
            sessions = list(map(read_session, paths))
            if compare and (sessions[0][2] != sessions[1][2] or
                            sessions[0][0][0].model == sessions[1][0][0].model):
                raise ValueError("需要相同时间轴的两套模型")
            self.pause()
            if self.capture is not None:
                self.capture.release()
            self.capture = self.image = self.probe = None
            self.loaded = name
            self.sessions = sessions
            self.roi = sessions[0][3]
            self.scale.config(to=len(sessions[0][0])-1)
            self.scale.set(0)
            self.draw()
        except (OSError, ValueError, KeyError, TypeError, ImportError, IndexError) as exc:
            self.notice.config(text=f"无法加载会话  {exc}")

    def media(self):
        name = filedialog.askopenfilename(title="选择原始未旋转画面")
        if not name:
            return
        try:
            import cv2
            cap = cv2.VideoCapture(name)
            ok, image = cap.read()
            if not ok:
                raise ValueError("无法解码")
            if self.sessions:
                frame = self.sessions[0][0][0]
                if image.shape[1]*frame.height != image.shape[0]*frame.width:
                    cap.release()
                    raise ValueError("画幅不符，请使用原图或返回实时页清空会话")
            self.pause()
            if self.capture is not None:
                self.capture.release()
            self.image = image
            self.capture = cap if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 1 else None
            if not self.sessions:
                self.scale.config(to=max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1))
                self.scale.set(0)
            self.draw()
        except (ImportError, ValueError, OverflowError) as exc:
            self.notice.config(text=str(exc))

    def play(self):
        if self.timer:
            self.pause()
            return
        if self.scale.get() >= int(self.scale["to"]):
            self.scale.set(0)
        self.advance()

    def advance(self):
        self.timer = None
        i = self.scale.get()
        if i < int(self.scale["to"]):
            if self.sessions:
                times = self.sessions[0][2]
                delay = times[i+1]-times[i]
            else:
                import cv2
                delay = round(1000/max(1, self.capture.get(cv2.CAP_PROP_FPS)))
            def step():
                self.scale.set(i+1)
                self.advance()
            self.timer = self.after(max(1, min(60000, delay)), step)

    def point(self, e):
        x, y, w, h = self.viewport
        return tuple(min(1, max(0, v)) for v in ((e.x-x)/w, (e.y-y)/h))

    def begin(self, e):
        self.pause()
        self.start = self.point(e)

    def drag(self, e, probe=False):
        if self.start is None:
            return
        x, y = self.start
        r, b = self.point(e)
        roi = (min(x,r), min(y,b), max(x,r), max(y,b))
        if probe:
            self.probe = (*roi, 1) if roi[0] < roi[2] and roi[1] < roi[3] else None
            self.draw()
            return
        try:
            config(roi)
            self.roi = tuple(round(v, 6) for v in roi)
        except ValueError:
            self.roi = None
        self.draw()

    def export(self):
        try:
            text = config(self.roi or ())
            name = filedialog.asksaveasfilename(initialfile="roi.conf", title="保存配置片段")
            if name:
                Path(name).write_bytes(text.encode("ascii"))
                self.notice.config(text=f"已保存 {name}")
        except (OSError, ValueError) as exc:
            self.notice.config(text=str(exc))

    def draw(self, *_):
        i = self.scale.get()
        rows = []
        standalone = self.image is not None and not self.sessions
        for frames, states, times, _, changes in self.sessions:
            i = min(i, len(frames)-1)
            rows.append((frames[i], states[i], changes or "无板端日志"))
        if not rows and not standalone:
            rows.append(self.live)
        c = self.canvas
        c.delete("all")
        width, height = c.winfo_width(), c.winfo_height()
        first = rows[0][0] if rows else None
        if self.capture is not None:
            import cv2
            if self.sessions:
                self.capture.set(cv2.CAP_PROP_POS_MSEC, self.sessions[0][2][i]-self.sessions[0][2][0])
            else:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, self.image = self.capture.read()
            if not ok:
                self.pause()
                self.detail.config(text="")
                self.notice.config(text="视频帧不可用")
                return
        w, h = (first.width, first.height) if first else (
            self.image.shape[1::-1] if self.image is not None else (16, 9))
        ratio = min(width/w, height/h)
        w, h = max(1, int(w*ratio)), max(1, int(h*ratio))
        x, y = (width-w)//2, (height-h)//2
        self.viewport = x,y,w,h
        if self.image is not None:
            import cv2
            data = cv2.imencode(".ppm", cv2.resize(self.image, (w,h)))[1].tobytes()
            self.photo = tk.PhotoImage(data=data, format="PPM")
            c.create_image(x,y,image=self.photo,anchor="nw")
        c.create_rectangle(x,y,x+w,y+h,outline="#44627d")

        def rect(box, color, title, offset=0):
            a,b,r,d = box[:4]
            c.create_rectangle(x+a*w,y+b*h,x+r*w,y+d*h,outline=color,width=2)
            c.create_text(x+a*w+4,y+b*h+4+offset,anchor="nw",fill=color,text=title)

        if self.roi:
            rect(self.roi, "#adf276", "ROI")
        if self.probe and self.roi:
            fraction = outside_fraction(self.probe, self.roi)
            rect(self.probe, "#ff91d3", f"模拟框 {fraction:.1%} "+("越界" if fraction >= .35 else "未越界"))
        lines, alarms = [], set()
        for j, (f, e, changes) in enumerate(rows):
            label = "等待 VIS2"
            if f:
                label = {"57a2":"v25", "baf9":"v25", "c3d2":"v24", "04b9":"v24"}.get(f.model[:4], f.model)
                label += f"  {f.width}×{f.height}  {f.ms} ms  #{f.seq}  {len(f.boxes)}/{f.total} 框"
                for box in f.boxes:
                    title = f"{label.split()[0]} {box[4]:.0%}"
                    if self.roi:
                        title += f"  越界 {outside_fraction(box, self.roi):.1%}"
                    rect(box, COLORS[j], title, j*18)
                if self.roi:
                    history = self.sessions[j][0][:i+1] if self.sessions else [f]
                    hits,n,state = preview(history, self.roi)[-1]
                    label += f"  预览 {hits}/{n} {state}" if self.sessions else "  单帧预览"
            lines.append(label+"    "+changes)
            if e:
                alarms.update((e["fault"],e["vision"]))
                lines.append(f"{e['level']}  {e['valve']}  {e['reason']}  {e['fault']} {e['vision']}    "
                             f"气体 {e['gas_mv']} mV    火焰 {e['flame_mv']} mV    "
                             f"温度 {e['temp_c']} °C    温升 {e['rise_c']} °C")
            else:
                lines.append("暂无守护事件")
        for name, light in self.lights.items():
            light.config(fg="#c43532" if name in alarms else "#75869a")
        self.detail.config(text="\n".join(lines))
        self.notice.config(text=("左键框灶台，右键试画检测框" if not self.roi else config(self.roi).splitlines()[1])
                           +"     越界 ≥ 35%   ·   3/5 确认   ·   2 秒 ≥ 8 样本且命中 ≥ 75%   ·   阀为指令值")
