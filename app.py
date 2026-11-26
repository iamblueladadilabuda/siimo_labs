import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext
from PIL import Image, ImageTk, ImageDraw, ImageFont
import imageio.v3 as iio
import threading
import time
from ultralytics import YOLO


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data_for_GUI")
MODEL_PATH = "D:/Университет/СИИиМО/siimo_rgr/runs/detect/train/weights/best.pt"

if not os.path.exists(MODEL_PATH):
    print(f"ОШИБКА! Файл весов не найден: {MODEL_PATH}")
    exit(1)

print(f"Загрузка модели из: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names
print(f"Классы модели: {list(CLASS_NAMES.values())}")


PALETTE = [
    "#FF3B30", "#34C759", "#007AFF", "#FFCC00",
    "#AF52DE", "#FF9500", "#5AC8FA", "#FF2D55",
    "#00C7BE", "#FF6B6B",
]


def Draw_Predictions(pil_img, results, conf_thr=0.25):
    img = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < conf_thr:
            continue
        cls = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        color = PALETTE[cls % len(PALETTE)]

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{CLASS_NAMES.get(cls, str(cls))} {conf:.2f}"
        bbox = font.getbbox(label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        draw.rectangle([x1, y1 - th - 6, x1 + tw + 6, y1], fill=color)
        draw.text((x1 + 3, y1 - th - 4), label, fill="white", font=font)

    return img


class YOLOApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Блок 2 - Обнаружение посуды (Вариант 19)")
        self.root.geometry("1100x720")

        self.Build_UI()
        self.running = False
        self.photo = None

    def Build_UI(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=6, pady=4)

        ttk.Button(top, text="Открыть изображение…",
                   command=self.Open_Image).pack(side="left", padx=4)
        ttk.Button(top, text="Открыть видеофайл…",
                   command=self.Open_Video).pack(side="left", padx=4)
        ttk.Button(top, text="Стоп",
                   command=self.Stop_Stream).pack(side="left", padx=4)

        ttk.Label(top, text="Conf:").pack(side="left", padx=(20, 2))
        self.conf_var = tk.DoubleVar(value=0.15)
        ttk.Scale(top, from_=0.05, to=0.95, variable=self.conf_var,
                  orient="horizontal", length=220).pack(side="left")
        self.conf_lbl = ttk.Label(top, text="0.15")
        self.conf_lbl.pack(side="left", padx=4)
        self.conf_var.trace_add("write", self.Update_Conf_Lbl)

        self.canvas = tk.Canvas(self.root, bg="#222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=6, pady=4)

        self.log = scrolledtext.ScrolledText(self.root, height=6)
        self.log.pack(fill="x", padx=6, pady=4)

    def Update_Conf_Lbl(self, *args):
        self.conf_lbl.config(text=f"{self.conf_var.get():.2f}")

    def Log(self, msg):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def Show_Pil(self, pil_img):
        cw = self.canvas.winfo_width() or 800
        ch = self.canvas.winfo_height() or 500
        w, h = pil_img.size
        scale = min(cw / w, ch / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)
        resized = pil_img.resize((nw, nh), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo,
                                 anchor="center")

    def Open_Image(self):
        self.Stop_Stream()
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            initialdir=DATA_DIR,
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")]
        )
        if not path:
            return
        self.Log(f"Изображение: {path}")
        pil = Image.open(path)
        results = model.predict(pil, conf=self.conf_var.get(), verbose=False)
        out = Draw_Predictions(pil, results, self.conf_var.get())
        self.Show_Pil(out)
        n = len(results[0].boxes)
        self.Log(f"Найдено объектов: {n}")

    def Open_Video(self):
        self.Stop_Stream()
        path = filedialog.askopenfilename(
            title="Выберите видео",
            initialdir=DATA_DIR,
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm")]
        )
        if not path:
            return
        self.Log(f"Видео: {path}")
        self.running = True
        threading.Thread(target=self.Video_Loop, args=(path,),
                         daemon=True).start()

    def Video_Loop(self, source):
        try:
            reader = iio.imiter(source)
            t0 = time.time()
            frames = 0
            self.Log("Воспроизведение видео...")

            for frame in reader:
                if not self.running:
                    break
                pil = Image.fromarray(frame)
                results = model.predict(pil, conf=self.conf_var.get(),
                                        verbose=False)
                out = Draw_Predictions(pil, results, self.conf_var.get())
                self.root.after(0, self.Show_Pil, out)

                frames += 1
                if frames % 30 == 0:
                    fps = frames / (time.time() - t0 + 1e-6)
                    self.root.after(0, self.Log, f"FPS ≈ {fps:.1f}")
        except Exception as e:
            self.root.after(0, self.Log, f"Ошибка: {e}")
        finally:
            self.running = False
            self.root.after(0, self.Log, "Воспроизведение остановлено")

    def Stop_Stream(self):
        self.running = False


if __name__ == "__main__":
    root = tk.Tk()
    app = YOLOApp(root)
    root.mainloop()
