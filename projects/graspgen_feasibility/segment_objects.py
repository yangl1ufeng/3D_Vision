"""Interactive named-object segmentation of saved RGB-D captures."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk

from object_segmentation import SegmentationSession, image_point

PROJECT = Path(__file__).resolve().parent


class SegmentationApp:
    def __init__(self, root):
        self.root = root
        self.session = None
        self.index = None
        self.busy = False
        self.engine = None
        self.engine_rgb = None
        self.events = queue.Queue()
        self.photo = None
        self.controls = []
        self.show_all = tk.BooleanVar(value=True)
        self.mode = tk.StringVar(value='positive')
        self.status = tk.StringVar(value='打开拍摄目录或 rgb.png，然后添加并命名物品。')
        self.capture_label = tk.StringVar(value='尚未打开照片')
        root.title('物品分割 · 自定义名称与数量')
        root.geometry(f'{min(1250, root.winfo_screenwidth()-60)}x{min(820, root.winfo_screenheight()-90)}')
        root.minsize(850, 580)
        root.rowconfigure(2, weight=1)
        root.columnconfigure(0, weight=1)
        toolbar = ttk.Frame(root, padding=8)
        toolbar.grid(row=0, column=0, sticky='ew')
        for title, command in [('打开拍摄目录', self.open_capture), ('打开照片', self.open_image),
                               ('载入分割记录', self.open_saved), ('保存全部物品', self.save),
                               ('打开结果目录', self.open_output)]:
            self.button(toolbar, title, command).pack(side='left', padx=3)
        self.capture_text = ttk.Label(root, textvariable=self.capture_label, padding=(12, 0), wraplength=1050)
        self.capture_text.grid(row=1, column=0, sticky='w')
        body = ttk.Frame(root, padding=8)
        body.grid(row=2, column=0, sticky='nsew')
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, background='#20252d', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        side = ttk.Frame(body, width=260)
        side.grid(row=0, column=1, sticky='ns')
        ttk.Label(side, text='物品列表（数量不限）', font=('Microsoft YaHei UI', 11)).pack(anchor='w')
        listframe = ttk.Frame(side)
        listframe.pack(fill='both', expand=True, pady=6)
        self.listbox = tk.Listbox(listframe, width=30, height=9, exportselection=False, font=('Microsoft YaHei UI', 10))
        scrollbar = ttk.Scrollbar(listframe, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        row = ttk.Frame(side)
        row.pack(fill='x')
        for title, command in [('添加物品', self.add), ('改名', self.rename), ('删除', self.delete)]:
            self.button(row, title, command).pack(side='left', padx=2)
        ttk.Separator(side).pack(fill='x', pady=12)
        ttk.Label(side, text='左键：添加当前类型的提示点\n右键：始终添加排除点\n绿色点属于物品，红色点用于排除。',
                  wraplength=255).pack(anchor='w')
        for title, value in [('选择物品上的点', 'positive'), ('选择要排除的点', 'negative')]:
            radio = ttk.Radiobutton(side, text=title, variable=self.mode, value=value)
            radio.pack(anchor='w', pady=3)
            self.controls.append(radio)
        self.button(side, '生成 / 更新当前物品区域', self.segment).pack(fill='x', pady=8)
        row = ttk.Frame(side)
        row.pack(fill='x')
        self.button(row, '撤销最后一点', self.undo).pack(side='left', padx=2)
        self.button(row, '清空当前提示', self.clear).pack(side='left', padx=2)
        self.button(side, '一键消除全部重叠', self.resolve_overlaps).pack(fill='x', pady=(8, 2))
        self.button(side, '撤销自动去重', self.undo_overlap_resolution).pack(fill='x', pady=2)
        self.button(side, '从当前区域扣除其他物品', self.subtract_others).pack(fill='x', pady=2)
        ttk.Checkbutton(side, text='显示其他已分割物品', variable=self.show_all, command=self.draw).pack(anchor='w')
        ttk.Label(side, text='重叠处显示为亮红色。自动去重根据物品点分配像素，请检查处理后的边界。\n修改提示点后需要重新生成区域。',
                  wraplength=255).pack(anchor='w', pady=8)
        self.status_text = ttk.Label(root, textvariable=self.status, padding=10, wraplength=1100)
        self.status_text.grid(row=3, column=0, sticky='ew')
        root.bind('<Configure>', self.resize_labels)
        self.canvas.bind('<Configure>', lambda event: self.draw())
        self.canvas.bind('<Button-1>', lambda event: self.click(event, self.mode.get()))
        self.canvas.bind('<Button-3>', lambda event: self.click(event, 'negative'))
        self.listbox.bind('<<ListboxSelect>>', self.select)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)

    def resize_labels(self, event):
        if event.widget is self.root:
            width = max(200, event.width-35)
            self.capture_text.configure(wraplength=width)
            self.status_text.configure(wraplength=width)

    def button(self, parent, title, command):
        def guarded():
            if self.busy:
                return
            try:
                command()
            except Exception as exc:
                self.error(exc)
        button = ttk.Button(parent, text=title, command=guarded)
        self.controls.append(button)
        return button

    def error(self, exc):
        self.status.set(str(exc))
        messagebox.showerror('操作未完成', str(exc), parent=self.root)

    def can_replace(self):
        return not self.session or not self.session.dirty or messagebox.askyesno(
            '尚未保存', '当前修改尚未保存，确定放弃这些修改？', parent=self.root)

    def load(self, capture=None, saved=None):
        session = SegmentationSession.restore(saved) if saved else SegmentationSession(capture)
        self.session = session
        self.index = 0 if session.objects else None
        self.capture_label.set(f'当前拍摄：{session.capture}')
        self.refresh()
        self.status.set('已载入分割记录，可继续编辑。' if saved else '照片已打开。点击“添加物品”，输入名称后在物品内部点选。')

    def open_capture(self):
        if not self.can_replace():
            return
        path = filedialog.askdirectory(title='选择含 rgb.png、depth_m.npy、report.json 的拍摄目录',
                                       initialdir=PROJECT/'runs/gemini_static', parent=self.root)
        if path:
            self.load(capture=path)

    def open_image(self):
        if not self.can_replace():
            return
        path = filedialog.askopenfilename(title='选择拍摄目录中的 rgb.png', initialdir=PROJECT/'runs/gemini_static',
                                          filetypes=[('拍摄照片', 'rgb.png')], parent=self.root)
        if path:
            self.load(capture=path)

    def open_saved(self):
        if not self.can_replace():
            return
        path = filedialog.askopenfilename(title='选择之前保存的 session.json',
            initialdir=PROJECT/'runs/interactive_segmentation', filetypes=[('分割记录', 'session.json')], parent=self.root)
        if path:
            self.load(saved=Path(path).parent)

    def current(self):
        if self.session is None or self.index is None:
            raise ValueError('请先打开照片，再添加或选择一件物品。')
        return self.session.objects[self.index]

    def add(self):
        if self.session is None:
            raise ValueError('请先打开拍摄目录或照片。')
        name = simpledialog.askstring('添加物品', '输入物品名称（例如：杯子、耳机盒）。不同场景中请保持同名。', parent=self.root)
        if name is not None:
            self.session.add(name)
            self.index = len(self.session.objects)-1
            self.mode.set('positive')
            self.refresh()
            self.describe()

    def rename(self):
        item = self.current()
        name = simpledialog.askstring('修改名称', '输入新的物品名称：', initialvalue=item.name, parent=self.root)
        if name is not None:
            self.session.rename(item, name)
            self.refresh()

    def delete(self):
        item = self.current()
        if messagebox.askyesno('删除物品', f'从本次分割中删除“{item.name}”？原始照片和之前保存的记录不会删除。', parent=self.root):
            del self.session.objects[self.index]
            self.index = min(self.index, len(self.session.objects)-1) if self.session.objects else None
            self.session.dirty = True
            self.refresh()
            self.status.set('已删除物品，可继续添加或编辑。')

    def select(self, event=None):
        if self.busy:
            return
        selected = self.listbox.curselection()
        if selected:
            self.index = selected[0]
            self.describe()
            self.draw()

    def describe(self):
        item = self.current()
        self.status.set(f'当前：{item.name}；物品点 {len(item.points("positive"))} 个，排除点 {len(item.points("negative"))} 个。' +
                        ('区域已生成，可检查后保存。' if item.mask is not None else '点击“生成 / 更新当前物品区域”。'))

    def refresh(self):
        self.listbox.delete(0, 'end')
        if self.session:
            for item in self.session.objects:
                self.listbox.insert('end', ('✓ ' if item.mask is not None else '○ ') + item.name)
            if self.index is not None:
                self.listbox.selection_set(self.index)
                self.listbox.see(self.index)
        self.draw()

    def click(self, event, kind):
        if self.busy or self.session is None or self.index is None:
            self.status.set('请先添加或选择物品。' if not self.busy else '正在生成区域，请稍候……')
            return
        h, w = self.session.depth.shape
        point = image_point(event.x, event.y, (self.canvas.winfo_width(), self.canvas.winfo_height()), (w, h))
        if point is not None:
            self.session.click(self.current(), kind, *point)
            self.refresh()
            self.describe()

    def undo(self):
        item = self.current()
        if item.clicks:
            item.clicks.pop()
            item.invalidate()
            self.session.dirty = True
            self.refresh()
            self.describe()

    def clear(self):
        item = self.current()
        item.clicks.clear()
        item.invalidate()
        self.session.dirty = True
        self.refresh()
        self.describe()

    def lock(self, value):
        self.busy = value
        for control in self.controls:
            control.configure(state='disabled' if value else 'normal')
        self.listbox.configure(state='disabled' if value else 'normal')

    def segment(self):
        item = self.current()
        if not item.points('positive'):
            raise ValueError('请先在目标物品内部点击至少一个点。')
        self.lock(True)
        self.status.set('正在生成区域，首次使用需要加载 SAM2 模型……')
        rgb = self.session.rgb
        positive, negative = item.points('positive'), item.points('negative')

        def work():
            try:
                from click_selection import PointSegmenter
                if self.engine is None:
                    self.engine = PointSegmenter()
                if self.engine_rgb is not rgb:
                    self.engine.image_id = None
                    self.engine_rgb = rgb
                mask, report = self.engine.segment(rgb, positive, negative)
                self.events.put(('result', item, mask, report))
            except Exception as exc:
                traceback.print_exc()
                self.events.put(('error', str(exc)))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                self.lock(False)
                if event[0] == 'error':
                    detail = event[1]
                    if 'No mask agrees with the clicks' in detail:
                        detail = '未找到满足提示点的区域。请撤销不合适的点，或补充物品内部点与排除点。'
                    self.error(detail)
                else:
                    try:
                        self.session.accept(event[1], event[2], event[3])
                        self.refresh()
                        self.describe()
                        if self.session.conflicts():
                            self.status.set('区域已生成，存在物品重叠（亮红色）。全部物品分割完成后，点击“一键消除全部重叠”。')
                    except Exception as exc:
                        self.error(exc)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def resolve_overlaps(self):
        if self.session is None:
            raise ValueError('请先打开照片并分割物品。')
        result = self.session.resolve_overlaps()
        self.refresh()
        details = '；'.join(f'{name} 扣除 {count} 像素' for name, count in result['removed_pixels'].items())
        self.status.set(f'已处理 {result["overlap_pixels"]} 个重叠像素。{details}。请检查预览后保存；不满意可撤销自动去重。')

    def undo_overlap_resolution(self):
        if self.session is None:
            raise ValueError('请先打开分割记录。')
        self.session.undo_overlap_resolution()
        self.refresh()
        self.status.set('已恢复自动去重前的全部物品区域。')

    def subtract_others(self):
        item = self.current()
        if item.mask is None:
            raise ValueError('请先生成当前物品的区域。')
        mask = item.mask.copy()
        for other in self.session.objects:
            if other is not item and other.mask is not None:
                mask &= ~other.mask
        removed = int(item.mask.sum()-mask.sum())
        report = {**item.report, 'manual_overlap_removed_pixels': item.report.get('manual_overlap_removed_pixels', 0)+removed}
        self.session.accept(item, mask, report)
        self.refresh()
        self.status.set(f'已从“{item.name}”扣除 {removed} 个与其他物品重叠的像素，请检查边界。')

    def save(self):
        if self.session is None:
            raise ValueError('请先打开拍摄目录。')
        output = PROJECT/'runs/interactive_segmentation'/self.session.capture.name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.session.export(output)
        self.status.set(f'已保存 {len(self.session.objects)} 件物品：{output}')
        messagebox.showinfo('保存完成', f'已保存全部物品的掩码、预览、配置与可编辑记录。\n\n{output}\n\n可点击“打开结果目录”查看。', parent=self.root)

    def open_output(self):
        if self.session is None or self.session.last_output is None:
            raise ValueError('请先保存一次分割结果。')
        if os.name == 'nt':
            os.startfile(self.session.last_output)

    def draw(self):
        self.canvas.delete('all')
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        if self.session is None:
            self.canvas.create_text(cw/2, ch/2, text='打开拍摄目录 → 添加物品并命名 → 点选 → 生成区域', fill='white', width=max(100, cw-30))
            return
        rgb = self.session.rgb.astype(np.float32).copy()
        overlaps = np.zeros(self.session.depth.shape, dtype=np.uint32)
        for index, item in enumerate(self.session.objects):
            if item.mask is None:
                continue
            overlaps += item.mask
            if self.show_all.get() or index == self.index:
                color = [30, 220, 110] if index == self.index else [70, 150, 255]
                rgb[item.mask] = .55 * rgb[item.mask] + .45 * np.asarray(color)
        rgb[overlaps > 1] = [255, 45, 60]
        ih, iw = rgb.shape[:2]
        scale = min(cw/iw, ch/ih)
        width, height = max(1, round(iw*scale)), max(1, round(ih*scale))
        left, top = (cw-width)/2, (ch-height)/2
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb.astype(np.uint8)).resize((width, height), Image.Resampling.LANCZOS))
        self.canvas.create_image(left, top, anchor='nw', image=self.photo)
        if self.index is not None:
            for kind, x, y in self.current().clicks:
                x, y = left+x*width/iw, top+y*height/ih
                self.canvas.create_oval(x-4, y-4, x+4, y+4,
                    fill='#16ff70' if kind == 'positive' else '#ff4242', outline='white', width=1)

    def close(self):
        if self.busy:
            messagebox.showinfo('正在生成区域', '请等待本次分割完成后再关闭窗口。', parent=self.root)
        elif self.can_replace():
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--capture', type=Path, help='Raw RGB-D directory or its rgb.png')
    source.add_argument('--session', type=Path, help='Previously exported directory or session.json')
    args = parser.parse_args()
    root = tk.Tk()
    app = SegmentationApp(root)
    if args.capture or args.session:
        try:
            saved = args.session.parent if args.session and args.session.is_file() else args.session
            app.load(capture=args.capture, saved=saved)
        except Exception as exc:
            app.error(exc)
    root.mainloop()


if __name__ == '__main__':
    main()
