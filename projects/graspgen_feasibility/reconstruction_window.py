"""Choose tabletop regions and collision approximations for arbitrary named objects."""
from datetime import datetime
from copy import deepcopy
import json
import os
from pathlib import Path
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from object_segmentation import SegmentationSession, image_point
from reconstruct_segmented_scene import build, PROJECT

SHAPES = {'直立圆柱': 'solid_cylinder_proxy', '直立盒体': 'box'}


class ReconstructionApp:
    def __init__(self, root):
        self.root, self.session, self.folder = root, None, None
        self.rois, self.shapes = [], {}
        self.base_config = {}
        self.busy, self.start, self.end, self.output = False, None, None, None
        self.events = queue.Queue()
        self.controls = []
        self.target = tk.StringVar()
        self.shape = tk.StringVar(value='请选择')
        self.upright = tk.BooleanVar(value=False)
        self.clean = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value='打开已保存的分割记录，然后在照片中拖框选择至少三块裸露桌面。')
        root.title('点云与场景重建 · 自定义物品')
        root.geometry(f'{min(1250,root.winfo_screenwidth()-60)}x{min(800,root.winfo_screenheight()-90)}')
        root.minsize(880, 600)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        tools = ttk.Frame(root, padding=8)
        tools.grid(row=0, column=0, sticky='ew')
        for label, callback in [('打开分割记录', self.open), ('载入重建配置', self.open_config),
                                ('撤销最后一个桌面框', self.undo_roi), ('生成点云与场景', self.generate),
                                ('查看结果目录', self.open_output)]:
            button = ttk.Button(tools, text=label, command=lambda fn=callback: self.guard(fn))
            button.pack(side='left', padx=3)
            self.controls.append(button)
        body = ttk.Frame(root, padding=8)
        body.grid(row=1, column=0, sticky='nsew')
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, background='#20252d', highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky='nsew', padx=(0,10))
        side = ttk.Frame(body)
        side.grid(row=0, column=1, sticky='ns')
        ttk.Label(side, text='逐个物品选择碰撞近似形状：').pack(anchor='w')
        self.tree = ttk.Treeview(side, columns=('shape',), show='tree headings', height=9)
        self.tree.heading('#0', text='物品'); self.tree.heading('shape', text='形状')
        self.tree.column('#0', width=110); self.tree.column('shape', width=110)
        self.tree.pack(fill='both', expand=True, pady=8)
        combo = ttk.Combobox(side, textvariable=self.shape, values=list(SHAPES), state='readonly')
        combo.pack(fill='x'); combo.bind('<<ComboboxSelected>>', self.change_shape)
        self.controls.append(combo)
        ttk.Label(side, text='默认抓取目标（以后可以切换）：').pack(anchor='w', pady=(12,3))
        self.targets = ttk.Combobox(side, textvariable=self.target, state='readonly')
        self.targets.pack(fill='x'); self.controls.append(self.targets)
        for label, variable in [('物品均直立且直接放在桌面上', self.upright), ('保留最大空间连通簇，另存原始点云', self.clean)]:
            check = ttk.Checkbutton(side, text=label, variable=variable)
            check.pack(anchor='w', pady=8); self.controls.append(check)
        ttk.Label(side, text='拖框时避开所有物品与桌边。\n此入口暂不支持倾斜、横放或叠放。\n圆柱/盒体是碰撞近似，不是补出的实测表面。', wraplength=260).pack(anchor='w', pady=8)
        self.status_label = ttk.Label(root, textvariable=self.status, padding=10, wraplength=1100)
        self.status_label.grid(row=2, column=0, sticky='ew')
        root.bind('<Configure>', lambda e: self.status_label.configure(wraplength=max(200,e.width-30)) if e.widget is root else None)
        self.canvas.bind('<Configure>', lambda e: self.draw())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        self.tree.bind('<<TreeviewSelect>>', self.select)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.poll_callback = root.after(100, self.poll)

    def guard(self, callback):
        if not self.busy:
            try:
                callback()
            except Exception as exc:
                self.status.set(str(exc)); messagebox.showerror('操作未完成', str(exc), parent=self.root)

    def load(self, folder):
        session = SegmentationSession.restore(folder)
        self.session, self.folder = session, Path(folder).resolve()
        self.rois, self.shapes, self.output = [], {}, None
        self.base_config = {}
        self.upright.set(False)
        self.clean.set(True)
        self.tree.delete(*self.tree.get_children())
        for index, item in enumerate(session.objects):
            self.tree.insert('', 'end', iid=str(index), text=item.name, values=('请选择',))
        names = [item.name for item in session.objects]
        self.targets.configure(values=names); self.target.set(names[0])
        self.status.set(f'已载入 {session.capture.name}，共 {len(names)} 件物品。请拖框选择桌面并逐个设置形状。')
        self.draw()

    def open(self):
        path = filedialog.askopenfilename(title='选择分割结果中的 session.json',
            initialdir=PROJECT/'runs/interactive_segmentation', filetypes=[('分割记录','session.json')], parent=self.root)
        if path:
            self.load(Path(path).parent)

    def open_config(self):
        if self.session is None:
            raise ValueError('先打开对应场景的分割记录，再载入配置。')
        path = filedialog.askopenfilename(title='选择对应场景的重建配置', initialdir=PROJECT/'configs',
                                          filetypes=[('JSON配置','*.json')], parent=self.root)
        if path:
            self.apply_config(json.loads(Path(path).read_text(encoding='utf-8-sig')))

    def apply_config(self, config):
        names = [item.name for item in self.session.objects]
        if set(config.get('objects', {})) != set(names):
            raise ValueError('配置中的物品名称与当前场景不一致。')
        if any(item.get('shape') not in SHAPES.values() for item in config['objects'].values()):
            raise ValueError('配置中的形状必须为直立圆柱或盒体。')
        self.base_config = deepcopy(config)
        self.rois = [list(roi) for roi in config['table_rois']]
        self.shapes = {name: config['objects'][name]['shape'] for name in names}
        self.target.set(config.get('target', names[0])); self.upright.set(config.get('objects_upright_on_table',False))
        self.clean.set(config.get('keep_largest_component',True))
        for index, name in enumerate(names):
            label = next(key for key, value in SHAPES.items() if value==self.shapes[name])
            self.tree.set(str(index), 'shape', label)
        self.status.set('已载入桌面框与物品形状。请确认配置属于这张照片。')
        self.draw()

    def select(self, event=None):
        selected=self.tree.selection()
        if selected:
            self.shape.set(self.tree.set(selected[0], 'shape'))

    def change_shape(self, event=None):
        if self.busy:
            return
        selected=self.tree.selection()
        if selected:
            name=self.tree.item(selected[0], 'text')
            self.shapes[name]=SHAPES[self.shape.get()]
            self.tree.set(selected[0], 'shape', self.shape.get())

    def point(self, event):
        if self.session is None:
            return None
        h,w=self.session.depth.shape
        return image_point(event.x,event.y,(self.canvas.winfo_width(),self.canvas.winfo_height()),(w,h))

    def press(self,event):
        if not self.busy:
            self.start=self.point(event); self.end=self.start

    def drag(self,event):
        if self.start and not self.busy:
            self.end=self.point(event) or self.end; self.draw()

    def release(self,event):
        if self.start and self.end and not self.busy:
            self.end=self.point(event) or self.end
            x0,x1=sorted([int(self.start[0]),int(self.end[0])]); y0,y1=sorted([int(self.start[1]),int(self.end[1])])
            if x1-x0>=10 and y1-y0>=10:
                self.rois.append([x0,y0,x1,y1])
            self.start=self.end=None; self.draw()
            self.status.set(f'已选 {len(self.rois)} 块桌面；生成时会检查是否误选物品和深度空洞。')

    def undo_roi(self):
        if self.rois:
            self.rois.pop(); self.draw()

    def generate(self):
        if self.session is None:
            raise ValueError('请先打开分割记录。')
        if len(self.shapes)!=len(self.session.objects):
            raise ValueError('请在右侧逐个选择物品，并设置形状。')
        if not self.upright.get():
            raise ValueError('只有直立且直接接触桌面的物品才适用。倾斜、横放或叠放请使用后续姿态重建方案。')
        config = deepcopy(self.base_config)
        config.update({'scene_id':config.get('scene_id', self.session.capture.name), 'table_rois':[r[:] for r in self.rois],
                'objects':{name:{'shape':shape} for name,shape in self.shapes.items()},
                'target':self.target.get(),'objects_upright_on_table':True,'keep_largest_component':self.clean.get()})
        output=PROJECT/'runs/reconstructed_scenes'/self.session.capture.name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.busy=True; self.status.set('正在拟合桌面、生成点云和碰撞近似……')
        for control in self.controls:
            control.configure(state='disabled')
        def work():
            try:
                self.events.put(('ok',build(self.folder,config,output)))
            except Exception as exc:
                traceback.print_exc(); self.events.put(('error',str(exc)))
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        try:
            kind,value=self.events.get_nowait()
            self.busy=False
            for control in self.controls:
                control.configure(state='readonly' if isinstance(control,ttk.Combobox) else 'normal')
            if kind=='ok':
                self.output=value; self.status.set(f'重建完成：{value}。请查看 pointcloud_preview.png 和 scene_fit.json。')
                messagebox.showinfo('重建完成',f'点云和场景已保存：\n{value}\n\n请检查点云与估计尺寸后再运行抓取。',parent=self.root)
            else:
                self.status.set(value); messagebox.showerror('重建未完成',value,parent=self.root)
        except queue.Empty:
            pass
        self.poll_callback = self.root.after(100,self.poll)

    def open_output(self):
        if self.output:
            os.startfile(self.output)

    def draw(self):
        self.canvas.delete('all')
        if self.session is None:
            return
        rgb=self.session.rgb.copy()
        union=np.logical_or.reduce([item.mask for item in self.session.objects])
        rgb[union]=(.65*rgb[union]+.35*np.array([230,80,60])).astype(np.uint8)
        h,w=rgb.shape[:2]; cw,ch=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        scale=min(cw/w,ch/h); width,height=max(1,round(w*scale)),max(1,round(h*scale)); left,top=(cw-width)/2,(ch-height)/2
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb).resize((width,height),Image.Resampling.LANCZOS))
        self.canvas.create_image(left,top,anchor='nw',image=self.photo)
        rectangles=self.rois+([[*self.start,*self.end]] if self.start and self.end else [])
        for index,(x0,y0,x1,y1) in enumerate(rectangles,1):
            self.canvas.create_rectangle(left+x0*width/w,top+y0*height/h,left+x1*width/w,top+y1*height/h,outline='#00dfff',width=2)
            self.canvas.create_text(left+x0*width/w+4,top+y0*height/h+4,anchor='nw',text=str(index),fill='blue')

    def close(self):
        if self.busy:
            messagebox.showinfo('正在重建','请等待本次重建完成后再关闭。',parent=self.root)
        else:
            self.root.after_cancel(self.poll_callback)
            self.root.destroy()


if __name__=='__main__':
    root=tk.Tk(); ReconstructionApp(root); root.mainloop()
