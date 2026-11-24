"""Rotate measured point clouds, including points removed during preprocessing."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',type=Path,nargs='?',help='Generated scene.json')
    args=parser.parse_args()
    scene=args.scene
    if scene is None:
        import tkinter as tk
        from tkinter import filedialog
        root=tk.Tk(); root.withdraw()
        chosen=filedialog.askopenfilename(title='选择重建结果中的 scene.json',filetypes=[('场景文件','scene.json')])
        root.destroy()
        if not chosen:
            return
        scene=Path(chosen)
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.widgets import CheckButtons
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    folder=scene.resolve().parent
    metadata=json.loads(scene.read_text(encoding='utf-8'))
    names=list(metadata['geometry']['objects'])
    figure=plt.figure(figsize=(11,8))
    ax=figure.add_subplot(111,projection='3d')
    figure.subplots_adjust(left=.23)
    plots=[]; removed_plots=[]; all_points=[]; displayed_raw=[]
    for index,name in enumerate(names):
        points=np.load(folder/'objects'/name/'filtered_table_points.npy')
        raw=np.load(folder/'objects'/name/'raw_table_points.npy')
        kept=np.load(folder/'objects'/name/'retained_raw_indices.npy')
        removed=np.ones(len(raw),bool); removed[kept]=False
        extra=raw[removed]
        # Limit the display only; files and inference inputs remain unchanged.
        if len(extra)>10000:
            extra=extra[np.linspace(0,len(extra)-1,10000,dtype=int)]
        color=plt.get_cmap('tab10')(index%10)
        plots.append(ax.scatter(*points.T,s=2,color=color,label=name))
        removed_plots.append(ax.scatter(*extra.T,s=1,color='gray',alpha=.3,visible=False))
        all_points.append(points)
        displayed_raw.append(extra)
    points=np.vstack(all_points); span=max(float(np.ptp(points,axis=0).max()),.1)
    center=(points.min(axis=0)+points.max(axis=0))/2
    ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title='实测点云：拖动旋转；勾选物品控制显示',
           xlim=(center[0]-span/2,center[0]+span/2),ylim=(center[1]-span/2,center[1]+span/2),zlim=(0,span))
    ax.set_box_aspect((1,1,1)); ax.legend()
    labels=names+['显示未保留的原始点']
    checks=CheckButtons(figure.add_axes([.01,.35,.2,.5]),labels,[True]*len(names)+[False])
    def toggle(label):
        state=checks.get_status()
        visible=[]
        for index,(artist,extra_artist) in enumerate(zip(plots,removed_plots)):
            artist.set_visible(state[index])
            extra_artist.set_visible(state[index] and state[-1])
            if state[index]:
                visible.append(all_points[index])
                if state[-1] and len(displayed_raw[index]):
                    visible.append(displayed_raw[index])
        if visible:
            selected=np.vstack(visible)
            extent=max(float(np.ptp(selected,axis=0).max())*1.08,.1)
            middle=(selected.min(axis=0)+selected.max(axis=0))/2
            ax.set(xlim=(middle[0]-extent/2,middle[0]+extent/2),
                   ylim=(middle[1]-extent/2,middle[1]+extent/2),
                   zlim=(middle[2]-extent/2,middle[2]+extent/2))
        figure.canvas.draw_idle()
    checks.on_clicked(toggle)
    plt.show()


if __name__=='__main__':
    main()
