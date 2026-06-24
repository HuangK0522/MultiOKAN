import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import print_log
import os
import os.path as osp
from matplotlib import rcParams
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
config = {
    "font.family": 'DejaVu Serif',
    "font.size": 13,
    "mathtext.fontset": 'dejavuserif',
}
rcParams.update(config)

def _valid_min_max(min_max):
    vmin, vmax = float(min_max[0]), float(min_max[1])
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        raise ValueError(f"Invalid colorbar range: {min_max}")
    if np.isclose(vmin, vmax):
        delta = abs(vmin) * 1e-6 + 1e-12
        vmin -= delta
        vmax += delta
    return [vmin, vmax]


def plot_figure(x_mesh, y_mesh, min_max, data, data_select, data_name, mode, pic_folder, dpi=300):
    cmap = 'Blues'
    min_max = _valid_min_max(min_max)
    levels = np.linspace(min_max[0], min_max[1], 600)
    data = np.clip(data, min_max[0], min_max[1])
    map = plt.contourf(x_mesh, y_mesh, data, levels,cmap=cmap) 
    pic_name = f'{mode}_{data_name}.png'
    ax = plt.gca()
    ax.set_aspect(1) 
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(5))

    plt.colorbar(map,fraction=0.02, pad=0.03,
                    ticks=np.linspace(min_max[0], min_max[1], 5),
                    format = '%.1e')
    plt.title(f"{mode} {data_name} data of type {data_select}", fontsize=15)
    
    plt.xlabel(r'$\mathit{X}$/mm', fontsize=15)
    plt.ylabel(r'$\mathit{Y}$/mm', fontsize=15)
    pic_path = osp.join(pic_folder, pic_name)
    plt.savefig(pic_path, dpi=dpi, bbox_inches='tight')
    plt.close()


def plot_delta_figure(x_mesh, y_mesh, data, data_select, mode, pic_folder, dpi=300):
    cmap = 'RdBu_r'
    delt = np.asarray(data)
    vmax = float(np.nanmax(np.abs(delt)))
    if not np.isfinite(vmax) or np.isclose(vmax, 0.0):
        vmax = 1e-12
    min_max = [-vmax, vmax]
    levels = np.linspace(min_max[0], min_max[1], 600)
    delt = np.clip(delt, min_max[0], min_max[1])
    map = plt.contourf(x_mesh, y_mesh, delt, levels, cmap=cmap, extend='both')
    pic_name = f'{mode}_delt.png'
    ax = plt.gca()
    ax.set_aspect(1)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(5))

    plt.colorbar(
        map,
        fraction=0.012,
        pad=0.02,
        ticks=np.linspace(min_max[0], min_max[1], 5),
        format='%.1e',
    )
    plt.title(f"{mode} delt data of type {data_select}", fontsize=15)
    plt.xlabel(r'$\mathit{X}$/mm', fontsize=15)
    plt.ylabel(r'$\mathit{Y}$/mm', fontsize=15)
    pic_path = osp.join(pic_folder, pic_name)
    plt.savefig(pic_path, dpi=dpi, bbox_inches='tight')
    plt.close()


def plot_comparison(x_mesh, y_mesh, min_max, labels, preds, data_select, mode, pic_folder, dpi=300):
    cmap = 'Blues'
    min_max = _valid_min_max(min_max)
    delt = preds - labels
    fields = [
        ("label", labels),
        ("pred", preds),
        ("delt", delt),
    ]
    levels = np.linspace(min_max[0], min_max[1], 600)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.2), constrained_layout=True)
    maps = []
    for ax, (name, data) in zip(axes, fields):
        data = np.clip(data, min_max[0], min_max[1])
        im = ax.contourf(x_mesh, y_mesh, data, levels, cmap=cmap)
        maps.append(im)
        ax.set_aspect(1)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(name, fontsize=15)
        ax.set_xlabel(r'$\mathit{X}$/mm', fontsize=15)
    axes[0].set_ylabel(r'$\mathit{Y}$/mm', fontsize=15)
    fig.colorbar(maps[-1], ax=axes.ravel().tolist(),
                 fraction=0.02, pad=0.02,
                 ticks=np.linspace(min_max[0], min_max[1], 5),
                 format='%.1e')
    fig.suptitle(f"{mode} comparison data of type {data_select}", fontsize=17)
    pic_path = osp.join(pic_folder, f'{mode}_compare.png')
    fig.savefig(pic_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

def plot_learning_curve(loss_record, model_path, dpi=300, title='', dir_name = "pic"):
    ''' Plot learning curve of your DNN (train & valid loss) '''
    total_steps = len(loss_record['train_loss'])
    x_1 = range(total_steps)
    plt.semilogy(x_1, loss_record['train_loss'], c='tab:red', label='train')
    if len(loss_record['valid_loss']) != 0:
        x_2 = x_1[::len(loss_record['train_loss']) // len(loss_record['valid_loss'])]
        plt.semilogy(x_2, loss_record['valid_loss'], c='tab:cyan', label='valid')
    plt.xlabel('Training steps', fontsize=15)
    plt.ylabel('Loss', fontsize=15)
    plt.title('Learning curve of {}'.format(title), fontsize=15)
    plt.legend()

    pic_name = f'loss_record.png'
    pic_folder = osp.join(model_path, dir_name)
    os.makedirs(pic_folder, exist_ok=True)
    pic_path =osp.join(pic_folder, pic_name)
    print_log(f'Simulation picture saved in {pic_path}')
    plt.savefig(pic_path, dpi=dpi, bbox_inches='tight')
    plt.close()
