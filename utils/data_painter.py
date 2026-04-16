import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import skimage.metrics

cmap_temt = 'jet'
shading_mode = 'gouraud'

try:
    font_prop_title = fm.FontProperties(size=18, weight='bold')
    font_prop_metric = fm.FontProperties(size=12)
except:
    font_prop_title = fm.FontProperties(size=18)
    font_prop_metric = fm.FontProperties(size=12)


def paint_spectrum_compare(pred_spectrum, gt_spectrum, save_path):
    H, W = gt_spectrum.shape

    psnr_val = skimage.metrics.peak_signal_noise_ratio(gt_spectrum, pred_spectrum, data_range=1.0)
    ssim_val = skimage.metrics.structural_similarity(gt_spectrum, pred_spectrum, data_range=1.0)

    if shading_mode == "gouraud":
        r = np.linspace(0, 1, H)
        theta = np.linspace(0, 2.0 * np.pi, W)
    else:
        r = np.linspace(0, 1, H + 1)
        theta = np.linspace(0, 2.0 * np.pi, W + 1)

    r, theta = np.meshgrid(r, theta)

    fig, axs = plt.subplots(1, 2, subplot_kw={'projection': 'polar'}, figsize=(6.4 * 2, 5.6))

    gt_data = np.flipud(gt_spectrum).T
    pred_data = np.flipud(pred_spectrum).T

    axs[0].grid(False)
    axs[0].pcolormesh(theta, r, gt_data, cmap=cmap_temt, shading=shading_mode)
    axs[0].axis('off')

    axs[1].grid(False)
    axs[1].pcolormesh(theta, r, pred_data, cmap=cmap_temt, shading=shading_mode)
    axs[1].axis('off')

    axs[0].text(0.5, -0.10, "GT", transform=axs[0].transAxes, ha='center', va='top',
                fontproperties=font_prop_title, color='black')

    axs[1].text(0.5, -0.10, "Synthesized", transform=axs[1].transAxes, ha='center', va='top',
                fontproperties=font_prop_title, color='black')

    axs[1].text(0.5, -0.20, f"PSNR: {psnr_val:.2f} dB  |  SSIM: {ssim_val:.4f}",
                transform=axs[1].transAxes, ha='center', va='top',
                fontproperties=font_prop_metric, color='dimgray')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=False)
    plt.close()
