# Copied from jik876/hifi-gan (MIT License, Copyright (c) 2020 Jungil Kong; see LICENSE in this directory),
# file `utils.py` at commit 4769534d45265d52a904b850da5a622601885777,
# source sha256 bd93329bf20c16d5226bd9e57d26b1a4afc453fb267081d810a8e0d4ddc73bed.
# Patches (listed in PATCHES.md):
#   P-U1  matplotlib is imported inside plot_spectrogram (the module imports without matplotlib).
#   P-U2  load_checkpoint passes weights_only explicitly (default True). torch >= 2.6 changed the default;
#         g_* / do_* files hold only tensors, dicts, lists and numbers, which the weights-only unpickler loads,
#         including the legacy (pre-zip, torch 1.4) format of the UNIVERSAL_V1 files.
import glob
import os
import torch
from torch.nn.utils import weight_norm


def plot_spectrogram(spectrogram):
    import matplotlib  # P-U1
    matplotlib.use("Agg")
    import matplotlib.pylab as plt

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower",
                   interpolation='none')
    plt.colorbar(im, ax=ax)

    fig.canvas.draw()
    plt.close()

    return fig


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def apply_weight_norm(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        weight_norm(m)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size*dilation - dilation)/2)


def load_checkpoint(filepath, device, weights_only=True):  # P-U2
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device, weights_only=weights_only)  # P-U2
    print("Complete.")
    return checkpoint_dict


def save_checkpoint(filepath, obj):
    print("Saving checkpoint to {}".format(filepath))
    torch.save(obj, filepath)
    print("Complete.")


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '????????')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return None
    return sorted(cp_list)[-1]
