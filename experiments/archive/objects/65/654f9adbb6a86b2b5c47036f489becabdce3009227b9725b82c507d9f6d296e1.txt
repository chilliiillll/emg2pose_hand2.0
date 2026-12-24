"""Plot one matched window near both models' median 0u-versus-2u divergence."""
import csv

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run import DATA, OUT, RUN_DIRS, HandModule
from emg2pose_hand.constants import JOINT_NAMES


@torch.inference_mode()
def main():
    with (OUT/"metrics_by_window.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["mode"] == "1"]
    gaps = {}
    for row in rows:
        key = (row["filename"], int(row["start"]))
        gaps.setdefault(key, {})[row["model"]] = float(row["gap_0_vs_2_deg"])
    scores = np.array([[g["B"],g["B+C"]] for g in gaps.values()])
    distance = np.abs(scores-np.median(scores, axis=0))/scores.std(axis=0)
    filename, start = list(gaps)[distance.sum(axis=1).argmin()]
    with h5py.File(DATA/(filename+".hdf5"), "r") as f:
        raw = f["emg2pose/timeseries"][start:start+11790]
    target = np.ascontiguousarray(raw["joint_angles"][1790::20], dtype=np.float32)
    joint = np.ptp(target,axis=0).argmax()
    t = np.arange(500)/100
    figure, axes = plt.subplots(2,1,sharex=True,sharey=True,figsize=(8.5,5.6),layout="constrained")
    for ax,(name,path) in zip(axes,RUN_DIRS.items()):
        module = HandModule.load_from_checkpoint(str(path/"checkpoints/best.ckpt"),map_location="cpu")
        model = module.model.eval().cuda()
        raw_emg = raw["emg"][1391:11771].astype(np.float32)
        x = (raw_emg - np.asarray(module.stats["mean"],np.float32))/np.asarray(module.stats["std"],np.float32)
        pose = torch.as_tensor(target[:1],device="cuda")
        drives = model(torch.from_numpy(np.ascontiguousarray(x.T)).cuda()[None],pose)["activations"]
        feeds = (0*drives,.5*drives,drives,2*drives)
        p = model.decoder(torch.cat(feeds),pose.repeat(4,1),dt=model.dt)["angles"].cpu().numpy()
        for k,(label,color) in enumerate(zip(("0u","0.5u","1u","2u"),("#C46232","#B89330","#116A75","#78519A"))):
            ax.plot(t,np.rad2deg(p[k,:,joint]),label=label,color=color,lw=1.5)
        ax.plot(t,np.rad2deg(target[:,joint]),color="#222222",linestyle="--",lw=1.25,label="Ground truth")
        ax.set_ylabel("Angle (degrees)")
        ax.set_title(name,loc="left",fontsize=11,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(ncol=5,loc="upper right",frameon=False)
    axes[1].set_xlabel("Time from initialization (s)")
    figure.suptitle(f"Drive scaling on the same window  |  {JOINT_NAMES[joint]}",fontsize=14)
    figure.savefig(OUT/"example.png", dpi=165)
    print(filename, start, JOINT_NAMES[joint], gaps[(filename,start)])


if __name__ == "__main__":
    main()
