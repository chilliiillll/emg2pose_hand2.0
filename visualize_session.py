"""Plot an evaluated session and render a schematic virtual hand animation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emg2pose_hand.constants import JOINT_NAMES


def make_html(path, data, max_frames=3000):
    """Display rollout output with illustrative link geometry, angles in radians."""
    if max_frames < 1 or not len(data["angles"]):
        raise ValueError("A positive frame budget and nonempty prediction are required")
    sampled = np.arange(0, len(data["angles"]), max(1, int(np.ceil(len(data["angles"]) / max_frames))))
    boundaries = np.flatnonzero(data["initialized"])
    # Preserve starts and ends of every independent rollout when thinning frames.
    selection = np.unique(np.r_[sampled, boundaries, np.maximum(0, boundaries - 1), len(data["angles"]) - 1])
    payload = {
        "angles": np.round(data["angles"][selection], 5).tolist(),
        "target": np.round(data["target"][selection], 5).tolist(),
        "time": np.round(data["timestamps"][selection] - data["timestamps"][0], 4).tolist(),
        "initialized": data["initialized"][selection].tolist(),
    }
    template = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><title>EMG-driven virtual hand</title>
<style>
body{margin:0;background:#0d1420;color:#e4edf6;font-family:system-ui,sans-serif}main{max-width:980px;margin:24px auto;padding:0 20px}h1{font-size:24px;font-weight:600}p{color:#aebdd0;line-height:1.5}canvas{display:block;width:100%;height:520px;background:#121e2e;border-radius:12px}.controls{display:flex;gap:14px;align-items:center;margin:18px 0}input[type=range]{flex:1}button,select{background:#263c54;color:white;border:0;border-radius:6px;padding:8px 12px}.pred{color:#56d8e7}.target{color:#ffb371}small{color:#aebdd0}
</style><main><h1>EMG-driven virtual hand</h1><p><span class="pred">Predicted pose</span> and <span class="target">reference pose</span>. Display link lengths and axes are illustrative.</p>
<canvas id="hand" width="960" height="520"></canvas>
<div class="controls"><button id="play">Play</button><input id="frame" type="range" min="0" value="0"><select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select><output id="time"></output></div>
<small id="status"></small></main>
<script>
const data=PAYLOAD;
const canvas=document.getElementById('hand'),ctx=canvas.getContext('2d');
const slider=document.getElementById('frame'),play=document.getElementById('play'),clock=document.getElementById('time');
slider.max=data.time.length-1;
function project(p){return [480+3500*(p[0]+0.35*p[2]),430-2800*(p[1]-0.45*p[2])];}
function line(points,color,width,dashed=false){ctx.beginPath();points.forEach((p,i)=>{const xy=project(p);if(i===0)ctx.moveTo(...xy);else ctx.lineTo(...xy);});ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[7,5]:[]);ctx.stroke();ctx.setLineDash([]);}
function pose(q,color,dashed){
 const bases=[[-.027,.046,0],[-.009,.053,0],[.010,.048,0],[.027,.038,0]];
 const lengths=[[.043,.026,.018],[.047,.030,.020],[.044,.028,.019],[.035,.022,.017]];
 line([[-.027,0,0],[-.033,.030,0],...bases,[.030,0,0],[-.027,0,0]],color,3,dashed);
 for(let finger=0;finger<4;finger++){
  const index=4+4*finger,yaw=q[index],points=[bases[finger].slice()];let flex=0;
  for(let joint=0;joint<3;joint++){
   flex+=q[index+1+joint];const previous=points[points.length-1],length=lengths[finger][joint];
   points.push([previous[0]+length*Math.sin(yaw)*Math.cos(flex),previous[1]+length*Math.cos(yaw)*Math.cos(flex),previous[2]-length*Math.sin(flex)]);
  }
  line(points,color,5,dashed);
 }
 let thumb=[[-.025,.012,0]],flex=q[0],yaw=-.95+q[1];
 [.035,.027,.022].forEach((length,index)=>{if(index>0)flex+=q[index+1];const p=thumb[thumb.length-1];thumb.push([p[0]+length*Math.sin(yaw)*Math.cos(flex),p[1]+length*Math.cos(yaw)*Math.cos(flex),p[2]-length*Math.sin(flex)]);});line(thumb,color,5,dashed);
}
function draw(){const i=Number(slider.value);ctx.clearRect(0,0,canvas.width,canvas.height);pose(data.target[i],'#ffb371',true);pose(data.angles[i],'#56d8e7',false);clock.textContent=data.time[i].toFixed(2)+' s';document.getElementById('status').textContent=data.initialized[i]?'Initial pose supplied at this valid-run boundary.':'Predicted state propagated from the preceding frame.';}
let playing=false,lastStamp=null,simTime=0;
play.onclick=()=>{playing=!playing;play.textContent=playing?'Pause':'Play';lastStamp=null;simTime=data.time[Number(slider.value)];};
slider.oninput=()=>{simTime=data.time[Number(slider.value)];draw();};
function animate(stamp){if(playing){if(lastStamp!==null)simTime+=(stamp-lastStamp)/1000*Number(document.getElementById('speed').value);if(simTime>data.time[data.time.length-1])simTime=data.time[0];let i=Number(slider.value);if(data.time[i]>simTime)i=0;while(i<data.time.length-1&&data.time[i+1]<=simTime)i++;slider.value=i;draw();if(i<data.time.length-1&&data.initialized[i+1]&&simTime>data.time[i]+.05&&simTime<data.time[i+1])document.getElementById('status').textContent='Recording gap. Holding the preceding pose.';}lastStamp=stamp;requestAnimationFrame(animate);}
draw();requestAnimationFrame(animate);
</script></html>'''
    path.write_text(template.replace("PAYLOAD", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="NPZ produced by evaluate.py --save-predictions")
    parser.add_argument("--output-dir", type=Path, default=Path("visualizations"))
    parser.add_argument("--joints", default="0,5,6,7", help="Comma-separated joint indices")
    parser.add_argument("--channels", help="Comma-separated zero-based control channels to plot")
    parser.add_argument("--html", action="store_true", help="Also save an interactive schematic hand")
    arguments = parser.parse_args()
    with np.load(arguments.prediction, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    # Older exports were produced exclusively by the MSK baseline.
    decoder_type = str(data.get("decoder_type", "msk"))
    joints = [int(value) for value in arguments.joints.split(",")]
    if not joints or any(index < 0 or index >= 20 for index in joints):
        raise ValueError("Joint indices must be between 0 and 19")
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = data["timestamps"] - data["timestamps"][0]
    figure, axes = plt.subplots(len(joints) + 1, 1, figsize=(12, 2.3 * (len(joints) + 1)), sharex=True)
    for axis, joint in zip(axes[:-1], joints):
        axis.plot(time, np.rad2deg(data["target"][:, joint]), label="Reference", linewidth=1.5)
        axis.plot(time, np.rad2deg(data["angles"][:, joint]), label=f"{decoder_type.upper()} prediction", linewidth=1)
        axis.set_ylabel("Angle (deg)")
        axis.set_title(JOINT_NAMES[joint], loc="left", fontsize=10)
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right")
    num_channels = data["activations"].shape[1]
    if arguments.channels is not None:
        channels = [int(value) for value in arguments.channels.split(",")]
        if any(index < 0 or index >= num_channels for index in channels):
            raise ValueError(f"Control channel indices must be between 0 and {num_channels - 1}")
    elif decoder_type == "msk" or (str(data.get("encoder_type", "cnn")) == "cnn" and
                                   num_channels == 2 * len(JOINT_NAMES)):
        channels = (2 * joints[0], 2 * joints[0] + 1)
    else:
        channels = range(min(2, num_channels))
    for channel in channels:
        if decoder_type == "msk":
            direction = "positive" if channel % 2 == 0 else "negative"
            label = f"{JOINT_NAMES[channel // 2]} {direction} moment unit"
        else:
            label = f"Channel {channel}"
        axes[-1].plot(time, data["activations"][:, channel], label=label)
    axes[-1].set_ylabel("Activation")
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_ylim(-0.05, 1.05)
    axes[-1].legend(loc="upper right")
    for axis in axes:
        for boundary in time[data["initialized"]]:
            axis.axvline(boundary, color="grey", linestyle=":", alpha=0.5)
    figure.tight_layout()
    figure.savefig(arguments.output_dir / f"{arguments.prediction.stem}.png", dpi=150)
    plt.close(figure)
    if arguments.html:
        make_html(arguments.output_dir / f"{arguments.prediction.stem}.html", data)
    print(f"Saved visualizations in {arguments.output_dir}")


if __name__ == "__main__":
    main()
