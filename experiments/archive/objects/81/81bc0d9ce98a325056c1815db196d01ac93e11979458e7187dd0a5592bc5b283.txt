import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
sys.path.insert(0,'P6/upstream')
from emg2pose.kinematics import forward_kinematics, load_default_hand_model

out=Path('P13')
out.mkdir(exist_ok=True)
arms=['natural','I3b_smooth','I3b_learned','I5','I5_reset']
chains=[[5,6,7,0],[5,8,9,10,1],[5,11,12,13,2],[5,14,15,16,3],[5,17,18,19,4]]
for seed in sys.argv[1:] or ['42','43','44']:
    root=Path('P11/final')/seed
    angles=np.stack([np.load(root/(a+'.npy')) for a in arms])
    with torch.no_grad():
        xyz=forward_kinematics(torch.tensor(angles).deg2rad().transpose(1,2).contiguous(),
                               load_default_hand_model()).numpy()
    assert xyz.shape==(5,141,21,3) and np.isfinite(xyz).all()
    np.savez_compressed(out/(seed+'.npz'),xyz=xyz,arms=arms,angles=angles)
    xyz=xyz-xyz[:,:,5:6]
    frames=[]
    scale=108/np.linalg.norm(xyz,axis=-1).max()
    for i in range(141):
        im=Image.new('RGB',(1200,540),'#101923')
        draw=ImageDraw.Draw(im)
        draw.text((12,8),f'FT1   /   seed {seed}   /   window 0   /   +30 deg      {10*i} ms      release 100 ms   |   reset 400 ms')
        for k,name in enumerate(arms):
            draw.text((240*k+80,36),name,fill='#ffffff')
            for row,(a,b) in enumerate([(0,1),(2,1)]):
                xy=xyz[k,i][:,[a,b]]*np.array([scale,-scale])+[120+240*k,165+235*row]
                for chain,color in zip(chains,['#a1bace','#ffae56','#42dac6','#a1bace','#a1bace']):
                    draw.line(list(map(tuple,xy[chain])),fill=color,width=5)
                    for x,y in xy[chain]:
                        draw.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='white')
        draw.rectangle((0,534,1+i*1198//140,539),fill='#42dac6')
        frames.append(im)
    path=out/(seed+'.gif')
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=40,loop=0)
    assert Image.open(path).n_frames==141
