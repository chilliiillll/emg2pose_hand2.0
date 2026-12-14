import ctypes as ct
import json
import math
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg

out=Path(__file__).resolve().parent
data=np.load(out/'mesh.npz')
verts=data['verts'].astype('float32')/100
tri=data['tri'].astype('uint16')
clips=json.loads((out.parent/'clips.json').read_text())
renderer=ct.CDLL(str(out/'raster.so')).draw_mesh
ptr=ct.c_void_p
renderer.argtypes=[ct.c_int,ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr]
W,H=1440,680
inks=np.array([[195,203,214],[105,193,200],[232,171,120]],np.float32)
def font(size,weight=''):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+weight+'.ttf',size)
title,body,small,big=font(35,'-Bold'),font(22),font(17),font(27,'-Bold')
def panel(v,yaw,ink):
    pw,ph=460,430
    x,y,z=v[:,0]-78,v[:,1]+19,v[:,2]-7
    side=-z*np.cos(yaw)+y*np.sin(yaw)
    depth=z*np.sin(yaw)+y*np.cos(yaw)
    pitch=.18
    vert=x*np.cos(pitch)-depth*np.sin(pitch)
    depth2=x*np.sin(pitch)+depth*np.cos(pitch)
    geometry=np.stack([side,vert,depth2],axis=1)
    a,b,c=geometry[tri].transpose(1,0,2)
    fn=np.cross(b-a,c-a)
    n=np.zeros_like(geometry)
    for j in range(3): np.add.at(n,tri[:,j],fn)
    n/=np.maximum(1e-6,np.linalg.norm(n,axis=1,keepdims=True))
    n=np.where(n[:,2:3]<0,-n,n)
    lit=np.ascontiguousarray(.51+.52*np.maximum(0,n@np.array([-.48,.58,.66],np.float32))+.07*n[:,2]**6,dtype='float32')
    scale=1.9001903311990154
    p=np.ascontiguousarray(np.stack([222.16662797584343+scale*side,230.4719147481939-scale*vert,depth2],axis=1),np.float32)
    bg=np.full((ph,pw,3),[24,34,44],np.uint8)
    renderer(pw,ph,bg.ctypes.data,p.ctypes.data,lit.ctypes.data,tri.ctypes.data,len(tri),ink.ctypes.data)
    return Image.fromarray(bg)
def make_frame(index):
    clip=clips[index//150]
    t=(index%150)/25
    yaw=math.radians(26+48*math.sin(t*math.tau/6-.65))
    im=Image.new('RGB',(W,H),'#101922'); d=ImageDraw.Draw(im)
    d.text((27,15),'3D hand tracking',font=title,fill='white')
    d.text((27,70),f"Test split   {clip['group']}     /     Clip {index//150+1} of 3",font=body,fill='#b7c5d0')
    d.text((1110,36),f'{t:.2f} s   /   6.00 s',font=body,fill='white')
    for k,label in enumerate(['Ground truth','B','B+C']):
        xx=18+476*k
        d.rounded_rectangle((xx,120,xx+460,600),radius=11,fill='#18222c')
        d.text((xx+18,135),label,font=big,fill=tuple(inks[k].astype(int)))
        if k: d.text((xx+164,144),f"clip MAE   {clip[['','B_mae_deg','BC_mae_deg'][k]]:.2f}°",font=small,fill='#dbe2e6')
        im.paste(panel(verts[index,k],yaw,inks[k]),(xx,166))
    d.text((27,620),'UmeTrack hand mesh    /    Synchronized poses and camera    /    Fixed wrist',font=small,fill='#b7c5d0')
    d.rectangle((27,661,1413,665),fill='#263b47')
    d.rectangle((27,661,27+1386*(index+1)/450,665),fill='#70babe')
    return im
ff=imageio_ffmpeg.get_ffmpeg_exe()
cmd=[ff,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','25','-i','-','-an','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(out/'B-vs-BC-3D.mp4')]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
    for i in range(450):
        im=make_frame(i)
        if i==45: im.save(out/'3D-preview.jpg',quality=94)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait()==0
print(imageio_ffmpeg.count_frames_and_secs(str(out/'B-vs-BC-3D.mp4')))
