"""Export exposed faces of predicted occupied voxels as a blocky OBJ mesh.

This requires only NumPy. It is not a Marching Cubes surface reconstruction.
"""
import argparse
from pathlib import Path
import numpy as np


def export(field, output):
    inside = np.asarray(field) < 0
    if inside.ndim != 3 or not np.isfinite(field).all() or not inside.any():
        raise ValueError('Need a finite nonempty 3D occupied prediction')
    faces = [((-1,0,0),[(0,0,0),(0,0,1),(0,1,1),(0,1,0)]),((1,0,0),[(1,0,0),(1,1,0),(1,1,1),(1,0,1)]),((0,-1,0),[(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),((0,1,0),[(0,1,0),(0,1,1),(1,1,1),(1,1,0)]),((0,0,-1),[(0,0,0),(0,1,0),(1,1,0),(1,0,0)]),((0,0,1),[(0,0,1),(1,0,1),(1,1,1),(0,1,1)])]
    vertices = {}; quads=[]
    for cell in np.argwhere(inside):
        for direction,corners in faces:
            neighbor=cell+direction
            if all(0<=neighbor[d]<inside.shape[d] for d in range(3)) and inside[tuple(neighbor)]:continue
            quad=[]
            for corner in corners:
                vertex=tuple(cell+corner)
                if vertex not in vertices:vertices[vertex]=len(vertices)+1
                quad.append(vertices[vertex])
            quads.append(quad)
    with Path(output).open('w') as handle:
        handle.write('# Exposed voxel faces; coordinates normalized to [-1,1]\n')
        for vertex in vertices:
            coords=[2*vertex[d]/inside.shape[d]-1 for d in range(3)]
            handle.write('v '+' '.join(map(str,coords))+'\n')
        for face in quads:handle.write('f '+' '.join(map(str,face))+'\n')
    return len(vertices),len(quads)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('prediction',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--index',type=int,default=0);args=parser.parse_args()
    array=np.load(args.prediction,allow_pickle=False)
    field=array['prediction'][args.index] if isinstance(array,np.lib.npyio.NpzFile) else array
    print('vertices, exposed quads:',export(field,args.output))
