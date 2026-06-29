import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from skimage import measure


num_states=8

energies = np.loadtxt("./outdir/eigenValues.dat")

for state in range(num_states):
    filename = f"outdir/eigenVector{state}.dat"
    df = pd.read_csv(filename, sep=r'\s+', names=['x', 'y', 'z', 'prob'])

    x_1d=df['x'].unique()
    y_1d=df['y'].unique()
    z_1d=df['z'].unique()

    nX,nY,nZ = len(x_1d), len(y_1d), len(z_1d)
    prob_3d = df['prob'].values.reshape((nZ,nY,nX))


    sorted_probs = np.sort(prob_3d.flatten())[::-1]
    cumulative_probs = np.cumsum(sorted_probs)
    total_prob = cumulative_probs[-1]
    target_prob = 0.85 * total_prob
    index = np.argmax(cumulative_probs >= target_prob)
    iso_level = sorted_probs[index]

    verts, faces,normals,values = measure.marching_cubes(prob_3d, level=iso_level)

    verts[:,0]=z_1d[0]+verts[:,0]*(z_1d[1]-z_1d[0])
    verts[:,1]=y_1d[0]+verts[:,1]*(y_1d[1]-y_1d[0])
    verts[:,2]=x_1d[0]+verts[:,2]*(x_1d[1]-x_1d[0])

    fig = plt.figure(figsize=(7,7), facecolor='black')
    plt.style.use('dark_background')
    fig.tight_layout(pad=0)
    ax = fig.add_subplot(111, projection='3d')

    x_range = x_1d.max()-x_1d.min()
    y_range=y_1d.max() - y_1d.min()
    z_range=z_1d.max() - z_1d.min()

    ax.set_box_aspect((x_range, y_range, z_range))

    ax.set_title(f"State {state} | E = {energies[state,1]}")
    ax.plot_trisurf(verts[:,2], verts[:,1], faces, verts[:,0], cmap='inferno', 
                    lw=0, antialiased=True, alpha=0.6, shade=True, edgecolor='none')

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim(x_1d.min(), x_1d.max())
    ax.set_ylim(y_1d.min(), y_1d.max())
    ax.set_zlim(z_1d.min(), z_1d.max())
    
    ax.grid(False)
    ax.axis('off')
    

    def update(frame):
        ax.view_init(elev=25, azim=frame*3)
        return fig
    
    ani = FuncAnimation(fig,update,frames=120, interval=150)
    out_gif = f"outdir/anim_state{state}.gif"
    ani.save(out_gif, writer='pillow', fps=20)
    plt.close(fig)