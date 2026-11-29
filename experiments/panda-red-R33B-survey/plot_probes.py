"""Native policy input grid with independent camera/kinematics-based XY bounds."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from geometry_audit import HERE, ROOT, read

def main():
    run=ROOT/"panda-public-R33A-TF/combined-2026112202"
    probes=read(HERE/"native.json")
    b=read(HERE/"summary.json")["closed_loop_sensors"]["61"]["blocks"]["blue"]
    fig,axes=plt.subplots(1,2,figsize=(8.5,4.1),layout="constrained",sharey=True)
    for ax,i in zip(axes,(62,69)):
        diag=probes[f"61->{i}"]
        grid=np.load(run/"grids"/f"{i}.npy")
        data=np.ma.masked_where(grid[0]==0,grid[4]).T
        im=ax.imshow(data,extent=(-120,120,-120,120),origin="lower",interpolation="nearest",cmap="cividis",vmin=0,vmax=180)
        for lo,hi,color,label in ((diag["red_low"],diag["red_high"],"#f34a48","Red block"),
                                  (b["low"],b["high"],"#51cbff","Blue block")):
            ax.add_patch(Rectangle(lo[:2],hi[0]-lo[0],hi[1]-lo[1],fill=False,edgecolor=color,lw=2,label=label))
        ax.set_title(f"e{i}   |   gap {diag['archive_gap']:.2f} mm\nXY offset {diag['archive_xy']:.1f} mm")
        ax.set_xlabel("X relative to goal (mm)")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Y relative to goal (mm)")
    axes[0].legend(loc="lower right",fontsize=8)
    fig.colorbar(im,ax=axes,label="Maximum height per cell (mm)",shrink=.83)
    fig.suptitle("2202 native XYZ grid and estimated block footprints")
    fig.savefig(HERE/"red-blue-probes.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    main()
