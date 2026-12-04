"""Vector schematic of critic-update data flow, derived from the implementation."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from plot_style import apply_style, save_figure, DOUBLE_COLUMN_INCHES


def draw(output):
    apply_style()
    plt.rcParams['mathtext.fontset'] = 'stix'
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_INCHES,3.35))
    fig.subplots_adjust(left=.015,right=.985,bottom=.02,top=.98)
    ax.set(xlim=(0,10),ylim=(0,4.6))
    ax.axis('off')
    blue, orange, ink = '#0072B2', '#D55E00', '#253044'
    def box(x,y,w,h,text,color=blue):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=color,lw=1))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9,color=ink)
    def arrow(start,end,dashed=False):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=9,
                                   linewidth=.8,color=ink,linestyle='--' if dashed else '-'))
    ax.text(.1,4.38,'A  SAC: online and target critics',weight='bold',fontsize=10)
    box(.15,3.48,1.35,.5,r'$(s,a)$')
    box(.15,2.68,1.35,.5,r"$(s',a'),\ a'\sim\pi$")
    box(2.15,3.48,2.1,.5,'Online twin critics')
    box(2.15,2.68,2.1,.5,'Target twin critics')
    box(5.05,3.48,1.25,.5,r'$Q_1,Q_2$')
    box(5.05,2.68,1.25,.5,r"$Q'_1,Q'_2$")
    box(7.3,3.48,2.3,.5,'Critic squared loss')
    box(7.3,2.68,2.3,.5,'Detached target y')
    for y in [3.73,2.93]:
        arrow((1.5,y),(2.15,y)); arrow((4.25,y),(5.05,y)); arrow((6.3,y),(7.3,y))
    arrow((8.45,3.18),(8.45,3.48))
    arrow((3.2,3.48),(3.2,3.18),True)
    ax.text(4.35,3.33,'Polyak update',fontsize=8,ha='center',va='center')
    ax.plot([.1,9.9],[2.42,2.42],color='#D5D9DF',lw=.6)
    ax.text(.1,2.17,'B  CrossQ: one joint forward through online critics',weight='bold',fontsize=10)
    box(.15,1.33,1.35,.5,r'$(s,a)$',orange)
    box(.15,.53,1.35,.5,r"$(s',a'),\ a'\sim\pi$",orange)
    box(2.15,.8,1.1,.8,'Stack\n2B rows',orange)
    box(3.85,.8,2.15,.8,'Online twin critics\nJoint normalization',orange)
    box(6.65,1.33,1.05,.5,r'$Q_1,Q_2$',orange)
    box(6.65,.53,1.05,.5,r"$Q'_1,Q'_2$",orange)
    box(8.35,1.33,1.4,.5,'Critic loss',orange)
    box(8.35,.53,1.4,.5,'sg(target y)',orange)
    arrow((1.5,1.58),(2.15,1.4)); arrow((1.5,.78),(2.15,1.0))
    arrow((3.25,1.2),(3.85,1.2))
    arrow((6,1.4),(6.65,1.58)); arrow((6,1),(6.65,.78))
    arrow((7.7,1.58),(8.35,1.58)); arrow((7.7,.78),(8.35,.78))
    arrow((9.05,1.03),(9.05,1.33))
    ax.text(6.32,1.2,'split',ha='center',va='center',fontsize=8)
    ax.text(.15,.13,'y uses reward, termination mask, minimum successor Q and policy entropy; sg = stop-gradient.',fontsize=8)
    output.parent.mkdir(parents=True,exist_ok=True)
    save_figure(fig,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    draw(args.output)
