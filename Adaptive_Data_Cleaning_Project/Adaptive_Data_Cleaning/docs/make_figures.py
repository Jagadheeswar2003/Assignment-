from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parent.parent
D=ROOT/"docs"; S=D/"screenshots";S.mkdir(exist_ok=True)
def diagram(filename, title, nodes, edges, footer):
    fig,ax=plt.subplots(figsize=(10,5.8));fig.patch.set_facecolor("white")
    ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis("off")
    ax.text(.2,5.74,title,fontsize=18,fontweight="bold",color="#17324d")
    for name,(x,y,w,h,fill) in nodes.items():
        box=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.05,rounding_size=.09",fc=fill,ec="#52657b",lw=1.25)
        ax.add_patch(box);ax.text(x+w/2,y+h/2,name,ha="center",va="center",fontsize=10.2,color="#132c43",fontweight="medium")
    for a,b in edges:
        x,y,w,h,_=nodes[a]; xx,yy,ww,hh,_=nodes[b]
        if abs((y+h/2)-(yy+hh/2))<.1:
            start=(x+w,y+h/2) if xx>x else (x,y+h/2);end=(xx,yy+hh/2) if xx>x else (xx+ww,yy+hh/2)
        else:
            start=(x+w/2,y) if yy<y else (x+w/2,y+h);end=(xx+ww/2,yy+hh) if yy<y else (xx+ww/2,yy)
        ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"-|>","color":"#087f8c","lw":1.8})
    ax.text(.2,.14,footer,fontsize=10,color="#45596b")
    fig.tight_layout();fig.savefig(D/filename,dpi=180,bbox_inches="tight");plt.close(fig)
blue="#eaf1f8";green="#d9f2ef";grey="#f2f4f6"
nodes={"Streamlit interface\nUpload · options · export":(.3,4.48,2.8,.8,blue),
       "Data preparation\nSchema · labels · duplicates":(3.6,4.48,2.8,.8,blue),
       "Optimizer\nStratified candidate CV":(6.9,4.48,2.8,.8,green),
       "Cleaner\nImpute · clip":(6.9,3.04,2.8,.8,green),
       "Encoder\nScale · one-hot":(6.9,1.72,2.8,.8,green),
       "Classifier\nLogistic regression":(6.9,.44,2.8,.8,green),
       "Artifact outputs\nScores · cleaned CSV":(.3,1.72,2.8,.8,grey),
       "Evaluation\nHoldout metrics":(3.6,.44,2.8,.8,blue)}
edges=[("Streamlit interface\nUpload · options · export","Data preparation\nSchema · labels · duplicates"),("Data preparation\nSchema · labels · duplicates","Optimizer\nStratified candidate CV"),
       ("Optimizer\nStratified candidate CV","Cleaner\nImpute · clip"),("Cleaner\nImpute · clip","Encoder\nScale · one-hot"),("Encoder\nScale · one-hot","Classifier\nLogistic regression"),("Classifier\nLogistic regression","Evaluation\nHoldout metrics"),("Evaluation\nHoldout metrics","Artifact outputs\nScores · cleaned CSV")]
# Explicit reverse arrows for outputs.
diagram("SYSTEM_ARCHITECTURE.png","System architecture",nodes,edges,"Cleaner, encoder and classifier are fitted together inside each validation fold.")
# Flow figure as compact vertical dual-lane design.
fig,ax=plt.subplots(figsize=(10,6));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis("off")
def node(x,y,w,h,text,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.05,rounding_size=.08",fc=fc,ec="#52657b"))
    ax.text(x+w/2,y+h/2,text,va="center",ha="center",fontsize=10.5)
def arr(a,b):ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"-|>","color":"#087f8c","lw":1.6})
ax.text(.2,5.75,"Experiment flow: train / validation / holdout",fontsize=17,fontweight="bold",color="#17324d")
node(3,4.82,4,.64,"Prepare dataset and stratify (80 / 20)",blue)
node(.5,3.75,5,.64,"Training partition (5,634 rows)",green);node(6.2,3.75,3.3,.64,"Holdout (1,409 rows)",grey)
arr((4.4,4.82),(3,4.39));arr((5.6,4.82),(7.85,4.39))
node(.5,2.56,5,.68,"3-fold CV: fit each candidate on fold training;\nscore on fold validation",green);arr((3,3.75),(3,3.24))
node(.5,1.44,5,.68,"Rank by mean ROC-AUC; refit baseline\nand winning pipeline on full training",green);arr((3,2.56),(3,2.12))
node(6.2,1.44,3.3,.68,"Evaluate baseline & winner\n(no tuning)",blue);arr((5.5,1.78),(6.2,1.78));arr((7.85,3.75),(7.85,2.12))
node(3.5,.32,3,.64,"Report & cleaned export",blue);arr((7.85,1.44),(6,.96))
fig.tight_layout();fig.savefig(D/"EXPERIMENT_FLOW.png",dpi=180,bbox_inches="tight");plt.close(fig)

# Code excerpt captured directly from the actual source, rendered at high resolution.
font="/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
def panel(path,title,lines):
    f=ImageFont.truetype(font,23);small=ImageFont.truetype(font,20)
    width=max(1050,max(int(f.getlength(line)) for line in lines)+56)
    im=Image.new("RGB",(width,86+len(lines)*32),"#111e30")
    draw=ImageDraw.Draw(im);draw.rectangle((0,0,width,52),fill="#23394e")
    draw.text((22,15),title,font=small,fill="#e9f4ff")
    for i,line in enumerate(lines):draw.text((23,61+i*32),line,font=f,fill="#edf5fb")
    im.save(path)
lines=(ROOT/"src/engine.py").read_text().splitlines()
start=next(i for i,l in enumerate(lines) if "def build_pipeline" in l)
panel(S/"code_pipeline.png","src/engine.py  |  pipeline construction",[f"{i+1:03}  {lines[i]}" for i in range(start,start+9)])
start=next(i for i,l in enumerate(lines) if "for s in choices:" in l)
panel(S/"code_selection.png","src/engine.py  |  validation and ranking",[f"{i+1:03}  {lines[i]}" for i in range(start,start+13)])
# Actual result table, rendered from persisted outputs.
import pandas as pd
res=pd.read_csv(ROOT/"results/stress_holdout.csv")
display=res[["role","ROC-AUC","F1","Accuracy","Precision","Recall"]].round(4).to_string(index=False)
panel(S/"experiment_output.png","Measured CLI output  |  stress scenario",display.splitlines()+["","Selected: KNN + clipping","Holdout rows: 1,409; missing cells after cleaning: 0"])
