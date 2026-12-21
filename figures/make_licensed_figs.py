"""Replace every Google Street View panel in Fig. 1, Fig. 3 and the graphical abstract.
Fig. 1 a: authors' own field photo; b: map drawn from the Pasadena inventory; d: Mapillary highway test photo.
Fig. 3 a-f: Mapillary highway test photos. All overlays come from the released labels and predictions."""
import sys,glob,math,numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, pymupdf
from matplotlib.patches import Rectangle
from PIL import Image
R,HW,FIELD,OLD,OUT=sys.argv[1:6]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'savefig.dpi':300,'pdf.fonttype':42})
C_OURS,C_INV,C_KEY,C_BOX,C_REF='#1f5f99','0.25','#d4237a','#ffd400','#39d353'
H=pd.read_csv(R+'/data/highway_test_trunk_points.csv',dtype={'id':str});P=pd.read_csv(R+'/results/hw_test_preds_hwb_s0.csv',dtype={'id':str});P=P[P.score>=.25]
FT=pd.read_csv(R+'/data/field_trees_bangladesh.csv')
hw=lambda i:Image.open(f'{HW}/{i}.jpg').convert('RGB')
def off(ax):
    ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)
def aspect(ax):
    b=ax.get_position();f=ax.figure;return b.width*f.get_figwidth()/(b.height*f.get_figheight())
def field(ax):
    im=Image.open(FIELD).convert('RGB');t=FT[FT.photo==FIELD.split('/')[-1]].iloc[0]
    W=im.width;h=W/aspect(ax);y0=t.trunk_v-0.80*h;im=im.crop((0,int(y0),W,int(y0+h)));s=1200/W;im=im.resize((1200,int(h*s)),Image.LANCZOS)
    ax.imshow(im,aspect='auto');off(ax);x,y=t.trunk_u*s,(t.trunk_v-y0)*s
    ax.scatter([x],[y],s=38,facecolor='none',edgecolor=C_REF,lw=1.4,zorder=4)
    ax.text(x+45,y,f'trunk base, {t.aruler_m:.1f} m (ARuler)',color='white',fontsize=6,va='center',bbox=dict(boxstyle='square,pad=0.2',fc='black',ec='none',alpha=.6))
def pasmap(ax):
    G=pd.read_csv(R+'/results/pas_test_gt.csv');M=pd.read_csv(R+'/results/pas_student_test_trees.csv')
    la0,lo0=34.1464,-118.1524;f=lambda d:((d.lng-lo0)*111320*math.cos(math.radians(la0)),(d.lat-la0)*110950)
    hh=190;ww=hh*aspect(ax);x,y=f(G);mx,my=f(M)
    ax.set_facecolor('#f6f7f8');ax.scatter(x,y,s=9,facecolor='none',edgecolor=C_INV,lw=.55);ax.scatter(mx,my,s=3.2,color=C_OURS,lw=0)
    ax.set_xlim(-ww,ww);ax.set_ylim(-hh,hh);ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_color('0.75');s.set_lw(.5)
    ax.plot([ww-115,ww-15],[-hh+16]*2,color='black',lw=1.2);ax.text(ww-65,-hh+20,'100 m',ha='center',va='bottom',fontsize=6,bbox=dict(boxstyle='square,pad=0.1',fc='white',ec='none',alpha=.85))
def trunk(ax):
    i='2213125326151400';im=hw(i);W,Hh=im.size;r=P[P.id==i].sort_values('score').iloc[-1]
    h=1.30*(r.y1-r.y0)*Hh;w=h*aspect(ax);x1=W;x0=x1-w;y0=(r.y0*Hh)-.10*h;k=4
    im=im.crop((round(x0),round(y0),round(x1),round(y0+h)));im=im.resize((im.width*k,im.height*k),Image.LANCZOS);ax.imshow(im,aspect='auto');off(ax)
    X=lambda u:(u*W-x0)*k;Y=lambda v:(v*Hh-y0)*k
    ax.set_xlim(0,im.width);ax.set_ylim(im.height,0)
    ax.add_patch(Rectangle((X(r.x0),Y(r.y0)),X(r.x1)-X(r.x0)-6,Y(r.y1)-Y(r.y0),fill=False,ec=C_BOX,lw=1))
    bx,by=X((r.x0+r.x1)/2),Y(r.y1)
    ax.plot([bx],[by],marker='x',ms=6,mew=1.6,color='white',zorder=4);ax.plot([bx],[by],marker='x',ms=6,mew=.6,color='black',zorder=5)
    ax.scatter([X(r.ku)],[Y(r.kv)],s=26,color=C_KEY,edgecolor='white',lw=.7,zorder=6)
    ax.text(.03,.04,'box bottom',transform=ax.transAxes,color='white',fontsize=6,va='bottom',bbox=dict(boxstyle='square,pad=0.15',fc='black',ec='none',alpha=.55))
    ax.text(.97,.04,'trunk base',transform=ax.transAxes,color=C_KEY,fontsize=6,va='bottom',ha='right',fontweight='bold',bbox=dict(boxstyle='square,pad=0.15',fc='white',ec='none',alpha=.85))
# ---- Fig 1 overlay
fig=plt.figure(figsize=(7.2,5.6));L,R_,g=.035,.99,.02;w3=(R_-L-2*g)/3;w4=(R_-L-3*.035)/4
A=fig.add_axes([L,.655,w3,.255]);B=fig.add_axes([L+w3+g,.655,w3,.255]);D=fig.add_axes([L,.255,w4,.31])
field(A);pasmap(B);trunk(D)
for ax,l,t,s,fs in ((A,'a','Bangladesh field photos','distance test: 26 trees with ARuler distances',6),(B,'b','Pasadena city inventory','test bed: ○ inventory records  ● mapped trees',6),(D,'d','Trunk base','one ground point per tree',5.6)):
    ax.set_title(r'$\bf{'+l+r'}$  '+t,loc='left',fontsize=7.2,pad=10);ax.text(0,1.015,s,transform=ax.transAxes,fontsize=fs,color='0.35',va='bottom')
for k_,l_,t_ in ((1,'e','Range'),(2,'f','Merge views into trees')):
    q_=fig.add_axes([L+k_*(w4+.035),.255,w4,.31]);q_.axis('off');q_.set_title(r'$\bf{'+l_+r'}$  '+t_,loc='left',fontsize=7.2,pad=10)
fig.text(L,.965,'Data',fontsize=8,fontweight='bold',color=C_OURS,va='center');fig.text(L,.615,'Pipeline (no tree height, no depth network)',fontsize=8,fontweight='bold',color=C_OURS,va='center')
fig.savefig('/tmp/ov.pdf',transparent=True);plt.close(fig)
d=pymupdf.open(OLD+'/fig_overview.pdf');p=d[0];PW,PH=p.rect.width,p.rect.height
for ax_ in ((L,.655,w3,.255),(L+w3+g,.655,w3,.255),(L,.255,w4,.31)):
    x,y,w,h=ax_;p.add_redact_annot(pymupdf.Rect(x*PW-2,(1-y-h)*PH-22,(x+w)*PW+2,(1-y)*PH+2))
for y in (.965,.615):p.add_redact_annot(pymupdf.Rect(L*PW-2,(1-y)*PH-5.5,.6*PW,(1-y)*PH+4))
p.add_redact_annot(pymupdf.Rect((L+w4+.035)*PW-2,(1-.565)*PH-17,(L+3*(w4+.035))*PW-4,(1-.565)*PH-10.5))
p.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_REMOVE,graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
p.show_pdf_page(p.rect,pymupdf.open('/tmp/ov.pdf'),0)
d.save(OUT+'/fig_overview.pdf',garbage=4,deflate=True)
# ---- Fig 3
fig=plt.figure(figsize=(7.2,4.55));w,h,gx=.312,.375,.022
ex=[('315870757932681','Marked trees found'),('292673113194774','Small, distant trees missed'),('1445268932732787','Continuous row: one box, several trees'),
    ('1064189638335968','Trunk bases hidden by barrier and shrubs'),('2719212188464410','Marked trees inside group boxes'),('1527988998774931','Roadside row missed')]
for k,(i,t) in enumerate(ex):
    ax=fig.add_axes([.01+k%3*(w+gx),(.535,.075)[k//3],w,h]);im=hw(i);W,Hh=im.size;ax.imshow(im,aspect='auto');off(ax)
    for r in P[P.id==i].itertuples():
        ax.add_patch(Rectangle((r.x0*W,r.y0*Hh),(r.x1-r.x0)*W,(r.y1-r.y0)*Hh,fill=False,ec=C_BOX,lw=1.1));ax.scatter([r.ku*W],[r.kv*Hh],s=16,color=C_KEY,ec='white',lw=.5,zorder=5)
    q=H[(H.id==i)&(H.status=='done')];ax.scatter(q.u*W,q.v*Hh,s=30,facecolor='none',edgecolor=C_REF,lw=1.1,zorder=4)
    ax.set_xlim(0,W);ax.set_ylim(Hh,0);ax.set_title(t,loc='left',fontsize=7,pad=3);b=ax.get_position();fig.text(b.x0,b.y1+.045,'abcdef'[k],fontsize=9,fontweight='bold',va='bottom')
    hit=sum(any(r.x0<=a.u<=r.x1 and r.y0<=a.v<=r.y1 for r in P[P.id==i].itertuples()) for a in q.itertuples());print('abcdef'[k],i,W,Hh,'marked',len(q),'inside',hit,'hidden',(q.visible==1).sum())
Ln=mpl.lines.Line2D
lg=fig.legend(handles=[Ln([],[],color=C_BOX,lw=1.4,label='detector box'),Ln([],[],marker='o',ls='',ms=4,color=C_KEY,label='predicted trunk base'),Ln([],[],marker='o',ls='',ms=5,mfc='none',mec=C_REF,mew=1.1,label='trunk base marked by annotator')],loc='lower center',ncol=3,fontsize=6.5,frameon=True,facecolor='.25',edgecolor='none',bbox_to_anchor=(.5,0),borderpad=.4)
[t.set_color('white') for t in lg.get_texts()]
fig.savefig(OUT+'/fig_examples.pdf');plt.close(fig)
# ---- graphical abstract
ga=Image.open(OLD+'/graphical_abstract.png').convert('RGB');GW,GH=ga.size
fig=plt.figure(figsize=(GW/300,GH/300));ax=fig.add_axes([.21,.05,.18,.72]);trunk(ax);fig.savefig('/tmp/ga.png',dpi=300);plt.close(fig)
n=Image.open('/tmp/ga.png').convert('RGB').resize((GW,GH));bx=(math.floor(.21*GW)-1,math.floor(.23*GH)-1,math.ceil(.39*GW)+1,math.ceil(.95*GH)+1);ga.paste(n.crop(bx),bx[:2]);ga.save(OUT+'/graphical_abstract.png',dpi=(300,300))
for n in('fig_overview','fig_examples'):
    q=pymupdf.open(f'{OUT}/{n}.pdf')[0];print(n,[(i['width'],i['height'],[round(v) for v in i['bbox']]) for i in q.get_image_info()]);q.get_pixmap(dpi=200).save(f'{OUT}/{n}_prev.png')
