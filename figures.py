"""Generate self-contained TikZ pictures from the numerical tables."""
from pathlib import Path
from math import hypot, log10, sqrt

def data(name):
    lines=(Path(__file__).parent/'graph'/(name+'.dat')).read_text().splitlines()
    return [tuple(map(float,line.split()[:2])) for line in lines]

def num(x):
    s=('%.4f'%x).rstrip('0').rstrip('.')
    return '0' if s=='-0' else s

def pt(x,y):
    return '('+num(x)+','+num(y)+')'

def reduce_pts(p,tol=.003):
    if len(p)<3:
        return p
    (x,y),(a,b)=p[0],p[-1]
    dx,dy=a-x,b-y
    e,i=max((abs(dx*(v-y)-dy*(u-x)),i) for i,(u,v) in enumerate(p[1:-1],1))
    if e<=hypot(dx,dy)*tol:
        return [p[0],p[-1]]
    return reduce_pts(p[:i+1],tol)[:-1]+reduce_pts(p[i:],tol)

figures={}
s=[]
add=s.append

def finish(tag):
    figures['%FIG'+tag]=r'\begin{tikzpicture}[font=\footnotesize,line join=round,line cap=round]'+'\n'+'\n'.join(s)+'\n'+r'\end{tikzpicture}\par\smallskip'
    s.clear()

def line(x,y,a,b,opt='black!60,thin'):
    add(r'\draw['+opt+']'+pt(x,y)+'--'+pt(a,b)+';')

def note(x,y,label,opt=''):
    add(r'\node[inner sep=1pt,'+opt+'] at '+pt(x,y)+'{'+label+'};')

def dot(x,y,col):
    add(r'\draw[fill='+col+',draw=white,line width=.6pt]'+pt(x,y)+' circle(2.35pt);')

def path(p,col):
    pts=[pt(*z) for z in reduce_pts(p)]
    add(r'\draw['+col+',line width=1.05pt] plot coordinates {')
    for j in range(0,len(pts),6):
        add('  '+''.join(pts[j:j+6]))
    add('};')

def axes(x0,width,height,xlim,ylim,xmarks,ymarks,xlab,ylab,dash=(),grid=True):
    xl,xh=xlim
    yl,yh=ylim
    X=lambda x:x0+width*(x-xl)/(xh-xl)
    Y=lambda y:height*(y-yl)/(yh-yl)
    for marks,hor in [(xmarks,True),(ymarks,False)]:
        for v in marks:
            a,b=v if isinstance(v,tuple) else (v,str(v))
            t='$'+b+'$'
            if hor:
                if grid and a>xl: line(X(a),0,X(a),height,'black!10,very thin')
                line(X(a),0,X(a),-.065)
                note(X(a),-.10,t,'anchor=north')
            else:
                if a in dash: line(x0,Y(a),x0+width,Y(a),'black!50,dashed,thin')
                elif grid and a>yl: line(x0,Y(a),x0+width,Y(a),'black!10,very thin')
                line(x0-.065,Y(a),x0,Y(a))
                note(x0-.105,Y(a),t,'anchor=east')
    line(x0,0,x0+width,0)
    line(x0,0,x0,height)
    if xlab: note(x0+width/2,-.55,'$'+xlab+'$','anchor=north')
    if ylab: note(x0,height+.13,'$'+ylab+'$','anchor=south')
    return X,Y

def draw_data(name,X,Y,color,lx=False,ly=False):
    path([(X(log10(a) if lx else a),Y(log10(b) if ly else b)) for a,b in data(name)],color)

X,Y=axes(0,12.15,4.15,(0,5),(.5,2.65),range(6),[.5,1,1.5,2,2.5],'M',r'\delta_1',(1,2))
draw_data('left',X,Y,'berry')
p=data('right')
t=next(i for i,(x,y) in enumerate(p) if x>5)
a,b=p[t-1]
c,d=p[t]
path([(X(x),Y(y)) for x,y in p[:t]+[(5,b+(d-b)*(5-a)/(c-a))]],'sea')
add(r'\draw[black!85,fill=white,line width=.85pt]'+pt(X(1),Y(1.5))+' circle(2.4pt);')
note(X(.64),Y(2.33),'Lieb II','berry,anchor=west')
note(X(1.56),Y(1.44),'Lieb I','sea,anchor=west')
finish('RAY')

def pows(a,b):
    return [(v,('1' if v==0 else '10' if v==1 else '10^{%s}'%v)) for v in range(a,b+1)]

X,Y=axes(0,5.55,4,(-2.31,2.31),(0,1.02),pows(-2,2),[0,.25,.5,.75,1],'M-1',r'\mu_*',(.5,))
for q,col,a,b in [('0.1','gold',1.50,.325),('1','night',.89,.685),('10','sea',-.97,.765)]:
    draw_data('mu'+q,X,Y,col,True)
    note(X(a),Y(b),'$Q='+q+'$',col)
X,Y=axes(7.23,5.55,4,(-3.06,2.66),(-1.83,3.02),pows(-3,2),pows(-1,3),r'\gamma','M_*-1')
draw_data('curve',X,Y,'berry',True,True)
finish('MACH')

r=4.34
add(r'\fill[sea!9](0,0)--'+pt(r,0)+'--'+pt(r,r)+'--cycle;')
add(r'\fill[gold!12]'+pt(r,r)+'--'+pt(r,0)+' arc (0:45:'+num(r)+')--cycle;')
X,Y=axes(0,r,r,(0,1),(0,1),[0,.25,.5,.75,1],[.25,.5,.75,1],'A','B',grid=False)
line(0,0,r,r,'black!50,thin')
line(r,0,r,r,'black!50,thin')
add(r'\draw[black!80,dashed,line width=.68pt]'+pt(r,0)+' arc (0:45:'+num(r)+');')
for j,(q,col) in enumerate([('0.2','gold'),('1','night'),('5','sea')]):
    draw_data('AB'+q,X,Y,col)
    z=3.91-.49*j
    line(5.23,z,5.85,z,col+',line width=1.05pt')
    note(6.09,z,'$Q='+q+'$','anchor=west,'+col)
add(r'\draw[draw=black!70,fill=white,line width=.65pt]'+pt(r,r)+' circle(2pt);')
line(5.23,2.28,5.85,2.28,'black!80,dashed,line width=.68pt')
note(6.09,2.28,'$A^2+B^2=1$','anchor=west')
for y,col,label in [(1.57,'gold!12','Finite cusp'),(1.04,'sea!9','Power divergence')]:
    add(r'\filldraw[fill='+col+',draw=black!20,very thin]'+pt(5.23,y-.12)+' rectangle '+pt(5.85,y+.12)+';')
    note(6.09,y,label,'anchor=west')
finish('TRI')

for j,(M,col,h,ticks,peak) in enumerate([
    ('1.2','berry',2.2,[-2,-1.5,-1,-.5,0],-.827838),
    ('2','night',.055,[-.05,-.04,-.03,-.02,-.01,0],-.038491),
    ('4','sea',.66,[-.6,-.4,-.2,0],.600019)]):
    X,Y=axes(j*4.92,3.55,3.92,(-2,2),(-h,0),range(-2,3),ticks,r'\xi','')
    line(X(peak),0,X(peak),Y(0),col+'!55,densely dashed,thin')
    path([(X(x),Y(y)) for x,y in sorted(data('bin'+M)+[(peak,0)])],col)
    dot(X(peak),Y(0),col)
    note(X(0),4.3,'$M='+M+'$',col)
finish('BIN')

for j,(name,col,ylabel) in enumerate([
    ('bog','berry',r'\nu_{\rm B}\ ({\rm Hz})'),
    ('lieb','sea',r'\varepsilon_{\rm I}/h\ ({\rm Hz})')]):
    sign = 1-2*j
    X,Y = axes(7.43*j,5.60,2.65,(0,2.60),((-120,0) if j else (0,120)),
               [0,.5,1,1.5,2,2.5],[a*sign for a in [0,40,80,110]],
               r'k\ (\mu{\rm m}^{-1})',ylabel,(sign*80,),False)
    p = data(name)
    k,v = max(p,key=lambda xy:sign*xy[1])
    if j:
        line(X(0),Y(-110),X(2.60),Y(-110),'gold,densely dashed,thin')
    line(X(k),Y(v),X(k),Y(0),col+'!55,densely dotted,thin')
    path([(X(a),Y(b)) for a,b in p],col)
    dot(X(k),Y(v),col)
    cuts = [(a,b) for a,b in p if abs(b-sign*80)<1.e-7]
    assert len(cuts)==2
    for a,b in cuts:
        add(r'\draw['+col+',fill=white,line width=.85pt]'+pt(X(a),Y(b))+' circle(2pt);')
finish('TURN')


if __name__ == "__main__":
    for key, tex in figures.items():
        Path(key[1:].lower()+'.tex').write_text(tex+'\n')
