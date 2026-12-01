import csv
from PIL import Image,ImageDraw
from matching import *
rows=list(csv.DictReader((ROOT/"stable_tiepoints.csv").open()))
for view in ("FWD","BWD"):
    a,b=[norm(data[f"T{t}_{view}PAN_pinhole"]) for t in (1,2)]
    for group in ("fit","holdout"):
        points=[v for v in rows if v["view"]==view and v["split"]==group]
        canvas=Image.new("RGB",(5*280,((len(points)+4)//5)*152),"#10171d")
        dr=ImageDraw.Draw(canvas)
        for j,v in enumerate(points):
            x=j%5*280; y=j//5*152
            for k,im in enumerate((a,b),1):
                p=cv2.getRectSubPix(im,(115,115),(float(v[f"x{k}"]),float(v[f"y{k}"])))
                canvas.paste(Image.fromarray(p).resize((133,133)),(x+(k-1)*139,y))
                x0=x+(k-1)*139+66; y0=y+66
                dr.ellipse((x0-5,y0-5,x0+5,y0+5),outline="#5deedb",width=2)
            dr.text((x+4,y+134),f'{v["id"]}   block {v["block"]}',fill="white")
        canvas.save(ROOT/f"topology_{view}_{group}.png")
