from matching import *
from PIL import Image,ImageDraw
for view in ("BWD","FWD"):
    fname=f"candidates_{view}_pinhole.json"
    rec=json.loads((ROOT/fname).read_text())
    a,b=[norm(data[f"T{t}_{view}PAN_pinhole"]) for t in (1,2)]
    for group in (False,True):
        use=[]
        for i,v in enumerate(rec):
            if v["hold"]!=group or not (v["ncc"]>=.31 or v["ratio"]<=.82 and v["ncc"]>=.16):
                continue
            use.append((i,v))
        print(view,group,len(use),flush=True)
        for start in range(0,len(use),30):
            sel=use[start:start+30]
            sheet=Image.new("RGB",(6*235, ((len(sel)+5)//6)*128),"#10171d")
            dr=ImageDraw.Draw(sheet)
            for j,(idx,v) in enumerate(sel):
                x=j%6*235; y=j//6*128
                for k,img in enumerate((a,b),1):
                    p=cv2.getRectSubPix(img,(53,53),(v[f"x{k}"],v[f"y{k}"]))
                    p=Image.fromarray(p).resize((104,104),Image.Resampling.BILINEAR)
                    sheet.paste(p,(x+(k-1)*111,y))
                    x0=x+(k-1)*111+52; y0=y+52
                    for x1,y1,x2,y2 in [(x0-8,y0,x0-3,y0),(x0+3,y0,x0+8,y0),(x0,y0-8,x0,y0-3),(x0,y0+3,x0,y0+8)]:
                        dr.line((x1,y1,x2,y2),fill="#5deedb",width=1)
                dr.text((x+3,y+105),f'{idx}   block {v["block"]}',fill="white")
            sheet.save(ROOT/f"review_{view}_{int(group)}_{start//30}.png")
