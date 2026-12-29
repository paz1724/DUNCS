"""Rendered slides as one contact sheet.

Run: python deck/tools/contact_sheet.py <folder of render_slides.py> <out.png> <columns> <width of one slide> <n,n,...> <deck file stem>
"""
import sys
from PIL import Image
P=sys.argv[6]
d,out,cols,w=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); ns=sys.argv[5].split(',')
ims=[Image.open(f"{d}/{P}_{int(n):03d}.png").convert('RGB') for n in ns]
h=w*720//1280
S=Image.new('RGB',(cols*w,((len(ims)+cols-1)//cols)*h),'white')
for i,m in enumerate(ims): S.paste(m.resize((w-6,h-6),Image.LANCZOS),((i%cols)*w,(i//cols)*h))
S.save(out)
