"""Assemble existing scientific diagnostic panels into fixed review sheets."""
import sys
from PIL import Image
from scripts.search.search_compact import OUT
from scripts.search.expand_compact import read
from scripts.common.pulse_search import write_csv

round_number=int(sys.argv[1])
known={r['source_id'] for r in read(OUT/'periodic_vetting.csv')}
rows=[r for r in read(OUT/'periodic_review.csv') if r['source_id'] not in known]
for index,row in enumerate(rows):row['review_index']=index
write_csv(OUT/f'periodic_sheet_round{round_number}.csv',rows)
for start in range(0,len(rows),4):
    panels=[]
    for row in rows[start:start+4]:
        im=Image.open(OUT/row['plot']).convert('RGB');w,h=im.size
        panel=Image.new('RGB',(w,h//2+35),'white')
        panel.paste(im.crop((0,0,w,32)),(0,0))
        panel.paste(im.crop((0,32,w//3,h//2)),(0,35))
        panel.paste(im.crop((2*w//3,32,w,h//2)),(w//3,35))
        panel.paste(im.crop((0,h//2,w//3,h)),(2*w//3,35))
        panels.append(panel)
    sheet=Image.new('RGB',(w,sum(p.height for p in panels)),'white');y=0
    for panel in panels:sheet.paste(panel,(0,y));y+=panel.height
    sheet.save(OUT/'plots'/f'periodic_sheet_round{round_number}_{start//4+1:03d}.png')
print('Periodic sheets:',len(rows),'targets;', (len(rows)+3)//4,'sheets')
