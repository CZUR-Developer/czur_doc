"""Self-contained static inspection page and compact process contact sheet."""
import html
from pathlib import Path
from PIL import Image,ImageDraw


def save_gallery(folder, result):
    files=[('detection.jpg','Stage0: detected corners on original'),
           ('source_grid.jpg','Stage1 UV mapped to full original'),
           ('dewarp.jpg','Dewarp; fill: '+result['border']),
           ('shadow_source512.png','Stage1 shadow in crop coordinates'),
           ('shadow512.png','Shadow after UV remap'),
           ('deshadow.jpg','D = filled dewarp / shadow'),
           ('finger_source512.png','Stage1 finger probability'),
           ('mask.png','Stage2 repair mask: optional finger + external'),
           ('final.jpg','Final: '+('Stage2 bypassed' if result['stage2_skipped'] else next(iter(result['filters']))))]
    width,height=480,360
    canvas=Image.new('RGB',(width*3,(height+35)*3),'#edf1f5');draw=ImageDraw.Draw(canvas)
    for i,(filename,title) in enumerate(files):
        x,y=(i%3)*width,(i//3)*(height+35)
        with Image.open(folder/filename) as im:
            im=im.convert('RGB');im.thumbnail((width-12,height-12))
            canvas.paste(im,(x+(width-im.width)//2,y+35+(height-im.height)//2))
        draw.text((x+6,y+8),title,fill='#182638')
    canvas.save(folder/'overview.jpg',quality=92)
    cards=[]
    for filename,title in files+[(x['file'],mode) for mode,x in result['filters'].items()]:
        cards.append(f'<figure><a href="{html.escape(filename)}"><img loading="lazy" src="{html.escape(filename)}"></a><figcaption>{html.escape(title)}</figcaption></figure>')
    classification=result['classification'];title=html.escape(classification['label'])
    (folder/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CZUR Doc Small preview</title>'
        '<style>body{font:16px system-ui;margin:24px;background:#edf1f5;color:#182638}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}figure{margin:0;background:white;padding:12px;border-radius:8px}img{width:100%;height:300px;object-fit:contain}figcaption{padding:8px}p{line-height:1.7}</style>'
        '<h1>CZUR Doc Small · Preview</h1><p>'
        f'分类：{title}；auto → {classification["auto_mode"]}；实际滤镜：{", ".join(result["filters"]) or "none"}；finger mask：{result["use_finger_mask"]}<br>'
        f'UV 经逆透视映回原图，允许采检测框外的真实像素。越出完整原图时的填充方式：{html.escape(result["border"])}。'
        '</p><p><a href="result.json">运行元数据</a> · <a href="classification.json">七分类概率</a> · <a href="overview.jpg">完整过程拼图</a></p><main>'+''.join(cards)+'</main></html>',encoding='utf-8')
