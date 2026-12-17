"""Native-resolution camera sequences, never shuffled slides."""
from pathlib import Path
import html
from PIL import Image,ImageDraw,ImageFont

def save_gif(frames,output,skill,target,success,steps,model_label='DP'):
 if not frames:return None
 output=Path(output);outcome='SUCCESS' if success else 'FAIL'
 try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
 except OSError:font=ImageFont.load_default()
 rendered=[]
 for frame in frames:
  step,front,top,*extra=frame
  stage=extra.pop() if extra and isinstance(extra[-1],str) else None
  views=[Image.fromarray(front),Image.fromarray(top)]+[Image.fromarray(v) for v in extra]
  image=Image.new('RGB',(sum(v.width for v in views),max(v.height for v in views)+64),'white')
  x=0
  for view in views:
   image.paste(view,(x,64));x+=view.width
  draw=ImageDraw.Draw(image)
  draw.text((12,5),f'{model_label} | {skill.upper()} | {target} | {outcome} | t={step*.02:.2f}s',font=font,fill='#137547' if success else '#b22222')
  if stage:draw.text((700,5),stage[:45],font=font,fill='#20364a')
  draw.text((12,34),'Front camera',font=font,fill='black')
  draw.text((views[0].width+12,34),'Top camera',font=font,fill='black')
  if extra:draw.text((views[0].width+views[1].width+12,34),'Tray camera',font=font,fill='black')
  rendered.append(image)
 durations=[max(20,int((frames[i+1][0]-f[0])*.02*1000)) if i+1<len(frames) else 1000 for i,f in enumerate(frames)]
 path=output/f'rollout_{outcome}.gif'
 rendered[0].save(path,save_all=True,append_images=rendered[1:],duration=durations,loop=0,optimize=False)
 write_gif_index(output.parent)
 return str(path)

def write_gif_index(root):
 root=Path(root)
 links=['''<!doctype html><html><head><meta charset="utf-8"><title>Full episode recordings</title>
<style>body{font:16px system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#1c2935;background:#fff}
h1{font-size:27px}p{line-height:1.5}details{border:1px solid #d4dce3;border-radius:8px;margin:12px 0;padding:14px}
summary{font-weight:650;cursor:pointer}img{display:block;width:100%;height:auto;margin:14px 0;border:1px solid #d4dce3}
a{color:#166493;margin-right:18px}</style></head><body><h1>Full episode recordings</h1>
<p>Each GIF shows sampled simulator frames from the start through the final Pick/Place outcome. Front, Top and Tray views are shown together. Open a trial below; the MP4 link points to the same recording when its conversion completes.</p>''']
 for p in sorted(root.glob('trial_[0-9][0-9][0-9]/rollout_*.gif')):
  rel=p.relative_to(root).as_posix();label=p.parent.name+' — '+p.stem.replace('rollout_','')
  video=p.with_suffix('.mp4').relative_to(root).as_posix()
  links.append(f'<details><summary>{html.escape(label)}</summary><img loading="lazy" src="{html.escape(rel)}" alt="{html.escape(label)}"><a href="{html.escape(rel)}">Download GIF</a><a href="{html.escape(video)}">Play or download MP4</a></details>')
 links.append('</body></html>')
 (root/'GIF_INDEX.html').write_text('\n'.join(links))
 return root/'GIF_INDEX.html'
