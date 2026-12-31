"""Render the editable manuscripts using ReportLab. Analysis packages do not require this."""
from pathlib import Path
import re, html
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import letter
from PIL import Image as PImage
p=Path(__file__).resolve().parent
fonts=Path('/usr/share/fonts/truetype/dejavu')
for n,f in [('Body','DejaVuSerif.ttf'),('BodyBold','DejaVuSerif-Bold.ttf'),('BodyItalic','DejaVuSerif-Italic.ttf'),('Head','DejaVuSans.ttf'),('HeadBold','DejaVuSans-Bold.ttf')]:pdfmetrics.registerFont(TTFont(n,str(fonts/f)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold',italic='BodyItalic',boldItalic='BodyBold')
ink=colors.HexColor('#172b3c'); gray=colors.HexColor('#52626b'); teal=colors.HexColor('#19576b')
styles={
 'h1':ParagraphStyle('h1',fontName='HeadBold',fontSize=24,leading=29,textColor=ink,spaceAfter=8),
 'h2':ParagraphStyle('h2',fontName='HeadBold',fontSize=15,leading=18,textColor=teal,spaceBefore=9,spaceAfter=7),
 'h3':ParagraphStyle('h3',fontName='HeadBold',fontSize=11,leading=14,textColor=teal,spaceBefore=7,spaceAfter=4),
 'body':ParagraphStyle('body',fontName='Body',fontSize=9.6,leading=13.4,textColor=ink,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='BodyItalic',fontSize=8.5,leading=11,textColor=gray,spaceAfter=5),
 'cell':ParagraphStyle('cell',fontName='Head',fontSize=8.2,leading=10.8,textColor=ink),
 'thead':ParagraphStyle('thead',fontName='HeadBold',fontSize=8.2,leading=10.8,textColor=colors.white)
}
def inline(s):
 s=html.escape(s)
 s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
 s=re.sub(r'(?<!\*)\*(.*?)\*(?!\*)',r'<i>\1</i>',s) if not 'O*NET' in s else s
 # break long URLs without modifying visible text
 return s
def render(source):
 story=[]; lines=source.read_text().splitlines();i=0
 while i<len(lines):
  line=lines[i].strip();i+=1
  if not line:continue
  if line=='<!-- PAGE -->':story.append(PageBreak());continue
  if line.startswith('|'):
   table=[line]
   while i<len(lines) and lines[i].startswith('|'):table.append(lines[i]);i+=1
   r=[[x.strip() for x in row.strip('|').split('|')] for row in table if not re.match(r'^\|[\s:|\-]+\|$',row)]
   n=len(r[0]); width=492
   widths=([width*.64,width*.36] if n==2 else [width*.47,width*.22,width*.31] if n==3 else [width*.20,width*.19,width*.43,width*.18])
   if r[0][0]=='Measure':widths=[width*.30,width*.70]
   tt=Table([[Paragraph(inline(v),styles['thead' if j==0 else 'cell']) for v in row] for j,row in enumerate(r)],colWidths=widths,repeatRows=1)
   tt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),teal),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#eff4f5')]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#9aaab1'))]))
   story.extend([tt,Spacer(1,7)]);continue
  if line.startswith('!['):
   f=p/re.search(r'\((.*?)\)',line).group(1)
   with PImage.open(f) as im:iw,ih=im.size
   h=min(161,492*ih/iw);w=h*iw/ih
   story.append(Image(str(f),width=w,height=h));story.append(Spacer(1,4));continue
  if line.startswith('# '):style='h1';line=line[2:]
  elif line.startswith('## '):style='h2';line=line[3:]
  elif line.startswith('### '):style='h3';line=line[4:]
  elif line.startswith('*') and not line.startswith('**') and line.endswith('*'):style='small';line=line[1:-1]
  else:style='body'
  story.append(Paragraph(inline(line),styles[style]))
 def footer(canvas,doc):
  canvas.saveState();canvas.setStrokeColor(colors.HexColor('#a6b2b8'));canvas.line(60,40,552,40)
  canvas.setFont('Head',8);canvas.setFillColor(gray);canvas.drawString(60,27,'WORKBANK   /   TASK ENJOYMENT AND AUTOMATION PREFERENCES');canvas.drawRightString(552,27,str(doc.page));canvas.restoreState()
 doc=SimpleDocTemplate(str(source.with_suffix('.pdf')),pagesize=letter,rightMargin=60,leftMargin=60,topMargin=38,bottomMargin=50,title='Task Enjoyment and AI Automation Preferences',author='')
 doc.build(story,onFirstPage=footer,onLaterPages=footer)
render(p/'5-research-report.md')
