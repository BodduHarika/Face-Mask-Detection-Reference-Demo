"""Reproducible portfolio demo; all sample data are synthetic."""
from pathlib import Path
import numpy as np
import pandas as pd
from common import save
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(42)
TITLE='Face Mask Detection Using Raspberry Pi'

from PIL import Image,ImageDraw
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
n=320; X=[];y=[];imgs=[]
for i in range(n):
    label=i%2
    im=Image.new('L',(32,32),25);d=ImageDraw.Draw(im)
    dx=int(rng.integers(-3,4));dy=int(rng.integers(-2,3))
    d.ellipse((5+dx,3+dy,27+dx,30+dy),fill=180)
    d.ellipse((10+dx,10+dy,12+dx,12+dy),fill=20);d.ellipse((20+dx,10+dy,22+dx,12+dy),fill=20)
    if label:d.rectangle((7+dx,17+dy,25+dx,24+dy),fill=int(rng.integers(75,130)))
    else:d.arc((12+dx,17+dy,21+dx,24+dy),0,180,fill=20,width=2)
    a=np.clip(np.array(im).astype(float)+rng.normal(0,9,(32,32)),0,255).astype('uint8')
    X.append(a.flatten()/255);y.append(label);imgs.append(Image.fromarray(a))
ids=np.arange(n);tr,te=train_test_split(ids,test_size=.25,stratify=y,random_state=42)
X=np.array(X);y=np.array(y);clf=LogisticRegression(max_iter=500).fit(X[tr],y[tr]);pred=clf.predict(X[te])
df=pd.DataFrame({'image_id':te,'actual':y[te],'predicted':pred,'confidence':clf.predict_proba(X[te]).max(1).round(3)})
df['correct']=(df.actual==df.predicted).astype(int)
(ROOT/'outputs').mkdir(exist_ok=True);grid=Image.new('L',(32*8,32*4))
for j,i in enumerate(te[:32]):grid.paste(imgs[i],((j%8)*32,(j//8)*32))
grid.resize((768,384)).save(ROOT/'outputs'/'synthetic_image_grid.png')
save(ROOT,TITLE,'Synthetic icon patterns only • not a real face dataset or Raspberry Pi deployment',df,{'Generated images':n,'Test images':len(te),'Toy accuracy':f'{accuracy_score(y[te],pred):.1%}','Classes':2},[('Actual classes',df.actual.map({0:'No mask icon',1:'Mask icon'}).value_counts(),'bar','Test images'),('Mean confidence by class',df.groupby('actual').confidence.mean(),'bar','Probability')],['SELECT actual,predicted,COUNT(*) AS images FROM records GROUP BY actual,predicted'],['Test Images = COUNTROWS(records)','Toy Accuracy = AVERAGE(records[correct])'])

