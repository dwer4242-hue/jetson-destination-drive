"""Live schematic only. Mapping estimates never control the robot."""
from pathlib import Path
import math
import re
import numpy as np
import cv2 as cv
from pilot import SIDES

FONT = dict(np.load(str(Path(__file__).with_name("labels.npz"))))
AA = cv.LINE_AA
BLUE = (224,106,34)
MUTE = (125,110,90)
DARK = (61,42,24)
WHITE = (255,255,255)
RED = (62,54,212)
ROUTE = (38,195,255)
BUTTONS = {'school':(18,54,231,112),'home':(248,54,461,112)}


def parse(text):
    msg = re.sub(r'[?!.~\s]','',text.strip().lower())
    for key,name in [('school','학교'),('home','집')]:
        if msg==key or re.fullmatch(name+r'(?:으로|로|에|까지)?(?:가|가기|가자|가줘|가주세요|갑시다|출발|설정|선택|보내줘)?',msg):
            return key
    return None


def hit(x,y):
    for k,(l,t,r,b) in BUTTONS.items():
        if l<=x<=r and t<=y<=b:
            return k
    if 389<=x<=463:
        if 138<=y<=230:
            return 'school'
        if 420<=y<=509:
            return 'home'
    return None


def label(img,name,x,y,color=DARK):
    a = FONT[name][:,:,None].astype(np.float32)/255
    h,w = a.shape[:2]
    x,y = x-w//2,y-h//2
    dst = img[y:y+h,x:x+w]
    dst[:] = dst*(1-a)+a*np.float32(color)


def text(img,msg,x,y,color=DARK,size=.48,bold=1):
    cv.putText(img,msg,(x,y),cv.FONT_HERSHEY_SIMPLEX,size,color,bold,AA)


def path():
    points=[(217,188)]
    turns=[]
    for x,y,a,b in [(94,224,-90,-180),(94,421,180,90),(164,421,90,0),(236,350,180,270)]:
        for deg in np.linspace(a,b,39):
            rad = np.deg2rad(deg)
            points.append((x+36*np.cos(rad),y+36*np.sin(rad)))
        turns.append(len(points)-20)
    points.append((355,314))
    p=np.asarray(points)
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    q=np.arange(0,d[-1]+1,1)
    coords=np.column_stack([np.interp(q,d,v) for v in p.T])
    return np.rint(coords).astype(np.int32),d[turns]


BASE,BENDS=path()
J=len(BASE)-1
END=134


def line(dest):
    sign=-1 if dest=='school' else 1
    return np.vstack((BASE,[(355,314+sign*i) for i in range(1,END+1)])).astype(np.int32)


class Location:
    def __init__(self,c):
        self.rate=c['map_rate']
        self.pos=0.
        self.stamp=None
        self.prev=None
        self.bend=0
        self.streak=0
        self.motion=False
        self.gap=0.
        self.lastdir=0
        self.turning=False

    def update(self,img,r,p,cmd,stamp):
        # Use image motion as a gate for command dead reckoning. This is a
        # track-constrained illustration, not measured physical odometry.
        tiny=cv.cvtColor(cv.resize(img,(160,120),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
        small=cv.GaussianBlur(tiny[49:],(5,5),0)
        dt=0. if self.stamp is None else min(.2,max(0.,stamp-self.stamp))
        self.motion=False
        if self.prev is not None:
            diff=cv.absdiff(small,self.prev)
            self.motion=bool((diff>8).mean()>.012)
        self.prev,self.stamp=small,stamp
        if p.finished and p.passed:
            self.pos=J+END
        if not p.armed:
            self.streak=0
            return
        if p.turn or p.passed:
            self.bend=4
            self.turning=bool(p.turn)
            self.pos=max(self.pos,J+(22 if p.passed else 0))
        elif p.t_count:
            self.pos=J
        if not self.motion or not min(cmd):
            return
        distance=dt*self.rate*(sum(cmd)/80.)
        if p.passed:
            self.pos=min(J+END-9,self.pos+distance)
        elif p.turn:
            self.pos=min(J+19,self.pos+distance)
        elif not p.t_count:
            self.pos=min(J-1,self.pos+distance)
            e=r['error']
            direction=1 if e>.10 else -1 if e<-.10 else 0
            if not direction:
                self.gap+=dt
                if self.gap>.12:
                    self.lastdir=0
            else:
                self.gap=0.
            want=(-1,-1,-1,1)
            if self.bend<4 and direction==want[self.bend] and direction!=self.lastdir and not r['junction']:
                self.streak+=1
                if self.streak>=3:
                    self.pos=min(J-1,max(self.pos,BENDS[self.bend]))
                    self.bend+=1
                    self.streak=0
                    self.lastdir=direction
            else:
                self.streak=0


def panel(p,loc):
    dest=p.destination
    out=np.full((593,480,3),(250,248,245),np.uint8)
    label(out,'header',78,27)
    text(out,'LIVE MAP    /    03',305,33,MUTE,.48)
    for k,(l,t,r,b) in BUTTONS.items():
        chosen=dest==k
        fg=WHITE if chosen else DARK
        cv.rectangle(out,(l,t),(r,b),BLUE if chosen else WHITE,-1)
        cv.rectangle(out,(l,t),(r,b),BLUE if chosen else (218,209,196),2,AA)
        text(out,'1' if k=='school' else '2',l+13,90,fg,.56,2)
        label(out,k,l+73,82,fg)
        label(out,SIDES[k],l+153,82,fg if chosen else MUTE)
    for pts in [BASE,np.int32([[355,180],[355,448]])]:
        cv.polylines(out,[pts],False,(84,68,51),38,AA)
        cv.polylines(out,[pts],False,(56,40,29),34,AA)
        cv.polylines(out,[pts],False,(139,127,109),2,AA)
    pts=line(dest)
    if dest:
        cv.polylines(out,[pts],False,ROUTE,3,AA)
    idx=int(np.clip(loc.pos,0,len(pts)-1))
    if idx>0:
        cv.polylines(out,[pts[:idx+1]],False,(255,176,57),7,AA)
    for n,(x,y) in enumerate([(31,154),(31,488),(220,487),(180,282)]):
        cv.circle(out,(x,y),12,(232,225,218),-1,AA)
        text(out,str(n+1),x-5,y+5,MUTE,.44)
    label(out,'start',216,148,MUTE)
    for k,y in [('school',180),('home',448)]:
        x=420
        cv.rectangle(out,(x-21,y-6),(x+21,y+17),(235,221,204),-1)
        cv.rectangle(out,(x-21,y-6),(x+21,y+17),DARK,1,AA)
        cv.fillConvexPoly(out,np.int32([[x-26,y-6],[x,y-24],[x+26,y-6]]),BLUE if k=='school' else RED,AA)
        cv.rectangle(out,(x-5,y+3),(x+5,y+17),DARK,-1)
        for dx in (-14,14):
            cv.rectangle(out,(x+dx-3,y),(x+dx+3,y+7),WHITE,-1)
        label(out,k,x,y+36,BLUE if k==dest else MUTE)
        cv.fillConvexPoly(out,np.int32([[342,y-9],[368,y-9],[355,y+13]]),RED,AA)
        text(out,'STOP',344,y-1,WHITE,.26,1)
    center=pts[idx]
    delta=pts[min(idx+10,len(pts)-1)]-pts[max(0,idx-10)]
    direction=delta/np.linalg.norm(delta)
    normal=np.array([-direction[1],direction[0]])
    arr=np.int32([center+direction*15,center-direction*11+normal*10,center-direction*11-normal*10])
    cv.fillConvexPoly(out,arr,RED,AA)
    cv.polylines(out,[arr],True,WHITE,2,AA)
    cv.line(out,(18,519),(461,519),(216,210,200),1)
    label(out,'est',90,554,MUTE)
    state=('done' if p.passed else 'early') if p.finished else ('closed' if p.blocked else
           'confirm' if p.t_count else 'moving' if p.armed else 'hold')
    label(out,state,327,554,RED if state in ('early','closed','confirm') else DARK)
    return out

