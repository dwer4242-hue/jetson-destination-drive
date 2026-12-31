"""Tk when available, OpenCV-only fallback with mouse and keyboard."""
import time
import cv2 as cv
import numpy as np
from navigation import parse,hit,panel,text

NAMES={'school':'학교 · 좌회전','home':'집 · 우회전',None:'미선택'}
KEYS={'Escape':'quit','q':'quit','Q':'quit','space':'toggle','1':'school','2':'home',
      'p':'save','P':'save','m':'mask','M':'mask'}


class Actions:
    def __init__(self):
        self.events=[]
        self.mask=False
        self.last_press=-10
        self.last_notice=''
        self.last_time=-10
        self.last_status=None

    def action(self,name):
        if name=='quit':
            self.events=['quit']
        elif name and 'quit' not in self.events:
            if name=='mask':
                self.mask=not self.mask
            elif name=='save':
                self.events=['save']
            elif 'save' not in self.events:
                self.events.append(name)

    def press(self,name):
        self.action(KEYS.get(name))

    def drain(self):
        events,self.events=self.events,[]
        return events

    def notify(self,msg):
        self.last_notice=msg
        self.last_time=time.monotonic()
        print(msg,flush=True)


class App(Actions):
    def __init__(self,mode):
        super().__init__()
        import tkinter as tk
        self.tk=tk
        win=self.win=tk.Tk()
        win.title('자율주행 3    |    목적지 설정    ·    '+mode)
        win.resizable(False,False)
        win.configure(bg='#ffffff')
        win.protocol('WM_DELETE_WINDOW',lambda:self.action('quit'))
        self.map=tk.Label(win,bd=0,highlightthickness=0)
        self.map.place(x=0,y=0,width=480,height=593)
        self.map.bind('<Button-1>',lambda e:self.action(hit(e.x,e.y)))
        win.geometry('896x593')
        self.mode=mode
        def title(x,y,width,height,txt,sz=11,color='#12243a',bg='white',bold=False):
            w=tk.Label(win,text=txt,anchor='w',font=('Sans',sz,'bold' if bold else 'normal'),
                       fg=color,bg=bg)
            w.place(x=x,y=y,width=width,height=height)
            return w
        title(500,9,375,28,mode,12,'#bd2439' if '실차' in mode else '#1452af',bold=True)
        self.preview=tk.Label(win,bd=0,bg='#152135')
        self.preview.place(x=500,y=44,width=376,height=244)
        self.state=title(500,296,383,26,'',11,bold=True)
        self.numbers=title(500,322,383,24,'',10,'#425471')
        self.info=title(500,352,383,27,'목적지를 클릭하거나 입력하세요.',10,'#19539d')
        self.entry=tk.Entry(win,font=('Sans',12),bd=1)
        self.entry.place(x=500,y=388,width=291,height=37)
        self.entry.bind('<Return>',self.submit)
        def button(x,y,width,h,string,cmd,bg,fg='white'):
            w=tk.Button(win,command=cmd,text=string,font=('Sans',11,'bold'),bd=0,
                        bg=bg,fg=fg,activebackground='#cfdeee',takefocus=0)
            w.place(x=x,y=y,width=width,height=h)
            return w
        button(796,388,80,37,'설정',self.submit,'#40516b')
        self.route=title(500,432,273,34,'',11,bold=True)
        button(782,434,94,31,'도로 보기',lambda:self.action('mask'),'#e6ecf4','#243954')
        self.go=button(500,479,180,58,'출발  START',lambda:self.action('toggle'),'#2267db')
        button(689,479,187,58,'긴급 정지  Esc',lambda:self.action('quit'),'#cb303c')
        title(500,548,390,31,'Space 시작·정지    P 기록    Q 또는 Esc 종료',10,'#657389')
        win.bind('<KeyPress>',self.key)
        win.focus_set()
        self.next_draw=0.
        self.in_motion=False

    def key(self,event):
        if event.keysym=='Escape' or event.widget!=self.entry or self.in_motion:
            self.press(event.keysym)

    def submit(self,event=None):
        dest=parse(self.entry.get())
        if dest:
            self.action(dest)
            self.entry.delete(0,'end')
        else:
            self.notify('학교 또는 집 한 곳만 입력하세요.')
        self.win.focus_set()
        return 'break'

    def photo(self,w,bgr):
        h,width=bgr.shape[:2]
        ppm=('P6\n%d %d\n255\n'%(width,h)).encode()+cv.cvtColor(bgr,cv.COLOR_BGR2RGB).tobytes()
        pic=self.tk.PhotoImage(data=ppm,format='ppm')
        w.configure(image=pic)
        w.image=pic

    def show(self,p,loc,view,road,cmd,age):
        self.in_motion=p.armed
        self.win.update()
        if 'quit' in self.events:
            return self.drain()
        now=time.monotonic()
        if now>=self.next_draw or p.status!=self.last_status:
            self.next_draw=now+.09
            self.last_status=p.status
            self.photo(self.map,panel(p,loc))
            img=cv.cvtColor(road['mask'],cv.COLOR_GRAY2BGR) if self.mask else view[113:]
            self.photo(self.preview,cv.resize(img,(326,244),interpolation=cv.INTER_AREA))
            self.state.configure(text=p.status)
            self.numbers.configure(text='D %d   B %d    |    T %d    |    %.0f ms    |    %s'%(
                *cmd,road['ready'],age,road['why']))
            msg='예시 입력   학교로 가  /  집으로 가'
            if p.armed:
                msg='주행 중 · 정지 후에만 목적지를 바꿀 수 있어요.'
            if p.t_count:
                msg='갈림길 확인 중 · 확인 후 자동 회전합니다.'
            if p.finished:
                msg='STOP 확인 · 재출발 잠금'
            if now-self.last_time<2 and not p.finished and not p.t_count:
                msg=self.last_notice
            self.info.configure(text=msg)
            place=('도착 추정' if p.finished and p.passed else '분기 후' if p.passed else
                   '갈림길' if p.turn or p.t_count or road['junction'] else
                   '출발' if loc.pos<4 else '직선' if not loc.bend else '%d번 코너 부근'%loc.bend)
            self.route.configure(text=NAMES[p.destination]+'   /   '+place)
            self.go.configure(text='일시정지' if p.armed else '출발  START',
                              state='disabled' if p.finished or p.blocked else 'normal')
            if p.armed:
                self.win.focus_set()
        return self.drain()

    def close(self):
        self.win.destroy()


class Simple(Actions):
    def __init__(self,mode):
        super().__init__()
        self.name='Destination Drive'
        cv.namedWindow(self.name,cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(self.name,self.mouse)
        self.last=None

    def mouse(self,event,x,y,flags,param):
        if event==cv.EVENT_LBUTTONDOWN:
            if x<480:
                self.action(hit(x,y))
            elif y>=532:
                self.action('toggle' if x<690 else 'quit')

    def show(self,p,loc,view,road,cmd,age):
        a=np.zeros((593,420,3),np.uint8)
        a[:113]=cv.resize(view[:113],(420,113))
        img=cv.cvtColor(road['mask'],cv.COLOR_GRAY2BGR) if self.mask else view[113:]
        a[114:429]=cv.resize(img,(420,315))
        text(a,'DEST   '+(p.destination or 'SELECT 1 / 2').upper(),12,465,(255,220,130),.62,2)
        text(a,'Space run/pause    M mask    P save',12,504,(225,224,222))
        a[533:,:209]=(209,96,30)
        a[533:,211:]=(47,53,200)
        text(a,'PAUSE' if p.armed else 'START',55,571,(255,255,255),.72,2)
        text(a,'STOP / ESC',248,571,(255,255,255),.65,2)
        self.last=np.hstack([panel(p,loc),a])
        cv.imshow(self.name,self.last)
        key=cv.waitKey(5)&255
        if key in (27,32):
            self.action('quit' if key==27 else 'toggle')
        else:
            self.press(chr(key))
        if cv.getWindowProperty(self.name,cv.WND_PROP_VISIBLE)<1:
            self.action('quit')
        return self.drain()

    def close(self):
        cv.destroyAllWindows()

