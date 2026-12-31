"""Black Road. Default is a camera preview with no hardware motor import."""
import argparse
from collections import deque
import csv
import datetime
import os
import signal
import threading
import time
import shutil
from pathlib import Path
import cv2 as cv
import numpy as np

from road import Road
from prints_reader import markers,StopPrint
from pilot import config,Pilot,ROOT
from wheels import Wheels,MAX_AGE

WIN = 'Black Road'


class Feed:
    def __init__(self,index):
        self.cam = cv.VideoCapture(index)
        if not self.cam.isOpened():
            self.cam.release()
            raise IOError('CAMERA OPEN FAILED')
        for prop,n in [(cv.CAP_PROP_FRAME_WIDTH,640),(cv.CAP_PROP_FRAME_HEIGHT,480),
                       (cv.CAP_PROP_FPS,30),(cv.CAP_PROP_BUFFERSIZE,1)]:
            self.cam.set(prop,n)
        self.current = self.failure = None
        self.end = threading.Event()
        self.task = threading.Thread(target=self.run,daemon=True)
        self.task.start()

    def run(self):
        try:
            while not self.end.is_set():
                ok,img = self.cam.read()
                if not ok or img is None or not img.size:
                    raise IOError('CAMERA READ FAILED')
                self.current = (time.monotonic(),img)
        except BaseException as e:
            self.failure = str(e)
        finally:
            self.cam.release()

    def get(self,last):
        start = time.monotonic()
        while True:
            if self.failure:
                raise IOError(self.failure)
            pair = self.current
            if pair and pair[0]!=last:
                return pair
            if time.monotonic()-start>(4 if last is None else MAX_AGE):
                raise TimeoutError('CAMERA STALE')
            time.sleep(.002)

    def close(self):
        self.end.set()
        self.task.join(1.2)


def fresh(stamp,now):
    if not 0<=now-stamp<MAX_AGE:
        raise TimeoutError('CAMERA OR VISION STALE')


def paint(img,r,tags,signs,lines):
    view = img.copy()
    for y,l,right,m in r['rows']:
        cv.line(view,(2*l,2*y),(2*right,2*y),(190,110,0),1)
        cv.circle(view,(int(m*2),2*y),4,(255,30,255),-1)
    cv.line(view,(2*r['axis'],300),(2*r['axis'],479),(250,240,0),1)
    for i,p,m in tags:
        cv.polylines(view,[p],True,(0,255,0),3)
        cv.putText(view,str(i),(int(m[0])-24,max(23,p[:,1].min().item()-4)),0,.78,(0,255,0),2)
    for score,(x,y,w,h) in signs:
        cv.rectangle(view,(x,y),(x+w,y+h),(0,0,255),2)
        cv.putText(view,'STOP? %.2f'%score,(x,max(20,y-4)),0,.58,(0,0,255),2)
    panel = np.zeros((113,640,3),np.uint8)
    for j,s in enumerate(lines):
        cv.putText(panel,s,(6,19+21*j),0,.49,(60,215,255) if j==1 else (240,240,240),1,cv.LINE_AA)
    return np.vstack((panel,view))


class Log:
    def __init__(self):
        self.path = ROOT/'logs'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.path.mkdir(parents=True)
        shutil.copyfile(ROOT/'config.json',self.path/'config.json')
        self.file = (self.path/'run.csv').open('w',newline='',encoding='utf-8')
        self.csv = csv.writer(self.file)
        self.csv.writerow('frame seconds state road T ready band front edge IDs dest map_px score error left right gap_px age_ms'.split())
        self.history = deque(maxlen=18)
        self.last = 0
        print('LOG',self.path,flush=True)

    def event(self,n,view,mask):
        prefix = str(self.path/('%06d_'%n))
        cv.imwrite(prefix+'display.jpg',view)
        cv.imwrite(prefix+'mask.png',mask)
        for num,frame in self.history:
            cv.imwrite(prefix+('%06d.jpg'%num),frame)
        self.file.flush()

    def close(self):
        self.file.close()


def bench(cfg):
    print('바퀴가 모두 바닥에서 떨어지도록 차체를 고정하세요. 바퀴를 손으로 잡지 마세요.')
    if input('준비 후 LIFT 입력, 그 외 종료 > ').strip()!='LIFT':
        return
    link = Wheels()
    try:
        low,high,base = cfg['inner_min'],cfg['max_speed'],cfg['base']
        for label,cmd in [('전진',(base,base)),('왼쪽 느리게',(low,high)),('오른쪽 느리게',(high,low))]:
            if input('%s D/B %s 시험은 y + Enter, 나머지는 종료 > '%(label,cmd)).strip()!='y':
                break
            until = time.monotonic()+.46
            while time.monotonic()<until:
                link.write(cmd,time.monotonic())
                time.sleep(.045)
            link.write((0,0),time.monotonic())
    finally:
        link.close()


from navigation import Location
from screen import App,Simple,NAMES


def run(args,c):
    pilot=Pilot(c)
    track=Road(c)
    stop=StopPrint()
    loc=Location(c)
    if args.demo:
        loc.rate=76.
    feed=wheels=log=ui=None
    mode='실차 모드   |   MOTOR ENABLED' if args.drive else ('모의 주행   |   NO MOTORS' if args.demo else '카메라 미리보기   |   NO MOTORS')
    mode_en='DRIVE' if args.drive else 'DEMO / NO MOTORS' if args.demo else 'PREVIEW / NO MOTORS'
    stamp=None
    n=0
    last_control=-10.
    last_state=None
    old_print=-10.
    try:
        if args.simple:
            ui=Simple(mode)
        else:
            try:
                ui=App(mode)
            except ImportError:
                print('Tk unavailable. Using OpenCV buttons.')
                ui=Simple(mode)
        if args.demo:
            from sim import Demo
            feed=Demo()
        else:
            feed=Feed(c['camera_index'])
        if args.drive:
            wheels=Wheels()
        if not args.no_log:
            log=Log()
        start=time.monotonic()
        print(mode,'| Click school/home, then START. Esc/Q quits.',flush=True)
        manual=False
        while True:
            stamp,raw=feed.read(pilot) if args.demo else feed.get(stamp)
            fresh(stamp,time.monotonic())
            frame=cv.resize(raw,(640,480),interpolation=cv.INTER_AREA)
            # Optional paper masking only. Neither ID can change the selected route.
            tags=markers(frame)
            signs=stop.find(frame)
            road=track.analyse(frame,tags)
            prior=pilot.armed
            cmd=pilot.step(road,signs,stamp)
            now=time.monotonic()
            if feed.failure:
                raise IOError(feed.failure)
            fresh(stamp,now)
            if wheels:
                wheels.write(cmd,stamp)
            loc.update(frame,road,pilot,cmd,stamp)
            age=(now-stamp)*1000
            ids=','.join(str(tag[0]) for tag in tags) or '-'
            score=signs[0][0] if signs else 0.
            lines=[mode_en+'   |   SPACE pause   P save   Q quit',
                   pilot.status+'   '+('AUTO' if pilot.armed else 'HOLD'),
                   '%s   D %d  B %d  age %.0fms'%(road['why'],*cmd,age),
                   'DEST %s   map %.0f   STOP %.2f'%(pilot.destination,loc.pos,score),
                   'T %d  ready %d  band %.2f  front %.2f'%(road['junction'],road['ready'],road['band'],road['front'])]
            view=paint(frame,road,tags,signs,lines)
            if last_state!=pilot.status or now-old_print>.8:
                print(' | '.join(lines[1:]),flush=True)
                last_state,old_print=pilot.status,now
            n+=1
            if log:
                log.csv.writerow([n,round(stamp-start,3),pilot.status,road['why'],road['junction'],
                                  road['ready'],round(road['band'],3),round(road['front'],3),road['edge'],
                                  ids,pilot.destination,round(loc.pos,1),round(score,3),round(road['error'],3),
                                  *cmd,road['clearance'],round(age,2)])
                if stamp-log.last>.105 or (prior and not pilot.armed) or manual:
                    log.history.append((n,frame))
                    log.last=stamp
                if n%10==0:
                    log.file.flush()
                if (prior and not pilot.armed) or manual:
                    log.event(n,view,road['mask'])
                    manual=False
            actions=ui.show(pilot,loc,view,road,cmd,age)
            if 'quit' in actions:
                break
            for action in actions:
                if action in ('school','home'):
                    ok=pilot.select(action)
                    ui.notify(NAMES[action]+' 선택 완료' if ok else '지금은 목적지를 바꿀 수 없어요.')
                elif action in ('toggle','save'):
                    tick=time.monotonic()
                    if action=='save':
                        pilot.halt('MANUAL SAVE')
                    elif pilot.armed or tick-last_control>.7:
                        pilot.toggle()
                    last_control=tick
                    if not pilot.armed:
                        if wheels:
                            wheels.write((0,0),stamp)
                        manual=True
    except BaseException as error:
        if wheels:
            wheels.close()
            wheels=None
        print('HALT',repr(error),flush=True)
        if log:
            log.csv.writerow(['HALT',repr(error)])
            if log.history:
                log.event(n,view,road['mask'])
        raise
    finally:
        if wheels:
            wheels.close()
        if log:
            log.close()
        if feed:
            feed.close()
        if ui:
            ui.close()


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    for name in ('drive','bench','check','demo'):
        group.add_argument('--'+name,action='store_true')
    p.add_argument('--simple',action='store_true')
    p.add_argument('--no-log',action='store_true')
    args=p.parse_args()
    def interrupt(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    c=config()
    cv.setNumThreads(1)
    if args.check:
        StopPrint()
        print('Config + map + prints OK. OpenCV',cv.__version__,'(no camera/motor test)')
    elif args.bench:
        bench(c)
    else:
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            raise RuntimeError('Jetson 원격 데스크톱 창 안의 터미널에서 실행하세요.')
        run(args,c)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('종료 요청')

