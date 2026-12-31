"""Offline regression tests with no motor hardware or GUI."""
import cv2 as cv
import numpy as np
from unittest.mock import patch
from samples import street, fork, paste
from sim import Demo
from prints_reader import markers,StopPrint
from pilot import Pilot,config
from road import Road
from navigation import Location,panel,hit,parse,J,END
from start import fresh
from screen import Actions

C=config()
cv.setNumThreads(1)
N=0

def check(name,value):
    global N
    if not value:
        raise AssertionError(name)
    N+=1
    print('PASS',name)


def prepared(dest='school'):
    p=Pilot(C)
    r=Road(C).analyse(street())
    p.select(dest)
    for i in range(4):
        p.step(r,[],i*.05)
    p.toggle()
    return p


def run():
    stop=StopPrint()
    for cmd,d in [('집으로 가','home'),('학교','school'),('학교로 가 주세요','school'),
                  ('집','home'),('학교 말고 집',None),('집 가지마',None),('START',None)]:
        check('text '+cmd,parse(cmd)==d)
    check('buttons',hit(77,73)=='school' and hit(280,77)=='home' and hit(0,0) is None)
    events=Actions()
    events.press('1')
    events.press('space')
    events.press('Escape')
    check('emergency overrides queue',events.drain()==['quit'])
    p=Pilot(C)
    tr=Road(C)
    lane=tr.analyse(street())
    for i in range(4):
        p.step(lane,[],i*.05)
    p.toggle()
    check('no destination lock',not p.armed)
    p.select('school')
    check('button never starts',p.step(lane,[],.5)==(0,0))
    p.toggle()
    check('straight',p.step(lane,[],.55)==(C['base'],)*2)
    check('locked in motion',not p.select('home') and p.destination=='school')
    for d in (-1,1):
        r=tr.analyse(street(d,far=True))
        check('far corner '+str(d),r['ok'] and abs(r['error'])<.04)
    for i,d in enumerate((-1,-1,-1,1)):
        r=tr.analyse(street(d,offset=d*35))
        l,b=p.step(r,[],.65+.05*i)
        check('LLLR '+str(i+1),d*(l-b)>0 and min(l,b)>=C['inner_min'])
    check('one edge',tr.analyse(street(one=True))['ok'])
    check('contrast only',tr.analyse(street(with_lines=False))['ok'])
    p.toggle()
    check('manual pause',not p.armed and p.step(lane,[],1)==(0,0))
    check('change before T',p.select('home'))
    p.toggle()
    blank=tr.analyse(np.full_like(street(),65))
    check('lost road',p.step(blank,[],1.1)==(0,0) and not p.armed)
    check('no restart',p.step(lane,[],1.2)==(0,0))
    t=tr.analyse(fork())
    far=tr.analyse(fork(True))
    check('T geometry',t['ready'] and not far['ready'])
    p=prepared()
    check('distant opening',p.step(far,[],.3)==(C['base'],)*2)
    check('hold pending',p.step(t,[],.4)==(0,0) and p.armed)
    check('false T stops',p.step(lane,[],.5)==(0,0) and not p.armed)
    for dest,d in [('school',-1),('home',1)]:
        p=prepared(dest)
        for i in range(C['t_frames']):
            cmd=p.step(t,[],.3+.05*i)
        check(dest+' with no ID',(cmd[0]-cmd[1])*d>0)
        check(dest+' timeout',p.step(t,[],10)==(0,0) and p.blocked)
        # Synthetic opposite ID is part of the floor texture only.
        tag=paste(fork(),'tag0' if d<0 else 'tag1',[[253,311],[387,311],[418,401],[222,401]])
        found=markers(tag)
        q=tr.analyse(tag,found)
        p=prepared(dest)
        for i in range(C['t_frames']):
            cmd=p.step(q,[],.4+i*.06)
        check('ID cannot override '+dest,found and (cmd[0]-cmd[1])*d>0)
        p.toggle()
        check('turn interrupted lock '+dest,not p.armed and p.blocked)
        pilot=Pilot(C)
        pilot.select(dest)
        demo=Demo()
        camera=Road(C)
        loc=Location(C)
        loc.rate=76.
        history=[]
        with patch('sim.time.sleep'):
            for i in range(252):
                _,frame=demo.read(pilot)
                r=camera.analyse(frame,markers(frame))
                if i==4:
                    pilot.toggle()
                cmd=pilot.step(r,stop.find(frame),i*.05)
                loc.update(frame,r,pilot,cmd,i*.05)
                history.append((pilot.status,cmd,loc.pos))
        check(dest+' simulated turn',any(s.startswith('TURN') and d*(cmd[0]-cmd[1])>0 for s,cmd,_ in history))
        check(dest+' exit reacquired',pilot.passed and any(s=='EXIT FOLLOW' for s,_,_ in history))
        check(dest+' progress',0<history[80][2]<J and loc.pos==J+END)
        check(dest+' map',panel(pilot,loc).shape==(593,480,3))
        pilot.toggle()
        check(dest+' STOP lock',pilot.finished and not pilot.armed and pilot.step(lane,[],14)==(0,0))
    red=street()
    cv.fillConvexPoly(red,np.int32([[200,300],[430,180],[430,420]]),(0,0,230))
    for word in ('','GO'):
        cv.putText(red,word,(290,320),0,2,(250,250,250),6)
        check('reject red '+word,not Pilot(C).check_stop(stop.find(red)))
    for i in range(5):
        frame=paste(street(),'stop%d'%i,[[258,260],[382,260],[408,359],[232,359]])
        check('PDF STOP '+str(i),Pilot(C).check_stop(stop.find(frame)))
    try:
        fresh(0.,.5)
    except TimeoutError:
        check('stale frame',True)
    else:
        raise AssertionError('stale')
    print('TOTAL',N,'offline checks only')


if __name__=='__main__':
    run()
