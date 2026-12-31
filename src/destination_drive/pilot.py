"""Mission decisions. Called exactly once per new 640x480 camera frame."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIDES = {'school':'left','home':'right'}


def config():
    c = json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
    limits = {
        'camera_index':(0,20),'base':(15,50),'max_speed':(20,50),
        'inner_min':(12,45),'steer_gain':(5,90),'steer_limit':(1,35),
        'axis_x':(.32,.68),'road_value':(60,212),'near_y':(.83,.95),
        'look_y':(.55,.84),'look_mix':(0,.70),'road_cm':(0,500),
        'wheels_cm':(0,300),'margin_cm':(0,20),'t_frames':(2,5),
        'map_rate':(5,200),'junction_y':(.4,.85),
        'front_y':(.26,.72),'turn_timeout':(.6,7),'exit_frames':(2,10),
        'stop_similarity':(.4,.9),'stop_width':(.03,.4),'stop_axis_limit':(.1,.5),
        'stop_votes':(2,5)
    }
    for key,(low,high) in limits.items():
        if type(c[key]) not in (float,int) or not math.isfinite(c[key]) or not low<=c[key]<=high:
            raise ValueError('Check config.json '+key)
    for k in ('camera_index','base','inner_min','max_speed','t_frames','exit_frames','stop_votes'):
        if type(c[k])!=int:
            raise ValueError(k+' must be an integer')
    for name in ('yellow_min','yellow_max'):
        if len(c[name])!=3 or any(type(x)!=int for x in c[name]):
            raise ValueError(name)
    if not all(0<=a<b<=m for a,b,m in zip(c['yellow_min'],c['yellow_max'],(179,255,255))):
        raise ValueError('yellow HSV')
    if not c['inner_min']<c['base']<=c['max_speed'] or c['near_y']-c['look_y']<.095:
        raise ValueError('Speed range or scanline spacing')
    if bool(c['road_cm'])!=bool(c['wheels_cm']) or (c['road_cm'] and
            c['road_cm']<=c['wheels_cm']+2*c['margin_cm']):
        raise ValueError('Check both widths and margin')
    return c


class Pilot:
    def __init__(self,c):
        self.c = c
        self.armed = self.finished = self.passed = False
        self.status = 'PAUSED'
        self.good = self.stop_count = 0
        self.stop_box = None
        self.destination = None
        self.turn = None
        self.t_count = self.aligned = 0
        self.steer = 0.
        self.deadline = None
        self.blocked = False
        self.status = 'SELECT SCHOOL OR HOME'

    def select(self,choice):
        if choice not in SIDES or self.armed or self.turn or self.passed or self.blocked or self.finished or self.stop_count:
            return False
        self.destination = choice
        self.t_count = 0
        self.status = 'READY / SPACE'
        return True

    def halt(self,reason):
        if self.turn and not self.finished:
            self.blocked = True
        self.armed = False
        self.turn = None
        self.aligned = self.t_count = 0
        self.steer = 0.
        self.status = 'FINISHED STOP' if self.finished else reason
        return (0,0)

    def toggle(self):
        if self.armed:
            self.halt('PAUSED')
        elif self.finished:
            self.status = 'FINISHED STOP'
        elif self.blocked:
            self.status = 'TURN INTERRUPTED - RESTART'
        elif not self.destination:
            self.status = 'SELECT SCHOOL OR HOME'
        elif self.good<3 or self.stop_count:
            self.status = 'WAIT CLEAR ROAD'
        else:
            self.armed = True
            self.status = 'FOLLOW'

    def check_stop(self,signs):
        c = self.c
        best = None
        for score,box in signs:
            x,y,w,h = box
            if score<c['stop_similarity'] or w<640*c['stop_width']:
                continue
            if abs((x+w/2)/640-c['axis_x'])>c['stop_axis_limit']:
                continue
            # A floor sign across the T is often both high and tiny.
            if not self.passed and (y+h*.5<480*.41 and w<640*.18):
                continue
            best = box
            break
        if best is None:
            self.stop_count = 0
            self.stop_box = None
            return False
        if self.stop_box and abs(best[0]-self.stop_box[0])+abs(best[1]-self.stop_box[1])>max(best[2],55):
            self.stop_count = 0
        self.stop_box = best
        self.stop_count += 1
        if self.stop_count>=c['stop_votes']:
            self.finished = True
        return True

    def drive(self,error):
        c = self.c
        turn = max(-c['steer_limit'],min(c['steer_limit'],c['steer_gain']*error))
        if abs(turn)<1.3:
            turn = 0
        if turn*self.steer<=0:
            self.steer = 0
        self.steer = .73*turn+.27*self.steer
        # Positive correction accelerates the left wheel for a right turn.
        return tuple(int(min(c['max_speed'],max(c['inner_min'],round(c['base']+s*self.steer))))
                     for s in (1,-1))

    def step(self,r,signs,t):
        self.good = self.good+1 if r['ok'] else 0
        if self.finished:
            return self.halt('FINISHED STOP')
        if self.check_stop(signs):
            # No moving confirmation window. An isolated strong candidate
            # still leaves the car stopped until deliberate manual re-arm.
            return self.halt('STOP CHECK - MANUAL')
        if not self.armed:
            return (0,0)
        if not r['ok']:
            return self.halt('ROAD LOST / '+r['why'])
        if not self.destination:
            return self.halt('NO DESTINATION')
        if not self.passed and not self.turn:
            # Only the selected screen button can issue a turn. The map
            # never feeds back into motor commands.
            if r['ready'] and r['junction']:
                self.t_count += 1
                if self.t_count<self.c['t_frames']:
                    self.status = 'VERIFY T / AUTO TURN'
                    self.steer = 0.
                    return (0,0)
                self.turn = SIDES[self.destination]
                self.deadline = t+self.c['turn_timeout']
                self.aligned = 0
                self.steer = 0
                self.opened = False
                self.t_count = 0
            elif self.t_count:
                return self.halt('T UNCERTAIN / MANUAL')
            elif r['caution']:
                return self.halt('CHECK JUNCTION')
        if self.turn:
            if t>self.deadline:
                return self.halt('TURN TIMEOUT')
            side = self.turn
            opposite = 'right' if side=='left' else 'left'
            self.status = 'TURN '+side.upper()
            sign = 1 if self.turn=='right' else -1
            # A single disappearing T is not evidence of a completed turn.
            # Look for asymmetric pavement in the selected direction first.
            if not r['junction'] and ((r[side] and not r[opposite]) or sign*r['error']>.15):
                self.opened = True
            if not r['junction'] and r[opposite] and not r[side] and sign*r['error']<-.23:
                return self.halt('EXIT MISMATCH')
            if r['exit_ok'] and not self.opened and abs(r['error'])<.04:
                return self.halt('EXIT NOT VERIFIED')
            if self.opened and r['exit_ok']:
                self.aligned += 1
                self.status = 'ALIGN '+side.upper()
                if self.aligned>=self.c['exit_frames']:
                    self.turn = None
                    self.passed = True
                    self.status = 'EXIT FOLLOW'
                return self.drive(r['error'])
            self.aligned = 0
            if not r['junction'] and not r[side] and sign*r['error']<.04:
                return self.halt('EXIT NOT VISIBLE')
            return self.drive(sign)
        if self.passed and r['ready']:
            return self.halt('UNEXPECTED T')
        self.status = ('EXIT FOLLOW' if self.passed else
                       'T APPROACH' if r['junction'] else 'FOLLOW')
        return self.drive(r['error'])

