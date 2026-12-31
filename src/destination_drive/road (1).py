"""Scan the connected pavement from the robot outwards. Coordinates 320 x 240."""
import cv2 as cv
import numpy as np

W,H = 320,240
OUT_FRAMES = 15


def spans(row):
    changes = np.flatnonzero(np.diff(np.r_[0,row!=0,0]))
    return [(int(l),int(r-1)) for l,r in changes.reshape(-1,2)]


def segment(frame, cfg, tags):
    small = cv.resize(frame,(W,H),interpolation=cv.INTER_AREA)
    hsv = cv.cvtColor(small,cv.COLOR_BGR2HSV)
    yellow = cv.inRange(hsv,np.uint8(cfg['yellow_min']),np.uint8(cfg['yellow_max']))
    dark = np.uint8((hsv[:,:,2]<cfg['road_value']) & (yellow==0))*255
    dark[:55] = 0
    # Only authenticated complete prints get a polygon. Bridge short internal
    # white strokes (also when clipped), never use them as a decoded ID.
    for _,points,_ in tags:
        center = points.mean(0)
        paper = (center+(points-center)*1.23)/2
        cv.fillConvexPoly(dark,paper.astype(np.int32),255)
    dark = cv.morphologyEx(dark,cv.MORPH_CLOSE,np.ones((3,5),np.uint8))
    padded = cv.copyMakeBorder(dark,0,0,30,30,cv.BORDER_CONSTANT,value=0)
    closed = cv.morphologyEx(padded,cv.MORPH_CLOSE,np.ones((1,29),np.uint8))[:,30:-30]
    # Keep yellow boundaries even across a narrow island.
    yellow = cv.morphologyEx(yellow,cv.MORPH_CLOSE,np.ones((5,3),np.uint8))
    closed[yellow>0] = 0
    return closed,yellow,hsv[:,:,2]


class Road:
    def __init__(self,cfg):
        self.c = cfg
        self.width = {}
        self.out = 0

    def analyse(self,frame,tags=()):
        c = self.c
        axis = int(round(W*c['axis_x']))
        near,look = (int(H*c[k]) for k in ('near_y','look_y'))
        mask,yellow,v = segment(frame,c,tags)
        report = dict(ok=False,mask=mask,why='NO PAVEMENT',error=0.,junction=False,
                      ready=False,band=0.,front=0.,rows=[],left=False,right=False,
                      caution=False,edge=False,axis=axis,clearance=None,exit_ok=False)
        count,lab,stats,_ = cv.connectedComponentsWithStats(mask,connectivity=8)
        # Use votes across a strip, not one pixel under the vehicle axis.
        roi = lab[near-12:near+8,axis-40:axis+41]
        votes = np.bincount(roi.flatten(),minlength=count)
        votes[0] = 0
        label = int(votes.argmax())
        if votes[label]<roi.size*.18 or stats[label,4]<W*H*.045:
            return report
        road = np.uint8(lab==label)*255
        report['mask'] = road
        # Wide horizontal arm and a bright far bank. Bright/black transition
        # must span the middle of the image, so ordinary wide straights fail.
        left = np.mean(road[:,:12]>0,axis=1)>.62
        right = np.mean(road[:,-12:]>0,axis=1)>.62
        wide = (np.mean(road>0,axis=1)>.915) & left & right
        bands = [(a,b) for a,b in spans(wide) if b-a>=7 and b>=H*.36]
        band = max(bands,key=lambda t:t[1]-t[0]) if bands else None
        front = 0
        if band:
            end = band[0]
            bright = (v[:,60:260]>=c['road_value']).mean(1)>.69
            banks = [(a,b) for a,b in spans(bright[:end]) if b-a>=5 and end-b<60]
            if banks:
                front = banks[-1][1]+1
        report.update(front=front/H,band=band[1]/H if band else 0.,
                      left=bool(np.any(left[look-30:near])),
                      right=bool(np.any(right[look-30:near])))
        # Once the T fills the image its stem can leave the camera view.
        junction = bool(band and front>=H*.24)
        report.update(junction=junction,ready=bool(junction and band[1]>=H*c['junction_y']
                                                  and front>=H*c['front_y']))
        # Detect central black/white paper remnants touching the bottom border.
        fragment = v[-40:,axis-67:axis+67]
        report['edge'] = bool(np.mean(fragment[-8:]>186)>.035 and
                              np.mean(fragment<115)>.23 and
                              np.max(np.sum(np.abs(np.diff(fragment.astype(int),axis=1))>50,axis=1))>=4)
        # Outward scan remains tied to the component under the vehicle.
        rows = report['rows']
        anchor = axis
        for y in range(near,look-10,-6):
            choices = [(l,r) for l,r in spans(road[y]) if r-l>=31 and l-24<=anchor<=r+24]
            if not choices:
                if rows:
                    break
                continue
            l,r = min(choices,key=lambda ab:max(0,ab[0]-anchor,anchor-ab[1])-.04*(ab[1]-ab[0]))
            size = r-l+1
            seen_l,seen_r = l>3,r<W-4
            mid = (l+r)/2
            if seen_l and seen_r:
                if not junction and size>66 and np.any(yellow[y-3:y+4,max(0,l-8):l+3]) and np.any(yellow[y-3:y+4,r-2:r+9]):
                    old = self.width.get(y,size)
                    if .68*old<=size<=1.35*old:
                        self.width[y] = old*.92+.08*size
            elif seen_l or seen_r:
                expected = max(size+18,min(size+84,self.width.get(y,size+38)))
                mid = l+expected*.5 if seen_l else r-expected*.5
                mid = np.clip(mid,l+10,r-10)
            else:
                mid = anchor
            anchor = float(mid)
            rows.append((y,l,r,float(mid)))
        if len(rows)<3 or rows[0][0]<near-12:
            report['why'] = 'NO CONNECTED NEAR ROAD'
            return report
        # Credibility from a real contrast edge or a yellow tape near the road.
        ring = (cv.dilate(road,np.ones((9,9),np.uint8))>0) & (road==0)
        ring[:75] = False
        border = ring & (yellow>0)
        valid_edge = np.count_nonzero(border)>15 or np.count_nonzero(ring & (v>=c['road_value']+15))>160
        if not valid_edge and not junction:
            report['why'] = 'NO BOUNDARY'
            return report
        if len(rows)<5 and not junction:
            report['why'] = 'SHORT PATH'
            return report
        base = float(np.median([p[3] for p in rows[:3]]))
        next_mid = float(np.median([p[3] for p in rows[-3:]]))
        mix = c['look_mix']
        # Small offset changes only far down the track do not steer the car.
        if abs(base-axis)<4 and abs(next_mid-axis)<12:
            next_mid = base
        aim = base + mix*(next_mid-base)
        if junction:
            aim = base
        y,l,r,_ = rows[0]
        # Corner overshoot: keep steering back toward the road for a few
        # frames before declaring it lost.
        self.out = 0 if l-4<=axis<=r+4 else self.out+1
        if self.out>OUT_FRAMES:
            report['why'] = 'AXIS OUTSIDE ROAD'
            return report
        if c['road_cm'] and not junction:
            # Estimate required half-span on a bounded scanline or from a
            # straight-lane width recently observed at this same height.
            width = self.width.get(y,(r-l+1) if l>3 and r<W-4 else None)
            if width:
                need = width*(.5*c['wheels_cm']+c['margin_cm'])/c['road_cm']
                gap = min(axis-l if l>3 else W,r-axis if r<W-4 else W)-need
                report['clearance'] = round(gap,1)
                if gap<0:
                    report['why'] = 'WHEEL MARGIN'
                    return report
                aim = np.clip(aim,l+need if l>3 else 0,r-need if r<W-4 else W)
        error = float((aim-axis)/(W*.5))
        # A blank patch cannot be treated as the new exit just because it is dark.
        bounded = sum(l>3 or r<W-4 for y,l,r,mid in rows)
        report.update(ok=True,why='ROAD',error=error,
                      exit_ok=bool(not junction and len(rows)>=5 and bounded>=3
                                   and abs(error)<.19 and abs(next_mid-base)<30),
                      caution=bool(band and not junction and report['edge']))
        return report

