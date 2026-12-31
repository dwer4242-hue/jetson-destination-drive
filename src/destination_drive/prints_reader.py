"""The two PDF patterns only. No trained model or ArUco runtime required."""
import json
import itertools
from pathlib import Path
import cv2 as cv
import numpy as np

PRINTS = Path(__file__).resolve().parent / 'prints'
BITS = json.loads((PRINTS / 'codes.json').read_text())
CODES = {int(i): [np.rot90(np.array(a), k) for k in range(4)] for i,a in BITS.items()}


def quads(gray):
    # Two contrasts: small white paper on dark road, and a broad black border.
    h,w = gray.shape
    for k in (23, 65):
        mask = cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY_INV,k,6)
        for contour in cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[-2]:
            if not 190 < cv.contourArea(contour) < h*w*.42:
                continue
            poly = cv.approxPolyDP(contour,cv.arcLength(contour,True)*.028,True)
            if len(poly)!=4 or not cv.isContourConvex(poly):
                continue
            p = poly.reshape(4,2).astype(np.float32)
            if p.min()<2 or p[:,0].max()>=w-2 or p[:,1].max()>=h-2:
                continue
            if cv.contourArea(poly,oriented=True)<0:
                p = p[::-1].copy()
            sides = np.linalg.norm(p-np.roll(p,1,axis=0),axis=1)
            if sides.min()>=11 and sides.max()<6*sides.min():
                yield p, sides.min()


def read_patch(gray, p, shortest):
    dst = np.float32([[0,0],[107,0],[107,107],[0,107]])
    warped = cv.warpPerspective(gray,cv.getPerspectiveTransform(p,dst),(108,108))
    hits = []
    for tag,versions in CODES.items():
        n = len(versions[0])+2
        if shortest < 2.05*n:
            continue
        cell = 108//n
        pad = cell//4
        samples = warped.reshape(n,cell,n,cell)[:,pad:-pad,:,pad:-pad].mean((1,3))
        lo,hi = np.percentile(samples,[15,90])
        if hi-lo<48:
            continue
        bits = samples > (lo+hi)*.5
        if bits.sum()!=bits[1:-1,1:-1].sum():
            continue
        if any(np.array_equal(bits[1:-1,1:-1],ref) for ref in versions):
            hits.append(tag)
    return hits[0] if len(hits)==1 else None


def markers(frame):
    gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    found = []
    for p,shortest in quads(gray):
        mid = p.mean(0)
        if any(np.linalg.norm(mid-m)<shortest*.42 for _,_,m in found):
            continue
        tag = read_patch(gray,p,shortest)
        if tag is None and shortest>=17:
            # On a dark surface the outer paper edge can be cleaner than
            # the ink border. Still require every border and payload cell.
            for scale in (.91,.85):
                inset = mid+(p-mid)*scale
                tag = read_patch(gray,inset,shortest*scale)
                if tag:
                    p = inset
                    break
        if tag:
            found.append((tag,p.astype(np.int32),mid))
    return found


def triangles(img):
    h,s,v = cv.split(cv.cvtColor(img,cv.COLOR_BGR2HSV))
    red = np.uint8(((h<=11)|(h>=169)) & (s>95) & (v>68))*255
    red = cv.morphologyEx(red,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
    for c in cv.findContours(red,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[-2]:
        if cv.contourArea(c)<150:
            continue
        p = cv.approxPolyDP(c,.045*cv.arcLength(c,True),True)
        if len(p)==3 and cv.isContourConvex(p):
            yield p.reshape(3,2).astype(np.float32)


DEST = np.float32([[2,48],[93,2],[93,93]])
INSIDE = cv.fillConvexPoly(np.zeros((96,96),np.uint8),DEST.astype(np.int32),1)
INSIDE = cv.erode(INSIDE,np.ones((7,7),np.uint8))>0
KERNEL = np.ones((3,3),np.uint8)


def lettering(img,points):
    roi = cv.warpAffine(img,cv.getAffineTransform(points,DEST),(96,96))
    _,s,v = cv.split(cv.cvtColor(roi,cv.COLOR_BGR2HSV))
    return np.uint8((s<112) & (v>145) & INSIDE)


class StopPrint:
    def __init__(self):
        sample = cv.imread(str(PRINTS/'stop1.png'))
        points = next(triangles(sample))
        points = points[points[:,0].argsort()]
        if points[1,1]>points[2,1]:
            points = points[[0,2,1]]
        self.ref = lettering(sample,points)
        # Ground-plane perspective moves the white lettering even when
        # the three red vertices are perfectly aligned. Keep the vertices
        # fixed and vary projected depth along each print axis.
        yy,xx = np.indices((96,96))
        hom = np.column_stack((DEST,np.ones(3)))
        bary = np.stack([xx,yy,np.ones_like(xx)],axis=-1) @ np.linalg.inv(hom)
        refs = []
        for axis in (0,1):
            for strength in (-.48,-.30,-.15,0.,.15,.30,.48):
                depth = 1+strength*(DEST[:,axis]-48)/48
                weights = bary/depth
                coords = (weights @ DEST)/np.maximum(.01,weights.sum(2,keepdims=True))
                refs.append(cv.remap(self.ref,coords.astype('float32'),None,cv.INTER_NEAREST))
        self.refs = np.stack(refs)
        self.zones = np.stack([cv.dilate(a,KERNEL) for a in refs])
        self.areas = self.refs.sum((1,2))
        self.area = int(self.ref.sum())
        if self.area<50:
            raise ValueError('STOP reference error')

    def find(self,img):
        results = []
        for points in triangles(img):
            best = 0.
            for order in itertools.permutations(range(3)):
                ink = lettering(img,points[list(order)])
                area = int(ink.sum())
                if not .42*self.area<=area<=1.95*self.area:
                    continue
                a = (ink & self.zones).sum((1,2))/area
                b = (cv.dilate(ink,KERNEL) & self.refs).sum((1,2))/self.areas
                best = max(best,float(np.minimum(a,b).max()))
            results.append((best,cv.boundingRect(points)))
        return sorted(results,reverse=True)

