import cv2 as cv
import numpy as np
from prints_reader import PRINTS


def street(direction=0,one=False,far=False,offset=0,with_lines=True):
    a = np.full((480,640,3),228,np.uint8)
    h = np.arange(480)
    shift = direction*np.clip(((420 if not far else 285)-h)*.94,0,210)
    middle = 320+shift+offset
    width = 65+h*.31
    borders = []
    for s in [-1,1]:
        x = middle+width*s
        if one and s==-1:
            x = h*0-10
        borders.append(np.column_stack((x,h)).astype(np.int32))
    cv.fillPoly(a,[np.vstack([borders[0],borders[1][::-1]])],(66,66,66))
    if with_lines:
        for edge in borders:
            cv.polylines(a,[edge],False,(0,220,250),6)
    return a


def fork(far=False):
    a = street(with_lines=False)
    y = 110 if far else 200
    a[:y] = 226
    a[y:y+122] = 63
    return a


def paste(canvas,name,corners):
    obj = cv.imread(str(PRINTS/(name+'.png')))
    obj = cv.copyMakeBorder(obj,6,6,6,6,cv.BORDER_CONSTANT,value=(250,250,250))
    h,w = obj.shape[:2]
    mat = cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),np.float32(corners))
    out = canvas.copy()
    cv.warpPerspective(obj,mat,(640,480),dst=out,borderMode=cv.BORDER_TRANSPARENT)
    return out


