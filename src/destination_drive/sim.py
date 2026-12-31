"""No devices. Exercise the same detectors and controls on synthetic frames."""
import time
import cv2 as cv
from samples import street, fork, paste

class Demo:
    def __init__(self):
        self.n=0
        self.failure=None
        self.straight=street()
        self.left=street(-1,offset=-56)
        self.right=street(1,offset=56)
        self.branch=street(one=True)
        self.t=fork()
        self.finish=paste(street(),'stop0',[[258,260],[382,260],[408,359],[232,359]])

    def read(self,p):
        time.sleep(.046)
        if p.armed:
            self.n+=1
        n=self.n
        if n>=243:
            img=self.finish
        elif n>=199:
            img=self.straight
        elif n>=187:
            img=self.branch if p.destination=='school' else cv.flip(self.branch,1)
        elif n>=178:
            img=self.t
        elif 22<=n<37 or 77<=n<92 or 107<=n<124:
            img=self.left
        elif 135<=n<151:
            img=self.right
        else:
            img=self.straight
        out=img.copy()
        if n<176 or 201<n<243:
            for y in range((n*11)%58+180,480,58):
                cv.line(out,(249,y),(378,y),(87,87,87),4)
        return time.monotonic(),out

