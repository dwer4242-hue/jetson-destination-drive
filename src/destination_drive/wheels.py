"""Jetson/Linux. Positive tank commands on both channels mean forward."""
import time
import os
import signal
import multiprocessing as mp
import fcntl
from pathlib import Path
import sys
import math

MAX_AGE = .25
LEASE = .33


def alarm(*_):
    raise TimeoutError('motor serial timeout')


def call(fn,*args,limit=.22):
    signal.setitimer(signal.ITIMER_REAL,limit)
    try:
        result = fn(*args)
        if result is False:
            raise IOError('motor API returned False')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)


def worker(pipe):
    pair = None
    on = False
    deadline = 0.
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGALRM,alarm)
    for sig in (signal.SIGHUP,signal.SIGTERM):
        signal.signal(sig,terminate)
    try:
        sys.path.append(str(Path(__file__).resolve().parent.parent))
        from HandsON_BuildHat_API import MotorPair
        signal.setitimer(signal.ITIMER_REAL,3.)
        try:
            pair = MotorPair('D','B')
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
        call(pair.stop,limit=.5)
        pipe.send('READY')
        while True:
            waiting = pipe.poll(.009)
            now = time.monotonic()
            if on and now>=deadline:
                raise TimeoutError('CONTROL TIMEOUT')
            if not waiting:
                continue
            command = pipe.recv()
            if command is None:
                break
            l,r,stamp = command
            if (l,r)==(0,0):
                call(pair.stop)
                on = False
            else:
                if any(type(x)!=int or not 0<x<=60 for x in (l,r)):
                    raise ValueError('invalid wheel speed')
                if not math.isfinite(stamp) or not 0<=now-stamp<MAX_AGE:
                    raise TimeoutError('STALE COMMAND')
                deadline = stamp+LEASE
                call(pair.start_tank,l,r,limit=min(.22,deadline-now))
                on = True
            pipe.send('OK')
    except (EOFError,KeyboardInterrupt):
        pass
    except BaseException as e:
        if pair is not None:
            try:
                call(pair.stop)
            except BaseException:
                pass
        try:
            pipe.send('MOTOR FAULT '+repr(e))
        except BaseException:
            pass
    finally:
        if pair is not None:
            try:
                call(pair.stop,limit=.4)
            except BaseException as e:
                print('STOP NOT VERIFIED - POWER OFF',e,flush=True)
                try:
                    from HandsON_BuildHat_API import Motor
                    for name in ('D','B'):
                        try:
                            call(lambda: Motor(name).stop(),limit=.4)
                        except BaseException:
                            pass
                except Exception:
                    pass
        pipe.close()


class Wheels:
    def __init__(self):
        self.lock = open('/tmp/jetson_course_motor.lock','a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ctx = mp.get_context('spawn')
        self.link,other = ctx.Pipe()
        self.job = ctx.Process(target=worker,args=(other,),daemon=True)
        self.job.start()
        other.close()
        self.still = True
        try:
            self.ack(10,'READY')
        except BaseException:
            self.close()
            raise

    def ack(self,limit,expected):
        if not self.link.poll(limit):
            self.job.terminate()
            raise TimeoutError('MOTOR NO RESPONSE - POWER OFF')
        try:
            result = self.link.recv()
        except EOFError:
            raise IOError('MOTOR LINK LOST - POWER OFF')
        if result!=expected:
            raise IOError(result)

    def write(self,speeds,stamp):
        if not self.job.is_alive() or self.link.poll():
            self.ack(.05,'OK')
        if self.still and speeds==(0,0):
            return
        self.link.send((*speeds,stamp))
        self.ack(.30,'OK')
        self.still = speeds==(0,0)

    def close(self):
        try:
            self.link.send(None)
        except (BrokenPipeError,OSError):
            pass
        self.job.join(1.8)
        if self.job.is_alive():
            self.job.terminate()
            self.job.join(1.5)
        if self.job.is_alive():
            print('MOTOR PROCESS STUCK - POWER OFF',flush=True)
            self.job.kill()
            self.job.join(.4)
        self.link.close()
        self.lock.close()

