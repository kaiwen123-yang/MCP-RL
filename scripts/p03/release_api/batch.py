from transport import *
locks=[]
def guard(path):
    fd=os.open(path,os.O_RDONLY);locks.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
