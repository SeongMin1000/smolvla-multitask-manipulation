import sys
from run import run
for ep in map(int,sys.argv[1:]):
 for c in ['red','wood','green']:run(ep,c)
