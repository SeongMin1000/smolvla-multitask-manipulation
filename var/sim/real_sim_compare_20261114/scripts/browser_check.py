import socket,struct,json,os,urllib.request,time,base64
pages=json.load(urllib.request.urlopen('http://127.0.0.1:9237/json'));url=next(p['webSocketDebuggerUrl'] for p in pages if p['type']=='page');from urllib.parse import urlparse
u=urlparse(url);s=socket.create_connection((u.hostname,u.port));s.settimeout(30);key=base64.b64encode(os.urandom(16)).decode();s.sendall(f'GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'.encode());h=b''
while not h.endswith(b'\r\n\r\n'):h+=s.recv(1)
assert b'101' in h,h
idx=0
def readn(n):
 b=b''
 while len(b)<n:
  x=s.recv(n-len(b))
  if not x:raise EOFError
  b+=x
 return b
def call(method,params={}):
 global idx
 idx+=1;b=json.dumps({'id':idx,'method':method,'params':params}).encode();mask=os.urandom(4);n=len(b);head=bytes([129,128|n]) if n<126 else bytes([129,254])+struct.pack('!H',n) if n<65536 else bytes([129,255])+struct.pack('!Q',n);s.sendall(head+mask+bytes(x^mask[i%4] for i,x in enumerate(b)))
 while True:
  a,c=readn(2);ln=c&127
  if ln==126:ln=struct.unpack('!H',readn(2))[0]
  if ln==127:ln=struct.unpack('!Q',readn(8))[0]
  payload=readn(ln)
  if a&15!=1:continue
  msg=json.loads(payload)
  if msg.get('id')==idx:
   if 'error' in msg:raise RuntimeError(msg)
   return msg.get('result')
def evaluate(js):
 r=call('Runtime.evaluate',{'expression':js,'awaitPromise':True,'returnByValue':True})
 if r.get('exceptionDetails'):raise RuntimeError(r)
 return r['result'].get('value')
call('Emulation.setDeviceMetricsOverride',{'width':1600,'height':1200,'deviceScaleFactor':1,'mobile':False});call('Page.navigate',{'url':'http://localhost:8882/real_sim_compare/?mode=model&camera=top&episode=353&seed=1031&time=14'})
for i in range(30):
 time.sleep(.5)
 v=evaluate("({status:document.getElementById('status')?.textContent,error:document.getElementById('error')?.textContent,t:document.getElementById('real')?.currentTime})")
 if v.get('status','').endswith('완료'):break
assert v['status'].endswith('완료'),v
assert abs(v['t']-14)<.05,v
print('LOADED',v,flush=True)
evaluate("document.getElementById('play').click()")
time.sleep(1)
v=evaluate("({times:['real','current','cumulative'].map(x=>document.getElementById(x).currentTime),paused:['real','current','cumulative'].map(x=>document.getElementById(x).paused)})");assert all(not x for x in v['paused']),v;assert max(v['times'])-min(v['times'])<.15,v;print('PLAY',v,flush=True)
evaluate("document.getElementById('play').click();document.getElementById('time').value=10;document.getElementById('time').dispatchEvent(new Event('input'))")
time.sleep(.5);v=evaluate("['real','current','cumulative'].map(x=>document.getElementById(x).currentTime)");assert all(abs(t-10)<.05 for t in v),v;print('SEEK',v,flush=True)
evaluate("document.getElementById('camera').value='wrist';document.getElementById('camera').dispatchEvent(new Event('change'))")
for i in range(30):
 time.sleep(.5);v=evaluate("({status:document.getElementById('status').textContent,t:document.getElementById('real').currentTime})")
 if v['status'].endswith('완료'):break
assert v['status'].endswith('완료') and abs(v['t']-10)<.05,v
shot=call('Page.captureScreenshot',{'format':'png'});open('/tmp/real-sim-cdp-final.png','wb').write(base64.b64decode(shot['data']));print('CAMERA',v,flush=True)
open('var/sim/real_sim_compare_20261114/browser_verification.json','w').write(json.dumps({'loaded_at_14s':True,'play_three_synchronized':True,'seek_all_to_10s':True,'camera_switch_preserves_10s':True},indent=2))
call('Browser.close')
