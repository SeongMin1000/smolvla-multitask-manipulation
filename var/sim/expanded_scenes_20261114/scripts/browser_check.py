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

call('Emulation.setDeviceMetricsOverride',{'width':1600,'height':1200,'deviceScaleFactor':1,'mobile':False})
checks=[]
for ep,mode in [(365,'model'),(411,'replay'),(531,'model'),(353,'model')]:
 call('Page.navigate',{'url':f'http://localhost:8882/real_sim_compare/?mode={mode}&camera=top&episode={ep}&seed=1030&time=14'})
 for i in range(40):
  time.sleep(.25)
  v=evaluate("({status:document.getElementById('status')?.textContent,error:document.getElementById('error')?.textContent,times:['real','current','cumulative'].map(n=>document.getElementById(n)?.currentTime),options:document.getElementById('episode')?.options.length,phases:document.getElementById('phases')?.textContent})")
  if v.get('status','').endswith('완료'):break
 assert v['status'].endswith('완료') and not v['error'],v
 assert all(abs(t-14)<.05 for t in v['times']),v
 assert v['options']==10,v
 checks.append({'episode':ep,'mode':mode,**v});print('PASS',ep,mode,flush=True)
evaluate("document.getElementById('episode').value='365';document.getElementById('episode').dispatchEvent(new Event('change'))")
for i in range(40):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status').textContent,seedDisabled:document.getElementById('seed').options[1].disabled})")
 if v['status'].endswith('완료'):break
assert v['seedDisabled'],v
evaluate("document.getElementById('play').click()")
time.sleep(1)
v=evaluate("['real','current','cumulative'].map(n=>({time:document.getElementById(n).currentTime,paused:document.getElementById(n).paused}))")
assert all(not a['paused'] for a in v),v
assert max(a['time'] for a in v)-min(a['time'] for a in v)<.15,v
evaluate("document.getElementById('time').value=10;document.getElementById('time').dispatchEvent(new Event('input'));document.getElementById('camera').value='wrist';document.getElementById('camera').dispatchEvent(new Event('change'))")
for i in range(40):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status').textContent,times:['real','current','cumulative'].map(n=>document.getElementById(n).currentTime)})")
 if v['status'].endswith('완료'):break
assert all(abs(t-10)<.05 for t in v['times']),v
shot=call('Page.captureScreenshot',{'format':'png'});open('var/sim/expanded_scenes_20261114/browser_preview.png','wb').write(base64.b64decode(shot['data']))
open('var/sim/expanded_scenes_20261114/browser_verification.json','w').write(json.dumps({'pages':checks,'play_synchronized':True,'seek_camera_preserves_10s':True,'unavailable_seed_disabled':True},indent=2))
call('Browser.close')
