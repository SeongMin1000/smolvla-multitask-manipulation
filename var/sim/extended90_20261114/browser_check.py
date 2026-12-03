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
call('Page.navigate',{'url':'http://localhost:8882/real_sim_compare/90_candidate.html?mode=model&duration=90&episode=353&camera=top&time=80'})
for i in range(60):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status')?.textContent,error:document.getElementById('error')?.textContent,times:['real','current','cumulative'].map(n=>document.getElementById(n)?.currentTime),end:document.getElementById('realEnd')?.textContent})")
 if v.get('status','').endswith('완료'):break
assert v['status'].endswith('완료') and not v['error'],v
assert all(abs(t-80)<.05 for t in v['times'][1:]),v
assert 65<v['times'][0]<66 and '종료' in v['end'],v
print('SEEK80_REFERENCE_END',v,flush=True)
evaluate("document.getElementById('play').click()")
time.sleep(1)
v=evaluate("({sim:['current','cumulative'].map(n=>({t:document.getElementById(n).currentTime,paused:document.getElementById(n).paused})),real:document.getElementById('real').currentTime})")
assert all(not a['paused'] and a['t']>80.3 for a in v['sim']),v
assert 65<v['real']<66,v
print('CONTINUE_AFTER_REAL_END',v,flush=True)
evaluate("document.getElementById('time').value=75;document.getElementById('time').dispatchEvent(new Event('input'));document.getElementById('camera').value='wrist';document.getElementById('camera').dispatchEvent(new Event('change'))")
for i in range(60):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status').textContent,t:document.getElementById('current').currentTime})")
 if v['status'].endswith('완료'):break
assert abs(v['t']-75)<.05,v
shot=call('Page.captureScreenshot',{'format':'png'});open('var/sim/extended90_20261114/browser_preview.png','wb').write(base64.b64decode(shot['data']))
evaluate("document.getElementById('duration').value='35';document.getElementById('duration').dispatchEvent(new Event('change'))")
for i in range(60):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status').textContent,t:document.getElementById('current').currentTime,max:document.getElementById('time').max})")
 if v['status'].endswith('완료'):break
assert abs(v['t']-34.9)<.05 and v['max']=='34.9',v
print('SHORT_MODE',v,flush=True)
evaluate("document.getElementById('mode').value='replay';document.getElementById('mode').dispatchEvent(new Event('change'))")
for i in range(60):
 time.sleep(.25)
 v=evaluate("({status:document.getElementById('status').textContent,t:document.getElementById('real').currentTime})")
 if v['status'].endswith('완료'):break
assert abs(v['t']-34.9)<.05,v
open('var/sim/extended90_20261114/browser_verification.json','w').write(json.dumps({'seek80':True,'real_ends_without_stopping_sim':True,'camera_switch_preserves75':True,'35s_switch_clamps_time':True,'replay35_preserved':True},indent=2))
call('Browser.close')
