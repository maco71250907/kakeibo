/* 写真の文字読み取り（PP-OCRv6・無料・スマホの中だけで動く。写真はどこにも送らない）
   使い方：const {text}=await PaperOCR.read(canvasか画像, (説明,0〜1)=>{}) */
const PaperOCR=(()=>{
 const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/',HF='https://huggingface.co/PaddlePaddle/';
 const DET=HF+'PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx';
 const REC=HF+'PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/';
 const STORE='kakeibo-cdn-v1';
 let ready=null;
 // 一度取った部品はスマホに保存し、次からは通信しない
 async function get(url,on){
  let c=null;try{c=await caches.open(STORE);const hit=await c.match(url);if(hit)return new Uint8Array(await hit.arrayBuffer())}catch{}
  const r=await fetch(url);if(!r.ok)throw new Error('読み取りの部品を取ってこられませんでした。');
  const all=+r.headers.get('content-length')||0,rd=r.body.getReader(),ps=[];let n=0;
  for(;;){const{done,value}=await rd.read();if(done)break;ps.push(value);n+=value.length;on&&on(n,all)}
  const b=new Uint8Array(n);let o=0;for(const p of ps){b.set(p,o);o+=p.length}
  try{await c?.put(url,new Response(b))}catch{}
  return b;
 }
 function dict(yml){
  const a=[];let on=false;
  for(const l of yml.split(/\r?\n/)){
   if(/^\s*character_dict:/.test(l)){on=true;continue}
   if(!on)continue;
   const m=l.match(/^\s*- (.*)$/);if(!m){if(l.trim())break;continue}
   let s=m[1];
   if(/^'.*'$/.test(s))s=s.slice(1,-1).replace(/''/g,"'");else if(/^".*"$/.test(s)){try{s=JSON.parse(s)}catch{s=s.slice(1,-1)}}
   a.push(s);
  }
  return['',...a,' '];
 }
 async function init(on){
  if(!window.ort)await new Promise((res,rej)=>{const s=document.createElement('script');s.src=ORT+'ort.wasm.min.js';s.onload=res;s.onerror=()=>rej(new Error('読み取りの部品を取ってこられませんでした。'));document.head.appendChild(s)});
  ort.env.wasm.wasmPaths=ORT;ort.env.wasm.numThreads=1;
  const p={},tell=k=>(n,all)=>{p[k]=n;on&&on('読み取りの部品を準備中（初回だけ・約45MB）',Math.min(1,((p.d||0)+(p.r||0))/31.1e6))};
  const[d,r,y]=await Promise.all([get(DET,tell('d')),get(REC+'inference.onnx',tell('r')),get(REC+'inference.yml')]);
  const o={executionProviders:['wasm'],graphOptimizationLevel:'all'};
  return{det:await ort.InferenceSession.create(d,o),rec:await ort.InferenceSession.create(r,o),chars:dict(new TextDecoder().decode(y))};
 }
 const canvas=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c};
 const run=async(s,data,dims)=>(await s.run({[s.inputNames[0]]:new ort.Tensor('float32',data,dims)}))[s.outputNames[0]];
 const median=a=>{a=[...a].sort((x,y)=>x-y);return a[a.length>>1]||0};
 // 文字のかたまりを探す
 async function detect(img,det){
  const a=await find(img,det,0,0,img.width,img.height);
  if(a.length<4)return a;
  const xs=a.flatMap(b=>[b.x-b.w/2,b.x+b.w/2]),ys=a.map(b=>b.y),m=median(a.map(b=>b.h))*3;
  const x0=Math.max(0,Math.min(...xs)-m),y0=Math.max(0,Math.min(...ys)-m),x1=Math.min(img.width,Math.max(...xs)+m),y1=Math.min(img.height,Math.max(...ys)+m);
  if(Math.max(x1-x0,y1-y0)>Math.max(img.width,img.height)*.7)return a;
  const b=await find(img,det,x0,y0,x1-x0,y1-y0);return b.length>=a.length?b:a;
 }
 async function find(img,det,ox,oy,ow,oh){
  const k=Math.min(1.5,1472/Math.max(ow,oh)),W=Math.max(32,Math.round(ow*k/32)*32),H=Math.max(32,Math.round(oh*k/32)*32);
  const c=canvas(W,H),g=c.getContext('2d',{willReadFrequently:true});g.drawImage(img,ox,oy,ow,oh,0,0,W,H);
  const d=g.getImageData(0,0,W,H).data,N=W*H,x=new Float32Array(N*3),M=[.485,.456,.406],S=[.229,.224,.225];
  for(let i=0;i<N;i++)for(let ch=0;ch<3;ch++)x[ch*N+i]=(d[i*4+2-ch]/255-M[ch])/S[ch];
  const p=(await run(det,x,[1,3,H,W])).data,seen=new Uint8Array(N),q=new Int32Array(N),out=[];
  const fx=ow/W,fy=oh/H;
  for(let st=0;st<N;st++){
   if(seen[st]||p[st]<.2)continue;
   let h=0,e=0,sum=0,sx=0,sy=0,xx=0,yy=0,xy=0;q[e++]=st;seen[st]=1;
   while(h<e){const i=q[h++],X=i%W,Y=(i/W)|0;sum+=p[i];sx+=X;sy+=Y;xx+=X*X;yy+=Y*Y;xy+=X*Y;
    if(X>0&&!seen[i-1]&&p[i-1]>=.2){seen[i-1]=1;q[e++]=i-1}if(X<W-1&&!seen[i+1]&&p[i+1]>=.2){seen[i+1]=1;q[e++]=i+1}
    if(Y>0&&!seen[i-W]&&p[i-W]>=.2){seen[i-W]=1;q[e++]=i-W}if(Y<H-1&&!seen[i+W]&&p[i+W]>=.2){seen[i+W]=1;q[e++]=i+W}}
   if(e<12||sum/e<.45)continue;
   const mx=sx/e,my=sy/e,a=xx/e-mx*mx,b=yy/e-my*my;let t=.5*Math.atan2(2*(xy/e-mx*my),a-b);
   if(Math.abs(t)>.6||a<b*3)t=0;
   const cs=Math.cos(t),sn=Math.sin(t);let u0=1e9,u1=-1e9,v0=1e9,v1=-1e9;
   for(let j=0;j<e;j++){const X=q[j]%W-mx,Y=((q[j]/W)|0)-my,u=X*cs+Y*sn,v=Y*cs-X*sn;if(u<u0)u0=u;if(u>u1)u1=u;if(v<v0)v0=v;if(v>v1)v1=v}
   const bw=u1-u0+1,bh=v1-v0+1,grow=bw*bh*1.4/(2*(bw+bh)),cu=(u0+u1)/2,cv=(v0+v1)/2;
   out.push({x:ox+(mx+cu*cs-cv*sn+.5)*fx,y:oy+(my+cu*sn+cv*cs+.5)*fy,w:(bw+2*grow)*fx,h:(bh+2*grow)*fy,t,wide:bw>bh*3});
  }
  return out;
 }
 // 1つのかたまりを文字にする
 async function recognize(img,b,rec,chars){
  const H=48,W=Math.max(48,Math.min(2400,Math.round(H*b.w/b.h))),c=canvas(W,H),g=c.getContext('2d',{willReadFrequently:true});
  g.fillStyle='#fff';g.fillRect(0,0,W,H);g.imageSmoothingQuality='high';
  g.scale(W/b.w,H/b.h);g.translate(b.w/2,b.h/2);g.rotate(-b.t);g.translate(-b.x,-b.y);g.drawImage(img,0,0);
  const d=g.getImageData(0,0,W,H).data,N=W*H,x=new Float32Array(N*3);
  for(let i=0;i<N;i++)for(let ch=0;ch<3;ch++)x[ch*N+i]=d[i*4+2-ch]/127.5-1;
  const o=await run(rec,x,[1,3,H,W]),[,T,C]=o.dims,v=o.data;let s='',last=0,sc=0,n=0;
  for(let i=0;i<T;i++){let m=0,mv=-1;for(let j=0;j<C;j++){const z=v[i*C+j];if(z>mv){mv=z;m=j}}
   if(m&&m!==last){s+=chars[m]??'';sc+=mv;n++}last=m}
  return{text:s.trim(),score:n?sc/n:0};
 }
 // 左の品名と右の金額を、紙の傾きに合わせて同じ行にまとめる
 function rows(bs){
  const wide=bs.filter(b=>b.wide);
  for(const b of bs){const near=wide.map(o=>[Math.abs(o.y-b.y)+Math.abs(o.x-b.x)*.3,o.t]).sort((p,q)=>p[0]-q[0]).slice(0,7);b.a=near.length?median(near.map(n=>n[1])):0}
  const rs=[];
  for(const b of [...bs].sort((p,q)=>(p.x-p.w/2)-(q.x-q.w/2))){
   let best=null,bd=1e9;
   for(const r of rs){const l=r[r.length-1];if(b.x-b.w/2<l.x+l.w/2-Math.min(l.h,b.h)*.8)continue;
    const dy=Math.abs(b.y-(l.y+Math.tan((l.a+b.a)/2)*(b.x-l.x)));if(dy<Math.min(l.h,b.h)*.5&&dy<bd){bd=dy;best=r}}
   best?best.push(b):rs.push([b]);
  }
  const mid=median(bs.map(b=>b.x)),at=r=>{const b=r.reduce((p,q)=>Math.abs(q.x-mid)<Math.abs(p.x-mid)?q:p);return b.y+Math.tan(b.a)*(mid-b.x)};
  return rs.map(r=>[at(r),r]).sort((p,q)=>p[0]-q[0]).map(r=>r[1]);
 }
 async function read(img,on){
  if(!ready)ready=init(on).catch(e=>{ready=null;throw e});
  const{det,rec,chars}=await ready;
  on&&on('文字の場所を探しています',0);await new Promise(r=>setTimeout(r,30));
  const bs=await detect(img,det),ok=[];
  for(let i=0;i<bs.length;i++){
   const r=await recognize(img,bs[i],rec,chars);
   if(r.text&&r.score>.55)ok.push(Object.assign(bs[i],r));
   if(i%3===0){on&&on('文字を読み取り中',(i+1)/bs.length);await new Promise(r=>setTimeout(r))}
  }
  const lines=rows(ok);
  // 行の頭にぽつんとある1文字は軽減税率の印（* を「米」「天」などと読み違えたもの）
  for(const r of lines)if(r.length>1&&/^[^\d¥]$/.test(r[0].text)&&r[0].w<r[0].h*1.8&&r[1].text.length>2&&!/^[-¥]*[\d,]+$/.test(r[1].text))r[0].text='※';
  return{text:lines.map(r=>r.map(b=>b.text).join('  ')).join('\n'),boxes:ok.length,lines};
 }
 return{read};
})();
