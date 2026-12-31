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
 // 文字の並び：pts=中心線の点[x,y,傾き]、h=文字の高さ、g=両はしの余白
 function box(pts,h,g,wide){const a=pts[0],b=pts[pts.length-1];return{pts,h,g,wide,l:a[0]-g,r:b[0]+g,x:(a[0]+b[0])/2,y:pts[pts.length>>1][1],w:b[0]-a[0]+2*g,la:a[2],ra:b[2]}}
 function yAt(b,x){const p=b.pts,n=p.length;if(x<=p[0][0])return p[0][1]+p[0][2]*(x-p[0][0]);if(x>=p[n-1][0])return p[n-1][1]+p[n-1][2]*(x-p[n-1][0]);
  let i=1;while(p[i][0]<x)i++;const t=(x-p[i-1][0])/(p[i][0]-p[i-1][0]||1);return p[i-1][1]+(p[i][1]-p[i-1][1])*t}
 // 文字のかたまりを探す
 async function detect(img,det,fine){
  // 細かく探すとき：上下に分けて、それぞれ大きく拡大して探す
  if(fine){const m=img.height/2,v=img.height*.08;return[...(await find(img,det,0,0,img.width,m+v)).filter(b=>b.y<m),...(await find(img,det,0,m-v,img.width,m+v)).filter(b=>b.y>=m)]}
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
   let h=0,e=0,sum=0,x0=W,x1=0;q[e++]=st;seen[st]=1;
   while(h<e){const i=q[h++],X=i%W,Y=(i/W)|0;sum+=p[i];if(X<x0)x0=X;if(X>x1)x1=X;
    if(X>0&&!seen[i-1]&&p[i-1]>=.2){seen[i-1]=1;q[e++]=i-1}if(X<W-1&&!seen[i+1]&&p[i+1]>=.2){seen[i+1]=1;q[e++]=i+1}
    if(Y>0&&!seen[i-W]&&p[i-W]>=.2){seen[i-W]=1;q[e++]=i-W}if(Y<H-1&&!seen[i+W]&&p[i+W]>=.2){seen[i+W]=1;q[e++]=i+W}}
   if(e<12||sum/e<.45)continue;
   const n=x1-x0+1,cn=new Float64Array(n),cy=new Float64Array(n);
   for(let j=0;j<e;j++){const c=q[j]%W-x0;cn[c]++;cy[c]+=(q[j]/W)|0}
   const th=median(cn),grow=n*th*1.4/(2*(n+th)),half=Math.max(2,Math.round(th*.9)),pts=[];
   // 中心線をなめらかにする（近くの点から直線をあてはめる）
   for(let c=0;;c=Math.min(n-1,c+Math.max(2,Math.round(th/2)))){
    let k=0,a=0,b=0,aa=0,ab=0;for(let i=Math.max(0,c-half*2);i<=Math.min(n-1,c+half*2);i++){const w=cn[i],u=i-c,v=cy[i]/w;k+=w;a+=w*u;b+=w*v;aa+=w*u*u;ab+=w*u*v}
    const D=k*aa-a*a,m=n>th*2&&D>0?(k*ab-a*b)/D:0;pts.push([ox+(x0+c+.5)*fx,oy+((b-m*a)/k+.5)*fy,m*fy/fx]);
    if(c>=n-1)break}
   out.push(box(pts,(th+2*grow)*fy,(grow+th*.2)*fx,n>th*2.2));
  }
  return out;
 }
 // 1つのかたまりを文字にする
 async function recognize(img,b,rec,chars){
  const H=48,W=Math.max(48,Math.min(2400,Math.round(H*b.w/b.h))),c=canvas(W,H),g=c.getContext('2d',{willReadFrequently:true});
  g.fillStyle='#fff';g.fillRect(0,0,W,H);g.imageSmoothingQuality='high';
  // 縦に切った細い帯ごとに、中心線の高さと傾きに合わせて写す
  const kx=W/b.w,ky=H/b.h,step=b.pts.length>1&&b.wide?24:W;
  for(let X=0;X<W;X+=step){const x0=b.l+X/kx,x1=b.l+Math.min(W,X+step)/kx,y0=yAt(b,x0),m=(yAt(b,x1)-y0)/(x1-x0);
   g.save();g.beginPath();g.rect(X,0,step,H);g.clip();g.setTransform(kx,-m*ky,0,ky,-b.l*kx,H/2-(y0-m*x0)*ky);
   const sx=Math.max(0,Math.floor(x0-3)),sy=Math.max(0,Math.floor(Math.min(y0,yAt(b,x1))-b.h)),sw=Math.min(img.width-sx,Math.ceil(x1-x0+6)),sh=Math.min(img.height-sy,Math.ceil(b.h*2+Math.abs(m)*(x1-x0)));
   if(sw>0&&sh>0)g.drawImage(img,sx,sy,sw,sh,sx,sy,sw,sh);g.restore()}
  const d=g.getImageData(0,0,W,H).data,N=W*H,x=new Float32Array(N*3);
  for(let i=0;i<N;i++)for(let ch=0;ch<3;ch++)x[ch*N+i]=d[i*4+2-ch]/127.5-1;
  const o=await run(rec,x,[1,3,H,W]),[,T,C]=o.dims,v=o.data;let s='',last=0,sc=0,n=0;
  for(let i=0;i<T;i++){let m=0,mv=-1;for(let j=0;j<C;j++){const z=v[i*C+j];if(z>mv){mv=z;m=j}}
   if(m&&m!==last){s+=chars[m]??'';sc+=mv;n++}last=m}
  return{text:s.trim(),score:n?sc/n:0};
 }
 // 左の品名と右の金額を同じ行にまとめる。紙が波打っていても、近くの文字の傾きと上から下への並び順で合わせる
 const NUM=/^[-−]?[¥￥]?\s*[-−]?[\d,.]+\s*[)）※*軽]?$/;
 function rows(bs){
  const ang=(x,y)=>{const n=[];for(const b of bs)if(b.wide)n.push([Math.abs(b.l-x)+Math.abs(b.y-y)*1.5,b.la],[Math.abs(b.r-x)+Math.abs(b.y-y)*1.5,b.ra]);return median(n.sort((p,q)=>p[0]-q[0]).slice(0,7).map(v=>v[1]))};
  for(const b of bs){b.A=ang(b.r,b.pts[b.pts.length-1][1]);b.B=ang(b.l,b.pts[0][1])}
  // lの右はしから線を伸ばしたとき、bの左はしとどれだけ上下にずれるか
  const off=(l,b)=>{const p=l.pts[l.pts.length-1],q=b.pts[0];return q[1]-p[1]-(l.A+b.B)/2*(q[0]-p[0])};
  const ok=(l,b)=>b.l>l.r-Math.min(l.h,b.h)*.8;
  const tail=new Set(bs.filter(b=>NUM.test(b.text)&&!bs.some(o=>o!==b&&ok(b,o)&&Math.abs(off(b,o))<Math.min(b.h,o.h)*.5)));
  const rs=[];
  for(const b of bs.filter(b=>!tail.has(b)).sort((p,q)=>p.l-q.l)){
   let best=null,bd=1e9;
   for(const r of rs){const l=r[r.length-1];if(!ok(l,b))continue;const d=Math.abs(off(l,b));if(d<Math.min(l.h,b.h)*.5&&d<bd){bd=d;best=r}}
   best?best.push(b):rs.push([b]);
  }
  // 金額の列：上から順に、交差しないように品名の行と組み合わせる。全体のずれは近くの組から見積もって直す
  const last=r=>r[r.length-1],P=[...tail].sort((p,q)=>p.y-q.y),px=median(P.map(p=>p.l)),L=rs.map(r=>[last(r).pts[last(r).pts.length-1][1]+last(r).A*(px-last(r).r),r]).sort((p,q)=>p[0]-q[0]).map(v=>v[1]);
  const pair=bias=>{const n=L.length,m=P.length,C=Array.from({length:n+1},()=>new Float64Array(m+1)),M=Array.from({length:n+1},()=>new Uint8Array(m+1));
   for(let i=0;i<=n;i++)for(let j=0;j<=m;j++){if(!i&&!j)continue;let c=1e9,k=0;
    if(i&&C[i-1][j]+.01<c){c=C[i-1][j]+.01;k=1}
    if(j&&C[i][j-1]+.9<c){c=C[i][j-1]+.9;k=2}
    if(i&&j){const l=last(L[i-1]),b=P[j-1];if(ok(l,b)){const d=Math.abs(off(l,b)-bias(b.y))/Math.min(l.h,b.h);if(d<.75&&C[i-1][j-1]+d<c){c=C[i-1][j-1]+d;k=3}}}
    C[i][j]=c;M[i][j]=k}
   const o=[];for(let i=n,j=m;i||j;){const k=M[i][j];if(k===3)o.push([L[--i],P[--j]]);else if(k===1)i--;else j--}
   return o};
  let ps=pair(()=>0);
  for(let t=0;t<2&&ps.length>4;t++){const d=ps.map(([r,b])=>[b.y,off(last(r),b)]);ps=pair(y=>median([...d].sort((p,q)=>Math.abs(p[0]-y)-Math.abs(q[0]-y)).slice(0,5).map(v=>v[1])))}
  const used=new Set();for(const[r,b]of ps){r.push(b);used.add(b)}
  for(const b of P)if(!used.has(b))rs.push([b]);
  // 上から下へ並べる：いちばん左の文字の高さで比べる
  const x0=median(rs.map(r=>r[0].l)),top=r=>{const b=r[0];return b.l<x0+b.h*4?yAt(b,Math.max(b.l,x0)):b.pts[0][1]-ang((x0+b.l)/2,b.y)*(b.l-x0)};
  return rs.map(r=>[top(r),r]).sort((p,q)=>p[0]-q[0]).map(r=>r[1]);
 }
 // とぎれて見つかった文字（「大きなデニ」「シ」「ユ」）は、つないでもう一度読む
 async function join(img,r,rec,chars){
  const o=[];
  for(const b of r){const l=o[o.length-1];
   if(l&&!NUM.test(b.text)&&!NUM.test(l.text)&&b.l-l.r<Math.min(l.h,b.h)*.9&&b.h<l.h*1.6&&l.h<b.h*1.6){
    const n=box([...l.pts,...b.pts.filter(p=>p[0]>l.pts[l.pts.length-1][0])],Math.max(l.h,b.h),Math.max(l.g,b.g),true),t=await recognize(img,n,rec,chars);
    if(t.score>=Math.min(l.score,b.score)-.08&&t.text.replace(/\s/g,'').length>=(l.text+b.text).replace(/\s/g,'').length){o[o.length-1]=Object.assign(n,t);continue}}
   o.push(b)}
  return o;
 }
 async function read(img,on,fine){
  if(!ready)ready=init(on).catch(e=>{ready=null;throw e});
  const{det,rec,chars}=await ready;
  on&&on('文字の場所を探しています',0);await new Promise(r=>setTimeout(r,30));
  const bs=await detect(img,det,fine),ok=[];
  for(let i=0;i<bs.length;i++){
   const r=await recognize(img,bs[i],rec,chars);
   if(r.text&&r.score>.55)ok.push(Object.assign(bs[i],r));
   if(i%3===0){on&&on('文字を読み取り中',(i+1)/bs.length);await new Promise(r=>setTimeout(r))}
  }
  const lines=[];for(const r of rows(ok))lines.push(await join(img,r,rec,chars));
  // 行の頭にぽつんとある1文字は軽減税率の印（* を「米」「天」などと読み違えたもの）
  for(const r of lines)if(r.length>1&&/^[^\d¥]$/.test(r[0].text)&&r[0].w<r[0].h*1.8&&r[1].text.length>2&&!/^[-¥]*[\d,]+$/.test(r[1].text))r[0].text='※';
  return{text:lines.map(r=>r.map(b=>b.text).join('  ')).join('\n'),boxes:ok.length,lines};
 }
 return{read};
})();
