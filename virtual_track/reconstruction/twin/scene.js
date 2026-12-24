// Pixel centres 0..559, +x_W up, +y_W left. Height is symbolic.
const mid = 279.5, tilt = .78;
const colors = {blocked:'#ff605b', planned:'#b68cff', trace:'#40ffab', view:'#42daff'};

function path(ctx, points) {
  points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.closePath();
}

function overlays(ctx, data) {
  const {areas,candidates,trace,fov} = data.layers;
  ctx.fillStyle = colors.trace;
  for (const [x,y,n] of trace) ctx.fillRect(x-.5,y-.5,n,1.5);
  ctx.lineWidth = 1.2;
  ctx.strokeStyle = '#ffbe47';
  for (const rings of [...candidates.map(c=>[c]), ...areas.map(a=>a.rings)]) {
    ctx.beginPath();
    for (const ring of rings) path(ctx,ring);
    ctx.fillStyle = '#ffbc4633';
    ctx.fill('evenodd');
    ctx.stroke();
  }
  if (data.robot) {
    ctx.strokeStyle = colors.view;
    ctx.beginPath();
    for (const ring of fov) path(ctx,ring);
    ctx.stroke();
  }
  if (!data.nav) return;
  const {route,edges,stops} = data.nav;
  for (const e of edges) {
    if (!e.a || !e.b) continue;
    const blocked = e.status === 'blocked';
    if (!blocked && !route.includes(e.id)) continue;
    ctx.save();
    ctx.strokeStyle = blocked ? colors.blocked : colors.planned;
    ctx.lineWidth = 2.7;
    ctx.setLineDash(blocked ? [] : [6,3]);
    ctx.beginPath(); ctx.moveTo(...e.a); ctx.lineTo(...e.b); ctx.stroke();
    const dx=e.b[0]-e.a[0], dy=e.b[1]-e.a[1];
    ctx.translate(e.a[0]+dx*.65,e.a[1]+dy*.65);
    ctx.rotate(Math.atan2(dy,dx)); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(-4,-5); ctx.lineTo(2,0); ctx.lineTo(-4,5); ctx.stroke();
    ctx.restore();
  }
  for (const {point,stop} of stops) if (point) {
    ctx.fillStyle = '#ffcb6b'; ctx.beginPath(); ctx.arc(...point,5,0,2*Math.PI); ctx.fill();
    ctx.font='bold 10px monospace'; ctx.fillText(stop,point[0]+8,point[1]+3);
  }
}

function threeScene(T, canvas, floor, marks) {
  const renderer = new T.WebGLRenderer({canvas,alpha:true,antialias:true});
  const scene = new T.Scene(), camera = new T.OrthographicCamera(-1,1,1,-1,.1,3000);
  const base = new T.Group();
  scene.add(base);
  const plane = new T.PlaneGeometry(560,560);
  function sheet(source,z) {
    const map = new T.CanvasTexture(source);
    map.colorSpace = T.SRGBColorSpace;
    map.generateMipmaps = false;
    map.minFilter = map.magFilter = T.NearestFilter;
    const mesh = new T.Mesh(plane,new T.MeshBasicMaterial({map,transparent:true,depthWrite:false}));
    mesh.position.z=z; mesh.renderOrder=z;
    base.add(mesh);
    return map;
  }
  const ground = sheet(floor,0), details = sheet(marks,1);
  const box = new T.BoxGeometry(), robot = new T.Group(), matrix = new T.Matrix4();
  const ink = new T.InstancedMesh(box,new T.MeshBasicMaterial({color:0x090d10}),560*280);
  ink.frustumCulled = false;
  ink.count = 0;
  base.add(ink,robot);
  function part(color,x,y,z,w,d,h) {
    const mesh = new T.Mesh(box,new T.MeshStandardMaterial({color}));
    mesh.position.set(x,y,z); mesh.scale.set(w,d,h);
    robot.add(mesh);
  }
  part(0x33cefc,0,0,4,11,18,6);
  for (const dir of [-1,1]) part(0x314e63,dir*7,0,3,4,20,6);
  part(0xeeeeff,0,7,8,9,3,3);
  const arrow = new T.Mesh(new T.ConeGeometry(4,8,4),new T.MeshBasicMaterial({color:0x82ffe4}));
  arrow.position.set(0,15,4); robot.add(arrow);
  scene.add(new T.HemisphereLight(0xffffff,0xa0c7ea,2));
  const light = new T.DirectionalLight(0xffffff,2);
  light.position.set(-100,50,200); scene.add(light);
  return (data,w,h,scale,x,y,changed)=>{
    if (canvas.width!==w || canvas.height!==h) renderer.setSize(w,h,false);
    Object.assign(camera,{left:-w/2/scale,right:w/2/scale,top:h/2/scale,bottom:-h/2/scale});
    camera.position.set(0,-1000*Math.sqrt(1-tilt**2),1000*tilt);
    camera.lookAt(0,0,0); camera.updateProjectionMatrix();
    base.position.set(x/scale,-y/scale/tilt,0);
    if (changed) {
      ground.needsUpdate = details.needsUpdate = true;
      ink.count = data.layers.ink.length;
      data.layers.ink.forEach(([left,row,n],i)=>{
        matrix.makeScale(n,1,.6).setPosition(left+(n-1)/2-mid,mid-row,.3);
        ink.setMatrixAt(i,matrix);
      });
      ink.instanceMatrix.clearUpdateRanges();
      if (ink.count) {
        ink.instanceMatrix.addUpdateRange(0,ink.count*16);
        ink.instanceMatrix.needsUpdate=true;
      }
    }
    robot.visible=!!data.robot;
    if (robot.visible) {
      robot.position.set(data.robot[0]-mid,mid-data.robot[1],1);
      robot.rotation.z=data.robot[2];
    }
    renderer.render(scene,camera);
  };
}

export async function scene(canvas, three, select) {
  const sheet = size => {
    const c=document.createElement('canvas'); c.width=c.height=size; return c;
  };
  const floor=sheet(560), marks=sheet(1120);
  const f=floor.getContext('2d'), m=marks.getContext('2d');
  let render, data, zoom=1, dx=0, dy=0, scale, drag;
  if (three) {
    const T=await import('/three.module.js');
    render=threeScene(T,canvas,floor,marks);
  }
  const ctx=render ? null : canvas.getContext('2d');
  function draw(changed=false) {
    if (!data) return;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    scale=Math.min(w/590,h/520)*zoom;
    if (render) return render(data,w,h,scale,dx,dy,changed);
    canvas.width=w; canvas.height=h;
    ctx.translate(w/2+dx,h/2+dy); ctx.scale(scale,scale*tilt); ctx.translate(-mid,-mid);
    ctx.imageSmoothingEnabled=false;
    ctx.drawImage(floor,-.5,-.5);
    ctx.fillStyle='#090d10';
    for (const [x,y,n] of data.layers.ink) ctx.fillRect(x-.5,y-.5,n,1);
    ctx.drawImage(marks,-.5,-.5,560,560);
    if (data.robot) {
      const [x,y,yaw]=data.robot;
      ctx.translate(x,y); ctx.rotate(-yaw);
      ctx.fillStyle='#334b61'; ctx.fillRect(-9,-10,18,20);
      ctx.fillStyle='#42daff'; ctx.fillRect(-5,-8,10,16);
      ctx.fillStyle='#cafff3'; ctx.beginPath(); path(ctx,[[0,-19],[-5,-11],[5,-11]]); ctx.fill();
    }
  }
  canvas.onpointerdown=e=>{drag=[e.offsetX,e.offsetY,dx,dy]; canvas.setPointerCapture(e.pointerId)};
  canvas.onpointermove=e=>{
    if (drag) {dx=drag[2]+e.offsetX-drag[0]; dy=drag[3]+e.offsetY-drag[1]; draw()}
  };
  canvas.onpointercancel=()=>drag=null;
  canvas.onpointerup=e=>{
    if (drag && Math.hypot(dx-drag[2],dy-drag[3])<4) {
      for (const n of data.nav?.stops||[]) if (n.point) {
        const x=canvas.width/2+dx+(n.point[0]-mid)*scale;
        const y=canvas.height/2+dy+(n.point[1]-mid)*scale*tilt;
        if (Math.hypot(e.offsetX-x,e.offsetY-y)<12) {select(n.stop);break}
      }
    }
    drag=null;
  };
  new ResizeObserver(()=>draw()).observe(canvas);
  return {
    name:render?'Three.js · WebGL2':'Canvas 2D · 대체 화면',
    zoom(factor) {
      zoom=factor?Math.max(.65,Math.min(6,zoom*factor)):1;
      if (!factor) dx=dy=0;
      draw();
    },
    async update(next) {
      if (!next.layers) next.layers=data.layers;
      if (next.layers!==data?.layers) {
        const img = new Image();
        img.src='data:image/png;base64,'+next.layers.texture;
        await img.decode();
        f.clearRect(0,0,560,560);
        f.strokeStyle='#44647b55'; f.lineWidth=.7;
        for (let i=0;i<=12;i++) {
          const p=560*i/12;
          f.beginPath(); f.moveTo(0,p); f.lineTo(560,p); f.moveTo(p,0); f.lineTo(p,560); f.stroke();
        }
        f.drawImage(img,0,0);
      }
      m.setTransform(2,0,0,2,1,1); m.clearRect(-1,-1,562,562);
      overlays(m,next);
      data=next; draw(true);
    }
  };
}
