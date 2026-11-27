'use strict';
const $=s=>document.querySelector(s);
const player=$('#task-video');let clips=[],selected=0;
function selectClip(index,focus=false){
 selected=index;const c=clips[index];player.pause();player.src=c.video;player.poster=c.poster;player.setAttribute('aria-label',c.title+'仿真回放');player.load();
 $('#task-title').textContent=c.title;$('#task-desc').textContent=c.description;$('#task-note').textContent=c.note;$('#video-badge').textContent=c.badge;
 document.querySelectorAll('.task-tab').forEach((b,i)=>{b.setAttribute('aria-selected',String(i===index));b.tabIndex=i===index?0:-1;if(focus&&i===index)b.focus();});
 $('#status').textContent='已选择'+c.title+'，点击视频播放。';
}
fetch('./media-manifest.json').then(r=>{if(!r.ok)throw Error('manifest unavailable');return r.json();}).then(data=>{
 clips=data.videos;
 clips.forEach((c,i)=>{const button=document.createElement('button');button.className='task-tab';button.setAttribute('role','tab');button.setAttribute('aria-controls','task-video');button.setAttribute('aria-selected',String(i===0));button.tabIndex=i===0?0:-1;
 const strong=document.createElement('strong');strong.textContent=c.title;button.append(strong);
 button.addEventListener('click',()=>selectClip(i));button.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();selectClip(e.key==='Home'?0:e.key==='End'?clips.length-1:(selected+(e.key==='ArrowRight'?1:-1)+clips.length)%clips.length,true);}});$('#task-tabs').append(button);});
 const requested=new URLSearchParams(location.search).get('task');const index=clips.findIndex(c=>c.id===requested);if(index>=0)selectClip(index);
}).catch(()=>{$('#status').textContent='任务列表加载失败，篮球视频仍可播放。';});
const dialog=$('#workbench-dialog');$('#open-workbench').addEventListener('click',()=>dialog.showModal());$('#close-workbench').addEventListener('click',()=>dialog.close());dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
$('#copy-install').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('#install-command').textContent);$('#copy-install').textContent='已复制';setTimeout(()=>{$('#copy-install').textContent='复制命令';},2000);}catch{$('#status').textContent='请手动选中命令复制。';}});
// Public page performs only same-origin static asset requests. No local backend,
// model account, SSH connection, GPU execution or simulated tool execution.

let recordSteps=[],recordIndex=0;
function showRecord(index){recordIndex=index;const step=recordSteps[index];$('#record-position').textContent=(index+1)+' / '+recordSteps.length+' · 历史记录';$('#record-title').textContent=step.title;$('#record-text').textContent=step.text;document.querySelectorAll('#record-tabs button').forEach((b,i)=>{b.classList.toggle('active',i===index);b.setAttribute('aria-current',String(i===index));});$('#record-prev').disabled=index===0;$('#record-next').disabled=index===recordSteps.length-1;}
fetch('./basketball-record.json').then(r=>{if(!r.ok)throw Error('record unavailable');return r.json();}).then(record=>{recordSteps=record.stages;recordSteps.forEach((step,i)=>{const b=document.createElement('button');b.textContent=String(i+1).padStart(2,'0')+'  '+step.title;b.onclick=()=>showRecord(i);$('#record-tabs').append(b);});showRecord(0);}).catch(()=>{$('#record-title').textContent='记录加载失败，请查看仓库中的验收报告。';});
$('#record-prev').onclick=()=>{if(recordSteps.length)showRecord(Math.max(0,recordIndex-1));};$('#record-next').onclick=()=>{if(recordSteps.length)showRecord(Math.min(recordSteps.length-1,recordIndex+1));};
