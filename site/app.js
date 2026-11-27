'use strict';
const $=s=>document.querySelector(s);
const repository='https://github.com/jmtan25/microduck-agent-rl-lab';
const hero=$('#hero-video'),pause=$('#hero-toggle');
function updateHeroButton(){pause.textContent=hero.paused?'播放':'暂停';pause.setAttribute('aria-label',hero.paused?'播放封面视频':'暂停封面视频');}
if(matchMedia('(prefers-reduced-motion: reduce)').matches){hero.autoplay=false;hero.pause();}
pause.addEventListener('click',()=>{if(hero.paused)hero.play().catch(()=>{});else hero.pause();});
hero.addEventListener('play',updateHeroButton);hero.addEventListener('pause',updateHeroButton);updateHeroButton();
let manuallyPaused=false;pause.addEventListener('click',()=>{manuallyPaused=hero.paused;});
new IntersectionObserver(entries=>{for(const e of entries){if(!e.isIntersecting)hero.pause();else if(!manuallyPaused&&!matchMedia('(prefers-reduced-motion: reduce)').matches)hero.play().catch(()=>{});}},{threshold:.15}).observe(hero);
const player=$('#task-video');let clips=[],selected=0;
function selectClip(index,focus=false){
 selected=index;const c=clips[index];player.pause();player.src=c.video;player.poster=c.poster;player.setAttribute('aria-label',c.title+'仿真回放');player.load();
 $('#task-title').textContent=c.title;$('#task-english').textContent=c.english;$('#task-desc').textContent=c.description;$('#task-note').textContent=c.note;$('#video-badge').textContent=c.badge;
 document.querySelectorAll('.task-tab').forEach((b,i)=>{b.setAttribute('aria-selected',String(i===index));b.tabIndex=i===index?0:-1;if(focus&&i===index)b.focus();});
 $('#status').textContent='已选择'+c.title+'，点击视频播放。';
}
fetch('./media-manifest.json').then(r=>{if(!r.ok)throw Error('manifest unavailable');return r.json();}).then(data=>{
 clips=data.videos;
 clips.forEach((c,i)=>{const button=document.createElement('button');button.className='task-tab';button.setAttribute('role','tab');button.setAttribute('aria-controls','task-video');button.setAttribute('aria-selected',String(i===0));button.tabIndex=i===0?0:-1;
 const strong=document.createElement('strong');strong.textContent=c.title;const sub=document.createElement('span');sub.textContent=c.english;button.append(strong,sub);
 button.addEventListener('click',()=>selectClip(i));button.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();selectClip(e.key==='Home'?0:e.key==='End'?clips.length-1:(selected+(e.key==='ArrowRight'?1:-1)+clips.length)%clips.length,true);}});$('#task-tabs').append(button);});
 const requested=new URLSearchParams(location.search).get('task');const index=clips.findIndex(c=>c.id===requested);if(index>=0)selectClip(index);
}).catch(()=>{$('#status').textContent='任务列表加载失败，篮球视频仍可播放。';});
const dialog=$('#workbench-dialog');$('#open-workbench').addEventListener('click',()=>dialog.showModal());$('#close-workbench').addEventListener('click',()=>dialog.close());dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
$('#copy-install').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('#install-command').textContent);$('#copy-install').textContent='已复制';setTimeout(()=>{$('#copy-install').textContent='复制命令';},2000);}catch{$('#status').textContent='请手动选中命令复制。';}});
// Public page performs only same-origin static asset requests. No local backend,
// model account, SSH connection, GPU execution or simulated tool execution.
