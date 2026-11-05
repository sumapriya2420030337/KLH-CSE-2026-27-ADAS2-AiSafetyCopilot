const $ = (id) => document.getElementById(id);
const input = $('videoInput'), preview = $('preview'), analyze = $('analyzeBtn'), dropzone = $('dropzone');
let selectedFile = null, currentJob = null, frames = [];
const MAX_UPLOAD_BYTES=2048*1024*1024;

async function health(){try{const r=await fetch('/health',{cache:'no-store'});if(r.ok){$('apiStatus').className='status online';$('apiStatus').innerHTML='<span></span>Backend online';return true}}catch(e){/* handled below */}$('apiStatus').className='status';$('apiStatus').innerHTML='<span></span>Backend offline';return false}
health(); setInterval(health,15000);

function selectFile(file){
  if(!file)return;
  if(!file.type.startsWith('video/')&&!/\.(mp4|avi|mov|mkv)$/i.test(file.name)){showError('Unsupported file. Choose an MP4, AVI, MOV, or MKV video.');analyze.disabled=true;return}
  if(file.size>MAX_UPLOAD_BYTES){showError(`The selected file is ${(file.size/1048576).toFixed(1)} MB. The dashboard limit is 2048 MB.`);analyze.disabled=true;return}
  if(selectedFile!==file)clearDisplayedResults();
  $('errorBox').hidden=true;selectedFile=file;preview.src=URL.createObjectURL(file);preview.hidden=false;preview.load();$('fileMeta').textContent=`${file.name} · ${(file.size/1048576).toFixed(1)} MB`;$('dropzone').querySelector('strong').textContent=file.name;analyze.disabled=false;
}
input.addEventListener('change',()=>selectFile(input.files[0]));
dropzone.addEventListener('dragover',e=>{e.preventDefault();dropzone.classList.add('drag')});
dropzone.addEventListener('dragleave',()=>dropzone.classList.remove('drag'));
dropzone.addEventListener('drop',e=>{e.preventDefault();dropzone.classList.remove('drag');selectFile(e.dataTransfer.files[0])});

async function readApiError(response){
  const body=await response.text();try{const parsed=JSON.parse(body);return parsed.detail||JSON.stringify(parsed)}catch(e){return body||`HTTP ${response.status} ${response.statusText}`}
}
analyze.addEventListener('click',async()=>{
  if(!selectedFile)return;
  clearDisplayedResults();
  $('results').hidden=true;
  if(!(await health())){showError('The backend is not running. Start it with: .\\.venv\\Scripts\\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000');analyze.disabled=false;return}
  analyze.disabled=true;$('progressEmpty').hidden=true;$('progressActive').hidden=false;$('errorBox').hidden=true;$('results').hidden=true;$('progressPercent').textContent='0%';
  const data=new FormData();data.append('file',selectedFile,selectedFile.name);
  try{const response=await fetch('/api/jobs',{method:'POST',body:data});if(!response.ok)throw new Error(await readApiError(response));const result=await response.json();currentJob=result.job_id;poll(result.job_id)}
  catch(error){const reason=error instanceof TypeError?'Connection lost or upload failed while contacting http://127.0.0.1:8000. Confirm the backend is running and try again.':error.message;showError(reason);analyze.disabled=false}
});
function showError(message){$('errorBox').hidden=false;$('errorBox').textContent=message;$('jobBadge').textContent='Error';$('jobBadge').className='badge idle'}
function clearDisplayedResults(){
  frames=[];currentJob=null;currentJobMeta=null;
  $('results').hidden=true;document.body.classList.remove('has-results');
  $('detectionCount').textContent='—';$('trackCount').textContent='—';$('predictionCount').textContent='—';$('videoFps').textContent='—';
  $('timeline').value='0';$('timelineTime').textContent='0.00 s';$('playbackMapping').textContent='Waiting for annotated video metadata.';
  $('progressEmpty').hidden=false;$('progressActive').hidden=true;$('jobBadge').textContent='Idle';$('jobBadge').className='badge idle';
  const video=$('outputVideo');
  video.pause();video.removeAttribute('src');video.load();
  $('trajectoryCanvas').getContext('2d').clearRect(0,0,$('trajectoryCanvas').width,$('trajectoryCanvas').height);
  $('frameSummary').textContent='No frame selected.';
  $('objectiveStatus').replaceChildren();
  $('safetyAssessment').dataset.riskState='unavailable';
  $('safetyAssessment').innerHTML='<div class="xai-api-missing" role="status"><h4>NO ASSESSMENT SELECTED</h4><p>Choose and analyze a video to view frame-aligned safety evidence.</p></div>';
}
async function poll(id){
  try{const response=await fetch(`/api/jobs/${id}`,{cache:'no-store'});if(currentJob!==id)return;if(!response.ok){showError(await readApiError(response));analyze.disabled=false;return}const job=await response.json();if(currentJob!==id)return;renderProgress(job);
  if(job.status==='complete'){try{await loadResults(job)}catch(error){if(currentJob!==id)return;showError(error.message||'Results were not available. Please retry the analysis.');}if(currentJob!==id)return;analyze.disabled=false;return}if(job.status==='error'){showError(job.error||'The backend could not process this video. Verify that it is a readable supported video.');analyze.disabled=false;return}setTimeout(()=>poll(id),700);}
  catch(error){if(currentJob!==id)return;showError('Could not read job status. Confirm that http://127.0.0.1:8000 is reachable and refresh the page.');analyze.disabled=false}
}
function renderProgress(job){
  const percent=Number(job.percent||0);$('progressBar').style.width=`${percent}%`;$('progressPercent').textContent=`${percent.toFixed(1)}%`;$('progressStage').textContent=job.stage;$('processedFrames').textContent=job.processed_frames||0;$('videoTimestamp').textContent=`${Number(job.timestamp||0).toFixed(2)} s`;$('sourceFrame').textContent=job.source_frame||0;$('jobBadge').textContent=job.status==='processing'?'Processing':job.status;$('jobBadge').className=`badge ${job.status==='complete'?'complete':'running'}`;
}
async function loadResults(job){
  if(currentJob!==job.job_id)return;
  renderProgress(job);const response=await fetch(`/api/jobs/${job.job_id}/results`,{cache:'no-store'});if(!response.ok)throw new Error(await readApiError(response));frames=await response.json();
  if(currentJob!==job.job_id)return;
  currentJobMeta={effective_fps:Number(job.fps)/5};
  $('results').hidden=false;document.body.classList.add('has-results');$('detectionCount').textContent=job.detection_count;$('trackCount').textContent=job.track_count;$('predictionCount').textContent=job.prediction_count;$('videoFps').textContent=Number(job.fps).toFixed(1);
  $('playbackMapping').textContent=`Output timeline: ${frames.length} processed observations at ${(Number(job.fps)/5).toFixed(3)} frames/s; source timeline: ${Number(job.fps).toFixed(3)} source FPS.`;
  const video=$('outputVideo'); setupOutputVideo();
  video.onerror=null;
  video.src=`/api/jobs/${job.job_id}/video?job=${job.job_id}&v=${Date.now()}`;
  renderObjectives(job);renderTimeline();$('jobBadge').textContent='Complete';$('jobBadge').className='badge complete';
}
function renderObjectives(job){
  const items=[['1 · Environmental perception',`${job.detection_count} YOLO11 COCO detection records (road users, stop signs, traffic lights); lane and drivable-area models unavailable`],['2 · Tracking & prediction',`${job.track_count} ByteTrack IDs; ${job.prediction_count} constant-velocity prediction frames`],['3 · Collision risk',job.risk_status],['4 · Explainable safety advice','Deterministic evidence-grounded explanations; Groq is optional']];
  $('objectiveStatus').innerHTML=items.map(([name,value])=>`<div class="objective-status-row"><span>${name}</span><span>${value}</span></div>`).join('');
}
let videoTimelineHandlersInstalled=false;
let videoFrameHandlersInstalled=false;
let explorerSeeking=false;

function outputTime(frame){
  if(Number.isFinite(frame.output_timestamp)) return Number(frame.output_timestamp);
  const index=Number.isFinite(frame.output_frame_index)?Number(frame.output_frame_index):frames.indexOf(frame);
  return index / Math.max(1, Number(currentJobMeta?.effective_fps || 6));
}
let currentJobMeta=null;
function frameAtOutputTime(time){
  if(!frames.length) return null;
  let nearest=frames[0]; let distance=Infinity;
  frames.forEach((frame)=>{const candidate=Math.abs(outputTime(frame)-time);if(candidate<distance){distance=candidate;nearest=frame;}});
  if(distance>0.34) return null;
  return nearest;
}
function setupOutputVideo(){
  const video=$('outputVideo');
  if(videoFrameHandlersInstalled) return;
  videoFrameHandlersInstalled=true;
  const sync=()=>syncExplorerToVideo();
  video.addEventListener('loadedmetadata',()=>{configureTimeline(video.duration);sync();});
  video.addEventListener('durationchange',()=>configureTimeline(video.duration));
  video.addEventListener('timeupdate',sync);
  video.addEventListener('seeked',sync);
  video.addEventListener('ended',()=>sync());
  video.addEventListener('error',()=>showError(`Annotated video playback failed (${video.error?.code || 'unknown codec error'}). Verify the MP4 endpoint and browser codec support.`));
}
function configureTimeline(duration){
  const timeline=$('timeline'); timeline.max=Math.max(0,Number.isFinite(duration)?duration:0); timeline.step='0.01';
  if(!Number.isFinite(duration)||duration<=0) $('timelineTime').textContent='Video duration unavailable';
}
function syncExplorerToVideo(){
  const video=$('outputVideo'); const timeline=$('timeline'); const time=Number(video.currentTime||0);
  if(!Number.isFinite(time)||Number.isFinite(video.duration)&&time>video.duration) return;
  timeline.value=String(time); $('timelineTime').textContent=`${time.toFixed(2)} s · playback`;
  const frame=frameAtOutputTime(time);
  if(frame) renderObservation(frame,false);
  else renderMissingObservation(time);
}
function renderTimeline(){
  const timeline=$('timeline');
  configureTimeline($('outputVideo').duration);
  if(!videoTimelineHandlersInstalled){
    videoTimelineHandlersInstalled=true;
    timeline.oninput=()=>{
      if(!frames.length)return;
      explorerSeeking=true;
      const time=Number(timeline.value); $('outputVideo').currentTime=Math.min(Math.max(0,time),$('outputVideo').duration||time);
      const frame=frameAtOutputTime(time); if(frame) renderObservation(frame,false); else renderMissingObservation(time);
      setTimeout(()=>explorerSeeking=false,0);
    };
  }
  setupOutputVideo(); showFrame(0);
}
function showFrame(index){
  const frame=frames[index]; if(frame) renderObservation(frame,true); else renderMissingObservation(0);
}
function renderMissingObservation(outputTimeValue){
  $('frameSummary').innerHTML=`<strong>No corresponding analysis record</strong><br>Annotated playback time: ${Number(outputTimeValue).toFixed(3)} s. The observation list is sparse and no processed frame was mapped near this time.`;
  $('safetyAssessment').dataset.riskState='unavailable';
  $('safetyAssessment').innerHTML=`<div class="xai-api-missing"><h4>COLLISION RISK UNAVAILABLE</h4><p>No frame assessment or recommendation is associated with playback time ${Number(outputTimeValue).toFixed(3)} s. No action is inferred for an observation that does not exist.</p></div>`;
  $('trajectoryCanvas').getContext('2d').clearRect(0,0,$('trajectoryCanvas').width,$('trajectoryCanvas').height);
}
function renderObservation(frame,seekVideo){
  const objects=frame.tracked_objects||[]; const predictions=frame.predictions||[];
  renderFrameSafety(frame);
  $('timelineTime').textContent=`${Number(outputTime(frame)).toFixed(2)} s · playback / source ${Number(frame.timestamp).toFixed(3)} s`;
  $('timeline').value=String(outputTime(frame));
  const escapeHtml=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const detections=objects.map(o=>{
    const velocity=Array.isArray(o.velocity)?` · motion (${o.velocity.map(value=>Number(value).toFixed(1)).join(', ')}) ${escapeHtml(o.speed_unit||'')}`:'';
    const name=o.class||o.class_name||'object';
    return `Track ${escapeHtml(o.track_id)} · ${escapeHtml(name)} · ${Number.isFinite(o.confidence)?(o.confidence*100).toFixed(0)+'%':'confidence unavailable'}${velocity}`;
  }).join('<br>')||'No tracks in this observation';
  const status=frame.risk_assessment?.advice?.prediction_status;
  const predictionReason={
    insufficient_tracking_history:'No prediction: the track has not accumulated the predictor’s minimum history.',
    no_prediction_record:'The backend reports that no prediction record was emitted for this observation.',
    no_tracked_object_prediction:'The backend reports that no tracked-object prediction is available for this observation.'
  }[status];
  const predictionHtml=predictions.length?predictions.map(prediction=>renderPrediction(prediction,objects)).join('<hr>'):`<strong>No prediction record for this observation.</strong>${predictionReason?`<br>${escapeHtml(predictionReason)}`:'<br>The backend did not report a reason.'}`;
  $('frameSummary').innerHTML=`<strong>Output frame ${escapeHtml(frame.output_frame_index ?? frames.indexOf(frame))}</strong> · playback ${Number(outputTime(frame)).toFixed(3)} s<br><strong>Source frame ${escapeHtml(frame.frame_id)}</strong> · source timestamp ${Number(frame.timestamp).toFixed(3)} s<br><br><strong>Detections / tracks (${objects.length})</strong><br>${detections}<br><br><strong>Predictions (${predictions.length})</strong><br>${predictionHtml}`;
  drawPredictions(predictions);
  if(seekVideo && !$('outputVideo').seeking && Number.isFinite($('outputVideo').duration)) $('outputVideo').currentTime=Math.min(outputTime(frame),$('outputVideo').duration);
}
function renderPrediction(prediction,objects=[]){
  const escapeHtml=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const object=objects.find(item=>item.track_id===prediction.track_id);
  const objectClass=object?.class||object?.class_name||'class unavailable';
  const points=(prediction.predicted_trajectory||[]).map(p=>`(${Number(p.x).toFixed(1)}, ${Number(p.y).toFixed(1)}) @ ${Number(p.timestamp).toFixed(3)} s`).join('<br>');
  const fallbackPoints=(prediction.predicted_positions||[]).map(point=>`(${Number(point[0]).toFixed(1)}, ${Number(point[1]).toFixed(1)})`).join('<br>');
  const horizon=Number.isFinite(prediction.horizon_seconds)?`${Number(prediction.horizon_seconds).toFixed(3)} s`:'unavailable';
  const timestamp=Number.isFinite(prediction.observation_timestamp)?`${Number(prediction.observation_timestamp).toFixed(3)} s`:'unavailable';
  return `<strong>Track ${escapeHtml(prediction.track_id)} · ${escapeHtml(objectClass)}</strong> · ${escapeHtml(prediction.method||'method unavailable')}<br>Horizon: ${horizon} · units: ${escapeHtml(prediction.coordinate_units||'units unavailable')}<br>Observation: source frame ${escapeHtml(prediction.observation_frame_id??'unavailable')}, ${timestamp}<br>${points||fallbackPoints||'No predicted points supplied.'}`;
}
function drawPredictions(predictions){
  const canvas=$('trajectoryCanvas'),video=$('outputVideo');
  canvas.width=Math.max(1,video.parentElement.clientWidth); canvas.height=Math.max(1,video.parentElement.clientHeight);
  const context=canvas.getContext('2d'); context.clearRect(0,0,canvas.width,canvas.height);
  if(!predictions.length||!video.videoWidth||!video.videoHeight)return;
  const scale=Math.min(canvas.width/video.videoWidth,canvas.height/video.videoHeight);
  const offsetX=(canvas.width-video.videoWidth*scale)/2,offsetY=(canvas.height-video.videoHeight*scale)/2;
  predictions.forEach((prediction,index)=>{
    const points=prediction.predicted_trajectory||[]; if(points.length<1)return;
    context.beginPath();context.strokeStyle=index%2?'#ff9f43':'#5ed6d0';context.lineWidth=3;
    points.forEach((point,i)=>{const x=offsetX+point.x*scale,y=offsetY+point.y*scale;i?context.lineTo(x,y):context.moveTo(x,y);});context.stroke();
    const last=points.at(-1);context.fillStyle=context.strokeStyle;context.beginPath();context.arc(offsetX+last.x*scale,offsetY+last.y*scale,5,0,Math.PI*2);context.fill();
  });
}
function renderFrameSafety(frame){
  const container=$('safetyAssessment');
  const assessment=frame?.risk_assessment;
  const advice=assessment&&typeof assessment==='object'?assessment.advice:null;
  const escapeHtml=value=>String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const listHtml=(items,render)=>Array.isArray(items)&&items.length?items.map(render).join('<br>'):'None available for this observation.';
  if(!advice||typeof advice!=='object'){
    container.dataset.riskState='unavailable';
    const frameReference=Number.isInteger(frame?.frame_id)?`Source frame ${frame.frame_id}`:'Source frame unavailable';
    const sourceTime=Number.isFinite(frame?.timestamp)?` · ${Number(frame.timestamp).toFixed(3)} s`:'';
    container.innerHTML=`<div class="xai-api-missing" role="status"><h4>SAFETY ASSESSMENT DATA MISSING</h4><p>The API response for this selected observation does not include <code>risk_assessment.advice</code>. No recommendation or risk level is inferred in the browser.</p><p>${frameReference}${sourceTime}</p></div>`;
    return;
  }

  const assessmentRisk=typeof assessment.risk_level==='string'?assessment.risk_level:null;
  const adviceRisk=typeof advice.assessment_risk_level==='string'?advice.assessment_risk_level:null;
  const riskValue=(adviceRisk||assessmentRisk||advice.risk_level||'').trim().toUpperCase();
  const statusValue=String(advice.assessment_status||advice.status||assessment.status||'').toLowerCase();
  let riskState='unknown';
  if(riskValue.includes('INSUFFICIENT')||statusValue==='unavailable'||statusValue==='uncertain'||assessment.available===false){
    riskState='insufficient';
  }else if(riskValue==='LOW'||riskValue==='SAFE'){
    riskState='low';
  }else if(riskValue==='MODERATE'||riskValue==='CAUTION'){
    riskState='moderate';
  }else if(riskValue==='HIGH'||riskValue==='DANGER'||riskValue==='CRITICAL'){
    riskState='high';
  }
  container.dataset.riskState=riskState;
  const action=typeof advice.recommended_action==='string'&&advice.recommended_action.trim()?advice.recommended_action:'Action not provided by API.';
  const reason=typeof advice.reason==='string'&&advice.reason.trim()?advice.reason:null;
  const explanation=typeof advice.explanation==='string'&&advice.explanation.trim()?advice.explanation:null;
  const statusLabel=riskState==='insufficient'?'COLLISION RISK UNAVAILABLE — INSUFFICIENT EVIDENCE':(riskValue||'ASSESSMENT STATUS UNAVAILABLE');
  const statusNote=riskState==='insufficient'?'<p class="risk-status-note">The available evidence does not support a reliable collision-risk classification.</p>':(assessment.physical_risk_available===false?'<p class="risk-status-note">Image-space visual screening only; physical distance and TTC are not calibrated.</p>':'');
  const objectEvidence=listHtml(advice.object_evidence,item=>{
    const label=item.class||item.class_name||'tracked object';
    const box=Array.isArray(item.bbox)?` · bounding box [${item.bbox.map(value=>Number(value).toFixed(1)).join(', ')}] px`:'';
    const confidence=Number.isFinite(item.confidence)?` · confidence ${(item.confidence*100).toFixed(1)}%`:'';
    return `${escapeHtml(label)} (ID: ${escapeHtml(item.track_id)})${box}${confidence}`;
  });
  const motionEvidence=listHtml(advice.motion_evidence,item=>{
    const position=Array.isArray(item.center)?`position (${item.center.map(value=>Number(value).toFixed(1)).join(', ')}) px`:'position unavailable';
    const velocity=Array.isArray(item.velocity)?`velocity (${item.velocity.map(value=>Number(value).toFixed(2)).join(', ')}) ${escapeHtml(item.speed_unit||'')}`:'velocity unavailable';
    const history=Array.isArray(item.trajectory_history)?` · ${item.trajectory_history.length} timestamped history point(s)`:'';
    return `Track ${escapeHtml(item.track_id)} at ${Number.isFinite(item.timestamp)?Number(item.timestamp).toFixed(3)+' s':'time unavailable'}: ${position}; ${velocity}${history}`;
  });
  const trajectoryEvidence=listHtml(advice.trajectory_evidence,item=>{
    const points=(Array.isArray(item.predicted_trajectory)?item.predicted_trajectory:[]).map(point=>`(${Number(point.x).toFixed(1)}, ${Number(point.y).toFixed(1)}) @ ${Number(point.timestamp).toFixed(3)} s`).join('; ')||'no points supplied';
    return `Track ${escapeHtml(item.track_id)} · ${escapeHtml(item.method||'method unavailable')} · horizon ${Number.isFinite(item.horizon_seconds)?Number(item.horizon_seconds).toFixed(2)+' s':'unavailable'} · ${escapeHtml(item.coordinate_units||'units unavailable')} · observation frame ${escapeHtml(item.observation_frame_id??'unavailable')}: ${points}`;
  });
  const conflicts=listHtml(advice.evidence,item=>{
    if(Number.isInteger(item.track_id)){
      const label=item.class||item.class_name||'tracked road user';
      const overlap=item.current_corridor_overlap?'overlaps the approximate corridor':'predicted to enter the approximate corridor';
      const confidence=Number.isFinite(item.confidence)?` · confidence ${(item.confidence*100).toFixed(1)}%`:'';
      const freshness=item.status==='occluded'?` · last seen ${Number.isFinite(item.evidence_age_seconds)?Number(item.evidence_age_seconds).toFixed(2)+' s':'recently'} ago`:'';
      return `${escapeHtml(label)} (ID: ${escapeHtml(item.track_id)}) · ${escapeHtml(item.risk_level||'risk unavailable')} · ${overlap}${confidence}${freshness}`;
    }
    const distance=Number.isFinite(item.distance_px)?` · ${Number(item.distance_px).toFixed(2)} px`:'';
    const time=Number.isFinite(item.timestamp)?` @ ${Number(item.timestamp).toFixed(3)} s`:'';
    return `Predicted paths for tracks ${escapeHtml(item.track_a??'?')} and ${escapeHtml(item.track_b??'?')}${distance}${time}`;
  });
  const uncertainties=listHtml(advice.uncertainty,item=>escapeHtml(item));
  const unavailable=listHtml(advice.unavailable_evidence||advice.missing_evidence,item=>escapeHtml(item));
  const riskFactors=listHtml(advice.risk_factors,item=>escapeHtml(item));
  const predictionStatus={
    insufficient_tracking_history:'No prediction: the track has not accumulated the predictor’s minimum history.',
    no_prediction_record:'No prediction record was emitted for this observation.',
    no_tracked_object_prediction:'No tracked-object prediction is available for this observation.',
    available:'Prediction record(s) are available for this observation.'
  }[advice.prediction_status]||'Prediction availability was not reported.';
  const frameMatches=advice.frame_id===frame.frame_id;
  const timestampMatches=Number.isFinite(advice.timestamp)&&Number.isFinite(frame.timestamp)&&Math.abs(advice.timestamp-frame.timestamp)<0.002;
  if(!frameMatches||!timestampMatches){
    container.dataset.riskState='unavailable';
    container.innerHTML=`<div class="xai-api-missing" role="status"><h4>ASSESSMENT DOES NOT MATCH THIS OBSERVATION</h4><p>The API assessment references source frame ${escapeHtml(advice.frame_id??'unavailable')} at ${Number.isFinite(advice.timestamp)?Number(advice.timestamp).toFixed(3)+' s':'an unavailable time'}, but the selected observation is source frame ${escapeHtml(frame.frame_id??'unavailable')} at ${Number.isFinite(frame.timestamp)?Number(frame.timestamp).toFixed(3)+' s':'an unavailable time'}. The assessment is withheld to prevent stale or misaligned advice.</p></div>`;
    return;
  }
  const whyContent=`<p>${escapeHtml(reason||explanation||'No explanation was supplied by the backend.')}</p>`;
  const frameReference=`Source frame ${escapeHtml(advice.frame_id??frame.frame_id??'unavailable')} · ${Number.isFinite(advice.timestamp)?Number(advice.timestamp).toFixed(3):'time unavailable'} s`;
  container.innerHTML=`<div class="safety-xai" data-risk-state="${riskState}" aria-live="polite"><section class="recommended-action-card" aria-labelledby="recommendedActionHeading"><h4 id="recommendedActionHeading">RECOMMENDED ACTION</h4><p class="recommended-action-text">${escapeHtml(action)}</p>${statusNote}</section><div class="risk-status-row"><span class="risk-status-indicator">${escapeHtml(statusLabel)}</span><span class="risk-assessment-mode">${escapeHtml(advice.assessment_mode||assessment.mode||'mode unavailable')}</span></div><section class="xai-section xai-why"><h4>WHY THIS ACTION?</h4>${whyContent}</section><details class="xai-details"><summary>Supporting evidence &amp; uncertainty</summary><section class="xai-section"><h5>Supporting evidence</h5><dl class="xai-evidence-grid"><div><dt>Risk factors</dt><dd>${riskFactors}</dd></div><div><dt>Tracked objects</dt><dd>${objectEvidence}</dd></div><div><dt>Observed motion</dt><dd>${motionEvidence}</dd></div><div><dt>Predicted trajectories</dt><dd>${trajectoryEvidence}</dd></div><div><dt>Prediction status</dt><dd>${escapeHtml(predictionStatus)}</dd></div><div><dt>Potential hazards / conflicts</dt><dd>${conflicts}</dd></div><div><dt>Full explanation</dt><dd>${escapeHtml(explanation||'No additional explanation was supplied.')}</dd></div></dl></section><section class="xai-section xai-limitations"><h5>Uncertainty &amp; missing evidence</h5><dl class="xai-evidence-grid"><div><dt>Uncertainty</dt><dd>${uncertainties}</dd></div><div><dt>Unavailable evidence</dt><dd>${unavailable}</dd></div></dl></section></details><p class="xai-frame-reference">${frameReference}</p></div>`;
}
window.addEventListener('resize',()=>{const frame=frameAtOutputTime($('outputVideo').currentTime||0);drawPredictions(frame?.predictions||[]);});
$('downloadJson').addEventListener('click',()=>{if(currentJob)window.open(`/api/jobs/${currentJob}/download/json`) });
