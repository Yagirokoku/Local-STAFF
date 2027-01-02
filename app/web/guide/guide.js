import {copy} from "./copy.js";

// Shared vector set. Only one scene is mounted. The words and buttons drawn
// over the desk are real localized UI labels, never text baked into a picture.
const desk = `<svg viewBox="0 0 560 208" fill="none" aria-hidden="true" class="g-desk">
  <defs>
    <g id="g-desk-mic" stroke="#214a40" stroke-linecap="round" stroke-linejoin="round">
      <path d="M184 178c0-17 1-28-13-38" stroke-width="3"/>
      <path d="M169 179q2-7 7-7h17q5 0 7 7" fill="#316957" stroke-width="2"/>
      <g transform="rotate(36 171 139)">
        <rect x="161" y="134" width="17" height="10" rx="5" fill="#244e44"/>
        <path d="M170 136v6" stroke="#92d5b5" stroke-width="2"/>
      </g>
    </g>
    <g id="g-glint" fill="#fff"><path d="M0-9Q1-1 9 0Q1 1 0 9Q-1 1-9 0Q-1-1 0-9Z"/></g>
  </defs>
  <circle cx="69" cy="168" r="146" fill="#cdece1" opacity=".72"/>
  <circle cx="506" cy="169" r="154" fill="#ffe6ab" opacity=".47"/>
  <g stroke-width="1.4" stroke="#fff" opacity=".8"><path d="M-4 39Q69 5 115 25M455 38q63-38 116-18"/></g>
  <use href="#g-glint" x="38" y="79"/><use href="#g-glint" x="524" y="55"/>
  <g class="g-colleague" stroke-linecap="round" stroke-linejoin="round">
    <g transform="translate(153 -2) scale(.68)">
      <path d="M37 193q5-44 40-52l19-4q52 3 58 54" fill="#72b29f"/>
      <path d="m84 117-2 23 19 11 14-13-9-21" fill="#bf744e"/>
      <path d="m85 120 24 12 2-4-4-14" fill="#aa6344"/>
      <path d="M71 100q-4-40 25-40t34 33l5 10-7 3q0 22-16 22c-12 0-23-9-29-17a9 9 0 0 1-12-11" fill="#d28b60"/>
      <path d="M69 109c-10-12-13-31-2-42s33-13 44-13q13 1 22-9c9 19-1 34-22 35l-15-2-5 19-9 3q-8-15-13 9Z" fill="#405d57"/>
      <path d="M80 68q8-6 27-6" stroke="#72908b" stroke-width="3"/>
      <path d="M93 101c12 18 22 6 35 10q0 19-13 20-19-1-22-30" fill="#415d58"/>
      <path d="M117 116h7" stroke="#ecd5ae" stroke-width="2.7"/>
      <path d="M112 85q4-3 8 0m-3 6v2" stroke="#273e3a" stroke-width="3"/>
      <path d="m81 134 19 15 14-16 6 8-10 15-9-6-10 6-15-15Z" fill="#f9fffd"/>
      <path d="M74 143l15 33m27-32-10 32" stroke="#37796a" stroke-width="4"/>
      <rect x="84" y="169" width="26" height="18" rx="3" fill="#fafff8"/>
      <path d="M93 173h8" stroke="#2c7969" stroke-width="2"/>
    </g>
    <path d="M173 128h124v12H173z" fill="#d4e7dd"/>
    <path d="M173 127h124" stroke="#fff" stroke-width="4"/>
    <g class="g-far-sound">
      <path d="M270 27h39q11 0 11 11v15q0 11-11 11h-33l-11 6 2-7q-8-2-8-12V38q0-11 11-11" fill="#778d88"/>
      <path d="M270 44v4m8-9v14m8-18v22m8-17v12m8-10v8m8-6v4" stroke="white" stroke-width="3.5"/>
    </g>
    <path d="M328 46h9" stroke="#94afa3" stroke-width="2.6" stroke-dasharray="1 5"/>
    <circle cx="358" cy="46" r="18" fill="white" stroke="#d4e3dc"/>
    <path d="M347 42h5l5-5v18l-5-5h-5z" fill="#677e77"/>
    <path d="M361 43l6 6m0-6-6 6" stroke="#59766c" stroke-width="2.3"/>
  </g>
  <g class="g-staff" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="68" cy="68" r="22" fill="#204941"/>
    <path d="M61 95q-3-47 38-49q35-2 38 31l-10 28-26 27q-27-1-40-37" fill="#183f38"/>
    <path d="M84 99v28l20 23 17-23-12-5 2-22" fill="#f0ac80"/>
    <path d="M89 107q5 15 21 17l1-18" fill="#d98065"/>
    <path d="M88 79q6 2 24-16c4 9 13 11 19 12l1 10 6 9-6 4c-1 20-12 21-19 19-10-1-22-9-26-19-15 2-17-21-2-17l4 5Z" fill="#ffc69b"/>
    <path d="M85 88q-6-4-4 2m39 13q6 3 9-1" stroke="#aa5c4b" stroke-width="2"/>
    <path d="M116 80q4-3 9-1M122 86v2" stroke="#173c35" stroke-width="2.8"/>
    <ellipse cx="112" cy="95" rx="6" ry="3" fill="#f19273"/>
    <circle cx="83" cy="100" r="3.3" fill="#ffe395"/>
    <path d="M31 181q6-41 34-50l18-8 21 12 13-11q31 10 35 57" fill="#188768"/>
    <path d="M93 136h23l-8 45h-7Z" fill="#bce1d2"/>
    <path d="M82 119l22 16-10 13-19-22zm31 2-9 14 9 12 7-21Z" fill="#fffdf6"/>
    <path d="M76 129l11 34m30-31-13 31" stroke="#104d40" stroke-width="3"/>
    <rect x="82" y="158" width="26" height="18" rx="3" fill="#f6fff9"/>
    <path d="M92 161h6" stroke="#679f8d" stroke-width="2"/>
    <circle cx="90" cy="168" r="3" fill="#5cb294"/><path d="M97 168h6" stroke="#8cc4b1" stroke-width="2"/>
    <path d="M51 179l7-18m66 18-3-22M70 63q3-7 11-10" stroke="#12654d" stroke-width="2.4"/>
    <path d="M75 57q-8 9-7 15" stroke="#4e7669" stroke-width="2"/>
  </g>
  <g class="g-customer" transform="translate(560 0) scale(-1 1)" stroke-linecap="round">
    <path d="M70 93q-6-32 26-36t36 29l-1 4 7 7-7 4q0 20-22 17v15l-7 13-25-13 5-29" fill="#d98854"/>
    <path d="M109 117q-11-1-18-9 4 14 18 16" fill="#b96243"/>
    <path d="M64 104Q46 85 53 73q-6-12 8-20 0-12 16-10 9-15 25-5 17-10 25 5 21 0 13 16c7 12-9 18-19 14-8 7-16 0-22-2l-5 19-12 17Z" fill="#303d42"/>
    <path d="M64 54q5-8 15-6m19-5q9-3 14 2" stroke="#5e6361" stroke-width="2"/>
    <circle cx="87" cy="93" r="9.5" fill="#de905b"/><path d="M84 94q-2-6 4-4" stroke="#b55e43" stroke-width="2.4"/>
    <path d="M103 81q6-3 12-1m6 25q4 3 8-1" stroke="#613a31" stroke-width="2"/>
    <path d="M117 89v2" stroke="#1e3536" stroke-width="3"/>
    <path d="M94 86l12 3m18-1h7" stroke="#1b4541" stroke-width="2.4"/>
    <rect x="106" y="84" width="18" height="13" rx="5" fill="#fff" fill-opacity=".13" stroke="#173d39" stroke-width="2.5"/>
    <path d="M28 181q1-45 50-56l24 9 12-6q29 7 36 53Z" fill="#e89b3e"/>
    <path d="M71 120l24 9q12 2 18-4l7 10q-14 14-52-4Z" fill="#ffdf92"/>
    <path d="M52 179q0-16 6-24m72 24-3-16" stroke="#b76b2c" stroke-width="2.4"/>
    <path d="M65 131q19 12 19 49" stroke="#385950" stroke-width="12"/>
    <path d="M64 132q15 11 17 32" stroke="#74978b" stroke-width="2.2"/>
    <path d="M80 160l8-2" stroke="#ffe09c" stroke-width="3"/>
  </g>
  <path d="M0 179H560V208H0Z" fill="#96c6b3"/>
  <path d="M0 179H560V190H0Z" fill="#f8fcf8"/>
  <g class="g-hardware">
    <g class="g-mic-a"><ellipse cx="183" cy="181" rx="23" ry="3" fill="#1f5e45" opacity=".12"/>
    <use href="#g-desk-mic"/></g>
    <g class="g-mic-b"><ellipse cx="377" cy="181" rx="23" ry="3" fill="#1f5e45" opacity=".12"/>
    <use href="#g-desk-mic" transform="translate(560 0) scale(-1 1)"/></g>
  </g>
</svg>`;

const gesture = `<svg class="g-hand" viewBox="0 0 40 44" fill="#174436" stroke="#fff" stroke-width="2" stroke-linejoin="round">
 <path d="M5 3l30 19-12 3 7 12-7 4-7-13-8 8Z"/></svg>`;

const sound = `<svg class="g-talk" width="66" height="50" viewBox="0 0 66 50" fill="none">
 <path fill="currentColor" d="M2 13Q2 1 15 1h35q14 0 14 13v14q0 13-13 13h-4l-1 7-11-7H15Q2 41 2 28Z"/>
 <g stroke="white" stroke-linecap="round" stroke-width="4">
 <path d="M17 20v3m8-8v12m8-17v22m8-16v10m8-7v4"/></g></svg>`;

// Illustrations carry no user data. The only control we mirror is the
// interface language. The Start/Stop examples never call session handlers.
const icons = {
  chip:'<rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3M9 9h6v6H9z"/>',
  lang: '<circle cx="12" cy="12" r="9.3"/><path d="M3 12h18M12 3q-8 9 0 18 8-9 0-18"/>',
  arrow:'<path d="M4 12h16m-7-7 7 7-7 7"/>',
  close:'<path d="M6 6l12 12M18 6L6 18"/>',
  reset:'<path d="M4 4v6h6M4 10a8.3 8.3 0 1 1 .9 6"/>',
  load:'<path d="M12 3v11m-5-4 5 5 5-5M4 20h16"/>',
  start:'<path fill="currentColor" stroke="none" d="M7 4v16l13-8Z"/>',
  stop:'<rect x="6" y="6" width="12" height="12" rx="2"/>',
  tick:'<path d="m5 12 5 5 9-10"/>',
  shield:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 5v2"/>',
  alert:'<circle cx="12" cy="12" r="9.5"/><path d="M12 7v6m0 4v.1"/>'
};
function icon(key){
  return `<svg class="g-ico" aria-hidden="true" viewBox="0 0 24 24" fill="none"
   stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${icons[key]}</svg>`;
}
const gMeter = `<svg viewBox="0 0 28 28" width="32" height="32" fill="none" stroke="currentColor"
   stroke-linecap="round" stroke-width="2.6">
  <circle cx="14" cy="14" r="11.5" opacity=".16"/>
  <circle class="g-level" cx="14" cy="14" r="11.5" pathLength="100" stroke-dasharray="100" transform="rotate(-90 14 14)"/>
  <path d="M10 13v2m4-6v10m4-7v4" stroke-width="2.2"/></svg>`;
const line = '<i></i><i></i><i></i>';
// The first screen shows physical placement. Only the two little stands
// move. Other slides reuse the same desk, with no audio or model access.
function placement(){
  return `<div class="g-mode">${icon("chip")}<span data-caption="presetNormal"></span></div>
    <div class="g-sides"><span data-caption="staffCol"></span><span data-caption="clientCol"></span></div>
    <svg class="g-overlay" viewBox="0 0 560 208" fill="none" stroke-width="2" stroke-linecap="round">
      <g class="g-guides" stroke-dasharray="1 6">
        <path d="M214 105Q197 107 181 126" stroke="#268369"/>
        <path d="M346 105q17 2 33 21" stroke="#a56115"/>
      </g>
      <g class="g-rings" stroke="#178262">
        <circle cx="169" cy="139" r="15"/><circle cx="391" cy="139" r="15" stroke="#c5791f"/>
      </g>
    </svg>`;
}
function languageFields(tiny){
  const field = (key, auto=false) => `<div>${icon("lang")}<span data-caption="${key}"></span>
    ${auto ? '<span class="g-selected g-auto" data-caption="auto"></span>'
            : `<span class="g-selected">${icon("tick")}</span>`}</div>`;
  return `<div class="g-fields">${field("staffLang")}${field("custLang",tiny)}${tiny ? "" : gesture}</div>`;
}
function talker(staff){
  return `<div class="g-talker ${staff ? "g-left" : "g-right"}">
    <svg viewBox="0 0 140 90" fill="none" stroke-linecap="round">
      <path d="M24 4h92q20 0 20 20v30q0 20-20 20h-5l1 13-24-13H24Q4 74 4 54V24Q4 4 24 4" fill="currentColor"/>
      <g class="g-wave" stroke="white" stroke-width="6">
        <path d="M28 34v10"/><path d="M42 26v26"/><path d="M56 19v40"/><path d="M70 30v18"/>
        <path d="M84 23v32"/><path d="M98 28v22"/><path d="M112 35v8"/>
      </g>
    </svg>
    <span><bdi>${staff ? 2 : 1}</bdi><span data-caption="${staff ? "staffCol" : "clientCol"}"></span></span>
  </div>`;
}
const captions = `<svg class="g-overlay" viewBox="0 0 560 208" fill="none" stroke-linecap="round">
  <g class="g-note">
    <path d="M187 28h186a18 18 0 0 1 18 18v74a18 18 0 0 1-18 18H187a18 18 0 0 1-18-18V46a18 18 0 0 1 18-18" fill="#36775d" opacity=".09"/>
    <rect x="169" y="23" width="222" height="110" rx="18" fill="white" stroke="#c0e5d4" stroke-width="1.6"/>
    <g transform="translate(188 51)" stroke="#df942e" stroke-width="3">
      <path d="M0 -2v4m6-10V8m6-12v8"/>
    </g>
    <g stroke="#92aba2" stroke-width="6">
      <path class="g-type" d="M215 51H365"/><path class="g-type" d="M190 68H289"/>
    </g>
    <g class="g-whole" stroke="#136d54" stroke-width="8">
      <path d="M191 93H364M191 111H310"/>
      <circle cx="369" cy="111" r="10" fill="#ddf5e9" stroke="none"/>
      <path d="m365 111 3 3 5-6" stroke-width="2.3" stroke-linejoin="round"/>
    </g>
  </g>
</svg>`;
// Decorative graphics board. A short spin on entry, then a still image.
const gpuArt = `<svg class="g-overlay" viewBox="0 0 560 208" fill="none" stroke-linejoin="round">
  <defs>
    <linearGradient id="g-case" x1="0" y1="0" x2="1" y2="1">
      <stop stop-color="#42816f"/><stop offset=".48" stop-color="#185748"/><stop offset="1" stop-color="#113e36"/>
    </linearGradient>
    <path id="g-blade" d="M-5-8C-18-17-16-31-5-33Q1-34 8-32Q-4-26 3-8Z" fill="#a3d6bd"/>
    <g id="g-rotor">
      <circle r="39" fill="#0c302a" stroke="#639a87" stroke-width="2"/>
      ${Array.from({length:9},(_,i)=>`<use href="#g-blade" transform="rotate(${40*i})"/>`).join("")}
      <circle r="11" fill="#266855" stroke="#76b194" stroke-width="2"/>
      <circle r="5" fill="#c5f3d9"/>
    </g>
  </defs>
  <circle cx="24" cy="142" r="116" fill="#bcdfd2" opacity=".39"/>
  <circle cx="531" cy="82" r="122" fill="#ffd788" opacity=".28"/>
  <path d="M97 80H456" stroke="#8ab8a8" stroke-width="3" stroke-dasharray="1 8" stroke-linecap="round"/>
  <g class="g-board">
    <path d="M167 49h221l11 13v63l-10 12H180l-13-9Z" fill="#114838"/>
    <path d="M197 130v14h24v-6h6v6h119v-14" fill="#e9af56" stroke="#c18538"/>
    <path d="M201 140h16m13 0h113" stroke="#fff2b7" stroke-width="6" stroke-dasharray="1.4 3.2"/>
    <path d="M144 25h14v114l-4 8" stroke="#718e87" stroke-width="6" stroke-linecap="round"/>
    <path d="M153 36h16v87h-16" fill="#bad4c9"/>
    <path d="M150 48h9v14h-9zm0 23h9v14h-9zm0 23h9v14h-9z" fill="#415e56"/>
    <path d="M167 34h217l16 16v67l-13 13H178l-13-13V34Z" fill="url(#g-case)" stroke="#124033" stroke-width="2"/>
    <path d="M168 35h109l-19 19M395 116l-12 10h-97l13-13" stroke="#81cbaf" stroke-width="2.5"/>
    <path d="M271 88l14-14m-14 22 14-14" stroke="#92e8b0" stroke-width="3"/>
    <path d="M391 56v25" stroke="#9beeb6" stroke-width="3" stroke-linecap="round"/>
    <g transform="translate(219 82)"><g class="g-fan"><use href="#g-rotor"/></g></g>
    <g transform="translate(337 82)"><g class="g-fan"><use href="#g-rotor"/></g></g>
    <path d="M177 46h2m-2 69h2m201-66h2m-1 67h2" stroke-linecap="round" stroke="#8fbdac" stroke-width="4"/>
  </g>
  <g class="g-voice-result" stroke-linecap="round">
    <circle cx="78" cy="81" r="38" fill="#fff" stroke="#bddfcc" stroke-width="1.5"/>
    <path d="M55 80v2m8-12v22m8-32v42m8-28v13m8-24v35m8-28v18m8-10v5" stroke="#188267" stroke-width="4"/>
    <circle cx="103" cy="108" r="15" fill="#108058" stroke="#f5fffa" stroke-width="3"/>
    <path d="m96 108 5 5 9-10" stroke="white" stroke-width="3"/>
  </g>
  <g class="g-translation-result" stroke-linecap="round">
    <path d="M457 43h43q11 0 11 11v25q0 11-11 11h-30l-12 9V90q-12 0-12-11V54q0-11 11-11" fill="#c17720"/>
    <path d="M459 57h36m-36 10h20" stroke="white" stroke-width="4"/>
    <path d="M478 71h39q12 0 12 12v20q0 12-12 12h-4v10l-14-10h-21q-12 0-12-12V83q0-12 12-12" fill="white" stroke="#f4dba9" stroke-width="1.5"/>
    <path d="M479 86h36m-36 12h23" stroke="#267761" stroke-width="4"/>
  </g>
</svg><bdi class="g-capacity"></bdi>`;

function scene(step,cpu,tiny){
  const badge = k => `<span class="g-ctrl g-${k}">${icon(k)}<span data-caption="${k}"></span></span>`;
  switch (step){
    case "placement": return placement();
    case "languages": return languageFields(tiny);
    case "captions": return captions;
    case "upgrade": return gpuArt;
    case "ready": return `<div class="g-lift g-steps">${badge("load")}${icon("arrow")}${badge("start")}${gesture}</div>`;
    case "free": return cpu ? talker(false) : `<div class="g-columns">
      <div><strong data-caption="staffCol"></strong><span>${sound}</span></div>
      <div><strong data-caption="clientCol"></strong><span>${sound}</span></div>
    </div>`;
    case "first": return `<div class="g-lift g-from-client">${sound}</div>
        <div class="g-lock">${icon("shield")}</div>
        <span class="g-lang">${icon("lang")}<span data-caption="auto"></span></span>`;
    case "reply": return cpu ? talker(true) : `<div class="g-lift g-from-staff">${sound}</div>
        <div class="g-sample"><span>${gMeter}<bdi>72%</bdi></span><div class="g-reset">${icon("reset")}${gesture}</div></div>`;
    case "nearby": return `<div class="g-known"><span>${icon("tick")}</span><b data-caption="vpYes"></b></div>`;
    case "check": return `<div class="g-lift g-msgs">
        <div class="g-msg">${line}<span class="g-x">${icon("close")}${gesture}</span></div>
        <div class="g-msg">${line}<strong>${icon("alert")}<span data-caption="unvNote"></span></strong></div>
      </div>`;
    case "finish": return `<div class="g-bye"><div class="g-msg">${line}</div><div class="g-msg">${line}</div></div>
        <div class="g-steps g-finish">${badge("stop")}${gesture}</div>`;
  }
}

const pages = ["ready","free","first","reply","nearby","check","finish"];
const cpuPages = ["placement","languages","free","reply","captions","check","finish","upgrade"];
export function present(dialog,{first, end, T, lang, cpu, tiny=cpu, signal}){
  const deck = cpu ? cpuPages : pages;
  const get = s => dialog.querySelector(s);
  dialog.innerHTML = `<div class="g-header">
    <label class="g-language">${icon("lang")}<select></select></label>
    <button type="button" class="g-skip"></button>
  </div>
  <div class="g-stage" aria-hidden="true">${desk}<div class="g-picture"></div></div>
  <div class="g-reading" aria-live="polite" aria-atomic="true">
    <h2 tabindex="-1"></h2><p></p><p></p>
  </div>
  <div class="g-nav">
    <div class="g-progress"><bdi dir="ltr"></bdi><div aria-hidden="true">${deck.map(()=>"<i></i>").join("")}</div></div>
    <button type="button" class="g-prev">${icon("arrow")}<span></span></button>
    <button type="button" class="g-go"><span></span>${icon("arrow")}</button>
  </div>`;
  const select = get("select"), back = get(".g-prev"), next = get(".g-go");
  const stage = get(".g-stage"), body = get(".g-reading"), heading = get("h2");
  for (const opt of lang.options) if (copy[opt.value]) select.appendChild(opt.cloneNode(true));
  select.value = lang.value;
  let i = 0;
  function paragraph(p, text, capacity){
    p.replaceChildren();
    p.hidden = !text;
    if (!text) return;
    for (const part of text.split(/(\{\w+\})/)){
      if (!part.startsWith("{")){p.append(part);continue;}
      const key = part.slice(1,-1), tag = document.createElement("b");
      if (key === "close" || key === "reset"){
        tag.className = "g-inline";
        tag.setAttribute("role","img");
        tag.setAttribute("aria-label",T(key === "close" ? "bubbleCloseTip" : "resetVoice"));
        tag.innerHTML = icon(key);
      } else tag.textContent = key === "capacity" ? capacity : T(key);
      p.appendChild(tag);
    }
  }
  function render(){
    const text = copy[select.value] || copy.en;
    const step = deck[i];
    const message = {
      placement:[text.positions,text.directional],
      languages:[tiny ? text.setupAuto : text.setupCpu,text.begin],
      ready:[text.setup,text.begin],
      free:!cpu ? [text.hands] : tiny ? [text.detect,text.uncertain] : [text.manual,text.wait],
      first:[text.auto,text.wait],
      reply:cpu ? [text.plain,text.repeat] : [text.learn,text.reset],
      nearby:[text.filter,text.repeat],
      captions:[text.pause],
      check:[text.remove,text.verify],
      finish:[cpu ? text.clear : text.erase],
      upgrade:[text.card,text.benefits]
    }[step];
    dialog.setAttribute("aria-label",T("guideTitle"));
    select.setAttribute("aria-label",T("uiLang"));
    get(".g-skip").textContent = first ? text.skip : T("diagClose");
    heading.textContent = step === "languages" && tiny ? text.ready : text[step];
    body.querySelectorAll("p").forEach((p,n) => paragraph(p,message[n],text.capacity));
    const picture = get(".g-picture");
    stage.dataset.mode = cpu ? "cpu" : "standard";
    stage.dataset.step = step;
    picture.innerHTML = scene(step, cpu, tiny);
    if (step === "upgrade") get(".g-capacity").textContent = text.capacity;
    for (const e of picture.querySelectorAll("[data-caption]")) e.textContent = T(e.dataset.caption);
    get(".g-progress bdi").textContent = (i+1) + " / " + deck.length;
    get(".g-progress").querySelectorAll("i").forEach((dot,n)=>dot.classList.toggle("g-on",n<=i));
    back.disabled = i === 0;
    back.querySelector("span").textContent = text.back;
    next.querySelector("span").textContent = i === deck.length-1
        ? T(first ? "micTitle" : "doneAction") : T("micNext");
    dialog.scrollTop = 0;
  }
  function turn(delta){
    if (i+delta < 0 || i+delta >= deck.length) return;
    i += delta;
    render();
    if (back.disabled && document.activeElement !== next) next.focus({preventScroll:true});
  }
  select.onchange = () => {
    lang.value = select.value;
    lang.dispatchEvent(new Event("change", {bubbles:true}));
    render();
  };
  get(".g-skip").onclick = end;
  back.onclick = () => turn(-1);
  next.onclick = () => i === deck.length-1 ? end() : turn(1);
  dialog.addEventListener("keydown", e => {
    if (e.target === select || e.altKey || e.ctrlKey || e.metaKey || e.isComposing) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight"){
      e.preventDefault();
      turn((e.key === "ArrowRight" ? 1 : -1) * (document.documentElement.dir === "rtl" ? -1 : 1));
    }
  }, {signal});
  render();
  next.focus({preventScroll:true});
}
