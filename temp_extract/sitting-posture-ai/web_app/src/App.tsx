import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { startLiveAnalysis } from './analyser/liveAnalysis'
import type { Posture, Scan } from './analyser/browser'

const a = {
  shield: '85d48f338b546446', shieldNote: '510b5b60ba6561ad',
  setupDot: '4aeede332d6ac381', liveDot: '44487b290b767b25',
  scan: 'b476e299ac06f057', camera: '73906b8a022cae31', enable: 'ab6a464264804616',
  preview: 'a6533e5a8562039d', livePreview: 'b70bffcc37b8de81',
  offDot: 'c7d2eefd0e009e35', waiting: 'd55595a141543778', demoDot: '535160c2c67e8a35',
  webcam: '02169c8d5be50ce3', frame: 'af53b57159b65632', activity: '01ef21bd06bdff8e',
  bulb: '9685f3ecaa93bc29', liveBulb: '8b2333a0c1dac05e',
  info: 'f8b3c491b244bf72', liveInfo: '5589a9d71a2424b1', cameraInfo: 'd532b3a1cca8dc3c',
  eye: '57aefc1267481f47', stop: '1c0b979aa9618eeb', pin: 'c0cd44ce98e8db20',
  landmarks: '03e3413b47024b9f',
}
const checklist = [
  [a.webcam, 'Turn on your webcam', 'Allow access when your browser asks.'],
  [a.frame, 'Sit in view', 'Keep your head and shoulders visible.'],
  [a.activity, 'Read your feedback', 'Try one small adjustment at a time.'],
] as const
const exampleRows = [
  ['78a9d95397a5d462', 'Head', 'A little forward', '395c09d765e5174a', 'Adjust', 'rounded-[3px] border-[#a34d5a] bg-[#361a20] text-[#ffbcc2]'],
  ['4e7c7bbf564dbc44', 'Shoulders', 'Shoulders look even', '4f0c7fcb8d5ef564', 'Perfect', 'rounded-[3px] border-[#47805b] bg-[#142c20] text-[#bbf4cd]'],
  ['c70b4c4e415e28a2', 'Upper body', 'Sitting upright', 'c28d34ad0bb723e8', 'On track', 'rounded-full border-[#8f7232] bg-[#332810] text-[#ffe09a]'],
] as const

const button = 'inline-flex min-h-11 cursor-pointer items-center justify-center gap-[9px] px-4 py-2 text-[14px] leading-5 focus-visible:outline-[#86dbff] disabled:cursor-wait'
const secondary = `${button} border border-[#3a4651] font-inter-medium font-medium hover:bg-[#151b22]`
const badge = 'inline-flex shrink-0 items-center gap-[7px] px-[10px] py-[5px] font-inter-bold text-[11px] leading-4 font-bold'
const previewLabel = 'absolute z-10 flex items-center gap-[7px] bg-[#0a1824] px-[9px] py-[6px]'
const product = 'Principles of Natural Stupidity'
type View = 'setup' | 'starting' | 'live' | 'example'
type Analysis = { state: 'loading' | 'searching' } | { state: 'tracking'; scan: Scan }
const postureFeedback: Record<Posture, [string, string]> = {
  good: ['You look upright.', 'Stay comfortable and change position whenever you need to.'],
  side_lean: ['You may be leaning to one side.', 'Try shifting back toward the center if that feels comfortable.'],
  slouching: ['You may be slouching.', 'Try sitting a little taller and letting your shoulders relax.'],
  slumping: ['You may be slumping.', 'Try resetting in your chair or taking a short movement break.'],
}
const analyserStatus = {
  loading: ['Loading analyser', 'Getting the analyser ready…', 'The camera is on. The pose detection model may take a few seconds to load.'],
  searching: ['Looking for posture', 'Sit facing the camera.', 'Keep your eyes, nose and both shoulders visible in good light.'],
}

function Icon({ name }: { name: string }) {
  return <img src={`/assets/${name}.svg`} alt="" className="block max-w-none shrink-0" />
}

function Feedback({ view, analysis }: { view: View; analysis: Analysis }) {
  const live = view === 'live'
  const example = view === 'example'
  const setup = !live && !example
  const liveCard = analysis.state === 'tracking'
    ? ['Scanning posture', ...postureFeedback[analysis.scan.posture]]
    : analyserStatus[analysis.state]
  const card = setup
    ? ['Camera setup', 'Ready when you are.', 'Once your camera is on, you’ll see feedback here as you move.']
    : example
      ? ['One small change', 'Try a small chin tuck.', 'Aim to bring your ears over your shoulders.']
      : ['Live analysis · Model A', liveCard[1], liveCard[2]]

  return (
    <aside className="flex min-w-0 flex-col gap-[15px]" aria-labelledby="feedback-title">
      <div className="flex flex-col gap-[13px]">
        <div className="flex flex-wrap items-center justify-between gap-x-3">
          <h2 id="feedback-title" className={`font-inter-bold leading-[43px] font-bold text-[#f4f2f8] uppercase ${setup ? 'text-[31px] tracking-[-1.55px]' : 'text-[38px] tracking-[-1.9px]'}`}>Feedback</h2>
          {!example && <span role="status" className={`${badge} bg-[#151b22] text-[#afc5d9]`}>{live ? liveCard[0] : 'Not started'}</span>}
        </div>
        <div className="flex flex-col gap-1 border border-[#20364c] bg-[#0b1624] px-[14px] py-3">
          <p className={`font-inter-bold font-bold tracking-[1.2px] text-[#90b8d5] uppercase ${live ? 'text-xs leading-4' : 'text-[10px] leading-[14px]'}`}>{card[0]}</p>
          <h3 aria-live={live ? 'polite' : undefined} className="font-inter-bold text-2xl leading-[29px] font-bold">{card[1]}</h3>
          <p className="text-[15px] leading-[21px] text-[#bfc4cb]">{card[2]}</p>
        </div>
        {setup && <h3 className="font-inter-bold text-[11px] leading-[14px] font-bold tracking-[.99px]">SETUP CHECKLIST</h3>}
        {!live && <ul className={`divide-y ${setup ? 'divide-[#292f36]' : 'divide-[#292331]'}`}>
          {setup ? checklist.map(([icon, title, detail]) => (
            <FeedbackRow key={title} icon={icon} title={title} detail={detail} setup />
          )) : exampleRows.map(([icon, title, detail, statusIcon, status, style]) => (
            <FeedbackRow key={title} icon={icon} title={title} detail={detail}>
              <span className={`inline-flex shrink-0 items-center gap-[5px] border px-2 py-[5px] font-inter-medium text-[11px] leading-4 font-medium ${style}`}><Icon name={statusIcon} />{status}</span>
            </FeedbackRow>
          ))}
        </ul>}
      </div>
      <div className="flex flex-col gap-2">
        <h3 className="flex items-center gap-2 font-inter-bold text-[15px] leading-5 font-bold"><Icon name={setup ? a.bulb : a.liveBulb} />{setup ? 'For a clearer view' : 'It’s okay to move'}</h3>
        <p className="text-sm leading-[21px] text-[#a9afb7]">{setup ? 'Put your camera at eye level and face a light source so your shoulders are easy to see.' : 'Shift around or stand up for a stretch. You don’t have to sit the same way all day.'}</p>
      </div>
    </aside>
  )
}

function LiveGuides({ scan }: { scan?: Scan }) {
  const connections = [[0, 1], [0, 2], [3, 4]]
  return <div className="pointer-events-none absolute inset-0">
    {scan ? (
      <svg aria-hidden="true" className="absolute inset-0 size-full -scale-x-100" viewBox={`0 0 ${scan.width} ${scan.height}`} preserveAspectRatio="xMidYMid slice">
        {connections.map(([i, j]) => <line key={`${i}-${j}`} x1={scan.points[i].x * scan.width} y1={scan.points[i].y * scan.height} x2={scan.points[j].x * scan.width} y2={scan.points[j].y * scan.height} stroke="#86dbff" strokeWidth={2} vectorEffect="non-scaling-stroke" />)}
        {scan.points.map((point, i) => <circle key={i} cx={point.x * scan.width} cy={point.y * scan.height} r={scan.width * 0.005} fill="#86dbff" stroke="#091624" strokeWidth={2} vectorEffect="non-scaling-stroke" />)}
      </svg>
    ) : <div aria-hidden="true" className="absolute inset-x-[20%] inset-y-[17%] rounded-2xl border-2 border-dashed border-[#b5ebff] shadow-[0_0_0_1px_#091624,inset_0_0_0_1px_#091624]" />}
    <div className={`${previewLabel} bottom-5 left-5 font-inter-medium text-xs leading-[15px] font-medium`}><Icon name={scan ? a.pin : a.scan} />{scan ? 'Posture landmarks' : 'Framing guide'}</div>
  </div>
}

function FeedbackRow({ icon, title, detail, children, setup = false }: { icon: string, title: string, detail: string, children?: ReactNode, setup?: boolean }) {
  return (
    <li className="flex min-w-0 items-center gap-[15px] py-[7px]">
      <div className={setup ? 'shrink-0 p-[19px]' : 'shrink-0'}><Icon name={icon} /></div>
      <div className={`flex min-w-0 flex-1 flex-col ${setup ? 'gap-0.5' : 'gap-1'}`}>
        <p className={`font-inter-bold text-[17px] leading-[23px] font-bold ${setup ? '' : 'tracking-[-.34px]'}`}>{title}</p>
        <p className="text-[13px] leading-[18px] text-[#a9afb7]">{detail}</p>
      </div>
      {children}
    </li>
  )
}

function ExampleFeed({ guides }: { guides: boolean }) {
  const [failed, setFailed] = useState(false)
  return (
    <>
      {failed ? (
        <p className="px-5 text-center text-sm text-[#d4d6da]">The example image couldn’t load. Sample feedback is still available.</p>
      ) : (
        <div className="pointer-events-none absolute inset-0 [container-type:inline-size]" role="img" aria-label="Illustrated example of posture feedback">
          <div className="absolute top-0 left-0 h-[446px] w-[900px] origin-top-left [transform:scale(tan(atan2(100cqw,900px)))]">
            <img alt="" src="/assets/04a5a71303f91c0e.png" onError={() => setFailed(true)} className="absolute -top-[55.5px] left-[346px] h-[108px] w-[208px] -scale-x-100 object-cover" />
            <img alt="" src="/assets/ff00c80830ef57f7.png" onError={() => setFailed(true)} className="absolute top-[52.5px] left-[83px] size-[365px] object-cover" />
            <div className="absolute top-0 -left-[55px] h-[1390px] w-[830px] overflow-hidden">
              <img alt="" src="/assets/bc574b293bcfd2d4.png" onError={() => setFailed(true)} className="absolute -top-[3.22%] -left-[.05%] h-full w-[100.05%] max-w-none" />
            </div>
            {guides && <div className="absolute top-[41.22px] left-[29.65px] grid h-[484.811px] w-[750.338px] place-items-center"><div className="rotate-[11.69deg]"><Icon name={a.landmarks} /></div></div>}
          </div>
        </div>
      )}
      {guides && !failed && <div className={`${previewLabel} bottom-5 left-5 font-inter-medium text-[11px] leading-[15px] font-medium`}><Icon name={a.pin} />Posture landmarks</div>}
    </>
  )
}

function cameraMessage(error: unknown) {
  const name = error instanceof Error || error instanceof DOMException ? error.name : ''
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'Camera access was blocked. Allow it in your browser’s site settings, then try again.'
  if (name === 'NotFoundError') return 'No camera was found. Connect a webcam and try again.'
  if (name === 'NotReadableError' || name === 'AbortError') return 'The camera is unavailable. Close other apps using it, then try again.'
  return 'The camera couldn’t start. Check your camera connection and try again.'
}

export default function App() {
  const [view, setView] = useState<View>('setup')
  const [guides, setGuides] = useState(true)
  const [error, setError] = useState('')
  const [analysis, setAnalysis] = useState<Analysis>({ state: 'loading' })
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const requestRef = useRef(0)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const enableRef = useRef<HTMLButtonElement>(null)
  const endRef = useRef<HTMLButtonElement>(null)
  const previousView = useRef<View>('setup')
  const live = view === 'live'
  const example = view === 'example'
  const active = live || example
  const starting = view === 'starting'

  useEffect(() => {
    const video = videoRef.current
    return () => {
      requestRef.current += 1
      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null
      if (video) video.srcObject = null
    }
  }, [])

  useEffect(() => {
    if (view === previousView.current) return
    previousView.current = view
    if (view === 'live' || view === 'example') endRef.current?.focus()
    if (view === 'setup') enableRef.current?.focus()
  }, [view])

  useEffect(() => {
    if (!starting) return
    const timer = window.setTimeout(() => {
      requestRef.current += 1
      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null
      if (videoRef.current) videoRef.current.srcObject = null
      setError('The camera took too long to start. Check your browser’s camera permissions and try again.')
      setView('setup')
    }, 30_000)
    return () => window.clearTimeout(timer)
  }, [starting])

  const releaseCamera = useCallback(() => {
    requestRef.current += 1
    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
  }, [])

  const reset = useCallback((message = '') => {
    releaseCamera()
    setAnalysis({ state: 'loading' })
    setError(message)
    setView('setup')
  }, [releaseCamera])

  useEffect(() => {
    const video = videoRef.current
    if (!live || !video) return
    const request = requestRef.current
    setAnalysis({ state: 'loading' })
    return startLiveAnalysis({
      video,
      createScanner: async () => (await import('./analyser/browser')).createScanner(),
      onScan: scan => {
        if (request !== requestRef.current) return
        setAnalysis(scan ? { state: 'tracking', scan } : { state: 'searching' })
      },
      onError: message => {
        if (request === requestRef.current) reset(message)
      },
    })
  }, [live, reset])

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access isn’t available here. Open the site over HTTPS in a browser that supports webcams.')
      return
    }
    const request = ++requestRef.current
    setError('')
    setAnalysis({ state: 'loading' })
    setGuides(true)
    setView('starting')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'user' } }, audio: false })
      const video = videoRef.current
      if (request !== requestRef.current || !video) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      streamRef.current = stream
      if (!stream.getVideoTracks().some(track => track.readyState === 'live')) {
        reset('No active camera was found. Reconnect the camera and try again.')
        return
      }
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (request === requestRef.current) reset('The camera disconnected. Reconnect it and try again.')
      }, { once: true }))
      video.srcObject = stream
      await video.play()
      if (request === requestRef.current) setView('live')
    } catch (cause) {
      if (request === requestRef.current) reset(cameraMessage(cause))
    }
  }

  return (
    <div className="min-h-dvh border-b border-[#262c32] bg-black text-[#ededed]">
      <header className="border-b border-[#262c32]">
        <div className="relative mx-auto flex min-h-16 max-w-[1440px] flex-wrap items-center justify-between gap-x-4 px-5 py-2 lg:px-[30px]">
          <span className="font-inter-bold text-base leading-5 font-bold">BeAligned</span>
          <span className={`order-last w-full py-1 font-inter-bold leading-[15px] font-bold text-[#969ca3] sm:absolute sm:left-1/2 sm:w-auto sm:-translate-x-1/2 sm:whitespace-nowrap ${active ? 'text-base tracking-[2.24px]' : 'text-sm tracking-[1.96px]'}`}>{product}</span>
          {!active && <button type="button" onClick={() => dialogRef.current?.showModal()} className="flex min-h-11 cursor-pointer items-center gap-[7px] border border-[#3a4047] px-[11px] font-inter-medium text-xs font-medium text-[#bdd5e7] hover:bg-[#151b22]"><Icon name={a.shield} />Camera permissions</button>}
        </div>
      </header>

      <main className="mx-auto grid w-full max-w-[1440px] gap-y-5 px-5 pb-0 pt-4 lg:grid-cols-[minmax(0,900fr)_minmax(0,426fr)] lg:gap-x-[clamp(28px,3.75vw,54px)] lg:gap-y-[21px] lg:px-[30px]">
        <h1 className="font-inter-bold text-[clamp(43px,8.61vw,124px)] leading-[.8871] font-bold tracking-[-.06em] text-shadow-[0_2px_8px_#060b0dd9]">Check your<br />posture.</h1>
        <div className={`flex min-w-0 flex-col items-start pb-1 text-[18px] leading-[26px] text-[#d4d6da] lg:self-end ${active ? 'gap-[10px]' : 'gap-2'}`}>
          <Icon name={active ? a.liveDot : a.setupDot} />
          <p>{active ? <>Try small changes as you go.<br />Focus on what feels comfortable.</> : 'Turn on your camera for real-time feedback on how you’re sitting.'}</p>
        </div>

        <section className="flex min-w-0 flex-col gap-3" aria-labelledby="preview-heading">
          <div id="camera-image" className={`relative isolate flex aspect-[900/446] w-full items-center justify-center overflow-hidden ${example ? 'bg-[#111c27]' : 'min-h-[305px] bg-[linear-gradient(148.401deg,#122947_11.538%,#0a1725_53.846%,#070c12_88.462%)]'}`}>
            <video ref={videoRef} aria-label="Live webcam feed" playsInline muted className={`absolute inset-0 h-full w-full -scale-x-100 object-cover ${live ? 'visible' : 'invisible'}`} />
            <div className={`${previewLabel} top-5 left-5 font-inter-bold text-[10px] leading-[14px] font-bold tracking-[1px] text-[#c1ebff]`}>
              {active && <Icon name={example ? a.demoDot : a.liveDot} />}{live ? 'LIVE FEED' : example ? 'EXAMPLE FEED' : 'STANDBY'}
            </div>
            {example ? <ExampleFeed guides={guides} /> : live ? (
              guides && <LiveGuides scan={analysis.state === 'tracking' ? analysis.scan : undefined} />
            ) : (
              <>
                <div className="relative mx-4 flex flex-col items-center gap-[11px] px-1 py-3 text-center">
                  <div className="border border-[#35516b] bg-[#14283a] p-[14px]"><Icon name={a.camera} /></div>
                  <h2 className="font-inter-bold text-[27px] leading-[33px] font-bold">{starting ? 'Starting your camera…' : 'Your camera is off'}</h2>
                  <p className="text-[15px] leading-[22px] text-[#b6c7d6]">{starting ? 'Allow camera access if your browser asks.' : 'Enable your webcam to start a posture check.'}</p>
                  <button ref={enableRef} type="button" onClick={starting ? () => reset() : startCamera} className={`${button} bg-[#86dbff] font-inter-bold font-bold text-[#07111a] hover:bg-[#b6eaff]`}><Icon name={a.enable} />{starting ? 'Cancel' : 'Enable camera'}</button>
                </div>
                <div className={`${previewLabel} bottom-5 left-5 font-inter-medium text-[11px] leading-[15px] font-medium`}><Icon name={a.scan} />Keep your head and shoulders in frame</div>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 id="preview-heading" className="flex items-center gap-[9px] font-inter-bold text-[15px] leading-5 font-bold"><Icon name={active ? a.livePreview : a.preview} />Camera preview</h2>
            <span role="status" className={`${badge} bg-[#101d28] text-[#9fdfff]`}><Icon name={live ? a.liveDot : example ? a.demoDot : a.offDot} />{live ? 'Camera on' : example ? 'Demo feed' : starting ? 'Starting camera' : 'Camera off'}</span>
          </div>
          <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-4 gap-y-1 py-px">
            <p className="flex items-center gap-[7px] text-xs leading-[18px] text-[#a9afb7]"><Icon name={active ? a.cameraInfo : a.shieldNote} />{live ? 'Your camera feed stays in this browser.' : example ? 'Your camera is off. This is an example.' : 'Your browser will ask for camera access.'}</p>
            <div className="flex flex-wrap items-center gap-2">
              {active ? (
                <>
                  <button type="button" aria-controls="camera-image" aria-pressed={guides} onClick={() => setGuides(value => !value)} className={secondary}><Icon name={a.eye} />Guides</button>
                  <button ref={endRef} type="button" onClick={() => reset()} className={`${secondary} border-[#32546a] bg-[#132838] hover:bg-[#1c394e]`}><Icon name={a.stop} />End session</button>
                </>
              ) : (
                <>
                  {!error && <p className="flex items-center gap-2 text-xs leading-[18px] text-[#a9afb7]"><Icon name={a.waiting} />Waiting for permission</p>}
                  {!starting && <button type="button" onClick={() => { setError(''); setGuides(true); setView('example') }} className="min-h-11 cursor-pointer px-2 text-sm text-[#9fdfff] underline underline-offset-4 hover:text-white">View example</button>}
                </>
              )}
            </div>
          </div>
          {error && <p role="alert" className="border border-[#a34d5a] bg-[#361a20] px-3 py-2 text-sm text-[#ffbcc2]">{error}</p>}
        </section>

        <Feedback view={view} analysis={analysis} />
      </main>

      <footer className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 pt-[21px] pb-[18px] text-[#a9afb7] lg:px-[30px]">
        <p className="flex items-center gap-[10px] text-[11px] leading-[15px]"><span className="font-inter-bold text-[10px] font-bold tracking-[.8px]">BeAligned</span><span>/ &nbsp;{product}</span></p>
        <p className="flex items-center gap-[7px] text-[11px] leading-[15px]"><Icon name={active ? a.liveInfo : a.info} />For general posture awareness, not medical advice.</p>
      </footer>

      <dialog ref={dialogRef} aria-labelledby="permissions-title" className="m-auto w-[calc(100%-2rem)] max-w-md border border-[#35516b] bg-[#0b1624] p-6 text-[#ededed] backdrop:bg-black/75">
        <h2 id="permissions-title" className="font-inter-bold text-2xl font-bold">Camera permissions</h2>
        <p className="mt-3 text-sm leading-6 text-[#d4d6da]">Choose Enable camera, then allow access when your browser asks. If you previously blocked it, open this site’s browser permissions, allow camera access, and try again.</p>
        <p className="mt-2 text-sm leading-6 text-[#d4d6da]">Video stays in this browser. No audio is requested, and nothing is recorded or uploaded.</p>
        <form method="dialog" className="mt-5 flex justify-end"><button autoFocus className={secondary}>Close</button></form>
      </dialog>
    </div>
  )
}
