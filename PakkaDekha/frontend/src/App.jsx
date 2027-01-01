import { useEffect, useRef, useState } from 'react'
import { Decision, Scoreboard } from './Results.jsx'

async function call(path, options) {
  let response
  try {
    response = await fetch(path, options)
  } catch {
    throw new Error('The PakkaDekha server is not running. Start it with: python -m pakkadekha serve')
  }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    throw new Error(typeof body.detail === 'string' ? body.detail : 'The server could not do that. Is it running?')
  }
  return body
}

export default function App() {
  const [photo, setPhoto] = useState(null) // { file, url }
  const [question, setQuestion] = useState('What is this?')
  const [decision, setDecision] = useState(null)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [retakes, setRetakes] = useState(0)
  const [examples, setExamples] = useState([])
  const [results, setResults] = useState(null)
  const photoInput = useRef(null)

  useEffect(() => {
    call('/api/examples').then(setExamples).catch((e) => setError(e.message))
    call('/api/results').then(setResults).catch(() => setResults(null))
  }, [])

  function choosePhoto(file) {
    if (!file) return
    if (photo) URL.revokeObjectURL(photo.url)
    setPhoto({ file, url: URL.createObjectURL(file) })
    setDecision(null)
    setError('')
  }

  async function ask(file, text, retakeCount) {
    setBusy(true)
    setError('')
    setDecision(null)
    setStatus('Checking the photo')
    try {
      const form = new FormData()
      form.append('photo', file)
      form.append('question', text)
      form.append('retakes', retakeCount)
      const answer = await call('/api/ask', { method: 'POST', body: form })
      setDecision(answer)
      setStatus(answer.message) // the screen reader speaks this once
      setRetakes(answer.outcome === 'retake' ? retakeCount + 1 : 0)
      if (answer.outcome === 'retake') photoInput.current?.focus()
    } catch (e) {
      setStatus('')
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  function submit(event) {
    event.preventDefault()
    if (busy) return
    if (!photo) {
      setError('Choose a photo first.')
      photoInput.current?.focus()
      return
    }
    ask(photo.file, question, retakes)
  }

  async function tryExample(example) {
    if (busy) return
    setError('')
    try {
      const blob = await (await fetch(`/api/examples/${example.id}.jpg`)).blob()
      const file = new File([blob], `example-${example.id}.jpg`, { type: 'image/jpeg' })
      choosePhoto(file)
      setQuestion(example.question)
      await ask(file, example.question, 0)
    } catch {
      setError('The example photo did not load.')
    }
  }

  return (
    <main>
      <header>
        <h1>PakkaDekha</h1>
        <p>Ask about a photo. If the AI seems to be guessing, you will be told so.</p>
      </header>

      <p className="limits">
        Research demo, not tested with blind users. Do not use it for medicines, allergies, money or crossing roads.
      </p>

      <form onSubmit={submit}>
        <label htmlFor="photo">Photo</label>
        <input id="photo" ref={photoInput} type="file" accept="image/*" aria-describedby="privacy"
          onChange={(e) => choosePhoto(e.target.files[0])} />
        <p id="privacy" className="hint">
          Your photo is processed on the computer running this app and is not saved.
        </p>

        <label htmlFor="question">Question</label>
        <input id="question" type="text" maxLength={300} value={question} onChange={(e) => setQuestion(e.target.value)} />

        {/* aria-disabled, not disabled: a disabled button would throw keyboard focus back to the top. */}
        <button type="submit" aria-disabled={busy}>{busy ? 'Checking…' : 'Ask'}</button>
      </form>

      {/* Always on the page, so screen readers notice when the text changes. */}
      <p role="status" className="visually-hidden">{status}</p>
      {error && <p role="alert" className="error">{error}</p>}

      {(photo || decision) && (
        <section className="result" aria-label="Result">
          {photo && <img src={photo.url} alt="The photo you chose" />}
          {decision && <Decision decision={decision} />}
        </section>
      )}

      <section aria-labelledby="examples-title">
        <h2 id="examples-title">Try an example</h2>
        <p className="hint">These are drawn pictures. The small built-in AI has only ever seen pictures like these.</p>
        <ul className="examples">
          {examples.map((example) => (
            <li key={example.id}>
              <button type="button" className="quiet" aria-disabled={busy} onClick={() => tryExample(example)}>
                {example.title}
              </button>
            </li>
          ))}
        </ul>
      </section>

      <Scoreboard results={results} />
    </main>
  )
}
