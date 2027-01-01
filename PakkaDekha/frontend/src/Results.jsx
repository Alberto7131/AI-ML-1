import { useEffect, useState } from 'react'

const TITLES = { answer: 'Answer', retake: 'Please retake the photo', refuse: 'Not sure' }
const SIGNAL_NAMES = {
  blur: 'Blurry photo',
  dark: 'Dark photo',
  unsure: 'AI not confident',
  changes_mind: 'AI changes its mind',
  object_missing: 'Object not found',
  unfamiliar: 'Unfamiliar photo',
}

export function Decision({ decision }) {
  const [speaking, setSpeaking] = useState(false)

  useEffect(() => () => window.speechSynthesis?.cancel(), [])

  // Opt-in, so it never talks over a screen reader.
  function toggleSpeech() {
    window.speechSynthesis.cancel()
    if (speaking) return setSpeaking(false)
    const speech = new SpeechSynthesisUtterance(decision.message)
    speech.onend = () => setSpeaking(false)
    window.speechSynthesis.speak(speech)
    setSpeaking(true)
  }

  return (
    <div className={`decision ${decision.outcome}`}>
      <h2>{TITLES[decision.outcome]}</h2>
      <p className="message">{decision.message}</p>
      {'speechSynthesis' in window && (
        <button type="button" className="quiet" onClick={toggleSpeech}>{speaking ? 'Stop reading' : 'Read aloud'}</button>
      )}
      {decision.risk !== null && (
        <details>
          <summary>How this was decided</summary>
          <p>
            Without the guard, the AI would have said “{decision.raw_answer}”. Its risk of being wrong was scored{' '}
            {decision.risk.toFixed(2)}, and the guard stays quiet above {decision.limit.toFixed(2)}.
          </p>
          {!decision.guard_trained && <p>No guard has been trained for this model yet, so this is a cautious average.</p>}
          <table>
            <caption>Doubt signals, from 0 (fine) to 1 (worrying)</caption>
            <tbody>
              {Object.entries(decision.signals).map(([name, value]) => (
                <tr key={name}>
                  <th scope="row">{SIGNAL_NAMES[name] ?? name}</th>
                  <td><span className="bar" style={{ width: `${value * 100}%` }} /></td>
                  <td className="number">{value.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </div>
  )
}

const percent = (x) => `${(x * 100).toFixed(1)}%`

export function Scoreboard({ results }) {
  return (
    <section aria-labelledby="scores-title">
      <h2 id="scores-title">Does the guard work?</h2>
      {!results && <p className="hint">No results yet. Run: python -m pakkadekha evaluate</p>}
      {results && Object.entries(results).map(([key, r]) => (
        <div key={key} className="scroll" role="region" aria-label={r.title} tabIndex={0}>
          <table>
            <caption>
              {r.title}. With no guard, {percent(r.always_answer_error)} of answers are wrong.
            </caption>
            <thead>
              <tr>
                <th scope="col">Who decides when to stay quiet</th>
                <th scope="col">Wrong when 70% are answered</th>
                <th scope="col">Wrong when 90% are answered</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(r.guards).map(([name, g]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td className="number">{percent(g.error_at_70)}</td>
                  <td className="number">{percent(g.error_at_90)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </section>
  )
}
