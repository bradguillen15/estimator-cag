import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError, createSession, createSessionEstimate, createSessionReviewedEstimate, getSession, listSessions } from '../api/client'
import { EMPTY_PROJECT_METADATA } from '../api/types'
import { METADATA, REQUEST, sessionDetail, sessionEstimate, sessionSummary, sessionTurn } from '../test/fixtures'
import { useSession } from './useSession'

vi.mock('../api/client', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../api/client')>()),
  createSession: vi.fn(),
  createSessionEstimate: vi.fn(),
  createSessionReviewedEstimate: vi.fn(),
  getSession: vi.fn(),
  listSessions: vi.fn(),
}))

const createSessionMock = vi.mocked(createSession)
const estimateMock = vi.mocked(createSessionEstimate)
const reviewedMock = vi.mocked(createSessionReviewedEstimate)
const getSessionMock = vi.mocked(getSession)
const listSessionsMock = vi.mocked(listSessions)

beforeEach(() => {
  createSessionMock.mockReset()
  estimateMock.mockReset()
  reviewedMock.mockReset()
  getSessionMock.mockReset()
  listSessionsMock.mockReset()
  listSessionsMock.mockResolvedValue([])
  createSessionMock.mockResolvedValueOnce({ session_id: 's1' })
})

async function mounted() {
  const hook = renderHook(() => useSession())
  await waitFor(() => expect(hook.result.current.session.id).toBe('s1'))
  return hook
}

describe('useSession', () => {
  it('creates a session on mount and starts idle with empty memory', async () => {
    const { result } = await mounted()

    expect(createSessionMock).toHaveBeenCalledTimes(1)
    expect(result.current.turns).toEqual([])
    expect(result.current.pending).toBeNull()
    expect(result.current.error).toBeNull()
    expect(result.current.session).toEqual({ id: 's1', metadata: EMPTY_PROJECT_METADATA, turns: 0 })
  })

  it('creates a single session under StrictMode double mount', async () => {
    createSessionMock.mockReset()
    createSessionMock.mockResolvedValueOnce({ session_id: 'first' }).mockResolvedValueOnce({ session_id: 'second' })

    const { result } = renderHook(() => useSession(), { reactStrictMode: true })

    await waitFor(() => expect(result.current.session.id).not.toBeNull())
    expect(createSessionMock).toHaveBeenCalledTimes(2)
    expect(result.current.session.id).toBe('second')
  })

  it('surfaces a session-creation failure as an error state', async () => {
    createSessionMock.mockReset()
    createSessionMock.mockRejectedValueOnce(new ApiError('Error HTTP 500: boom', 500))

    const { result } = renderHook(() => useSession())

    await waitFor(() => expect(result.current.error).toBe('Error HTTP 500: boom'))
    expect(result.current.session.id).toBeNull()
  })

  it('shows loading, then the result with memory and turns', async () => {
    let resolve!: (value: ReturnType<typeof sessionEstimate>) => void
    estimateMock.mockReturnValue(new Promise((r) => (resolve = r)))
    const { result } = await mounted()
    const files = [new File(['x'], 'a.pdf')]

    act(() => void result.current.run(REQUEST, files))
    expect(result.current.pending).toEqual({
      description: REQUEST.description,
      attachmentNames: ['a.pdf'],
      status: 'loading',
      review: false,
      error: null,
    })

    await act(async () => resolve(sessionEstimate({ history_turns: 2 })))

    expect(result.current.pending).toBeNull()
    expect(result.current.turns).toEqual([
      {
        description: REQUEST.description,
        attachmentNames: ['a.pdf'],
        text: '## Estimación',
        meta: { prompt_version: 'v1', cache_hit: false, audience: 'default', audience_rule: 'default' },
      },
    ])
    expect(result.current.session).toEqual({
      id: 's1',
      metadata: METADATA,
      turns: 2,
      memory: { anchors: 0, summaryChars: 0, audience: 'default', audienceRule: 'default' },
    })
    expect(estimateMock).toHaveBeenCalledWith('s1', REQUEST, files, expect.any(AbortSignal))
  })

  it('sends the turn to the reviewed endpoint and keeps verdict and trail', async () => {
    const iterations = [{ attempt: 1, verdict: 'accept' as const, issues: [] }]
    reviewedMock.mockResolvedValue({ ...sessionEstimate(), final_verdict: 'accept', iterations })
    const { result } = await mounted()

    act(() => void result.current.run(REQUEST, [], true))
    expect(result.current.pending).toMatchObject({ status: 'loading', review: true })
    await waitFor(() => expect(result.current.turns).toHaveLength(1))

    expect(estimateMock).not.toHaveBeenCalled()
    expect(reviewedMock).toHaveBeenCalledWith('s1', REQUEST, [], expect.any(AbortSignal))
    expect(result.current.turns[0].meta).toMatchObject({ final_verdict: 'accept', iterations })
  })

  it('shows the stored verdict on turns rebuilt from the session detail', async () => {
    getSessionMock.mockResolvedValue(
      sessionDetail({ session_id: 's1', turns: [sessionTurn(), sessionTurn({ final_verdict: 'reject' })] }),
    )
    localStorage.setItem('estimator.sessionId', 's1')
    const { result } = renderHook(() => useSession())
    await waitFor(() => expect(result.current.turns).toHaveLength(2))

    expect(result.current.turns[0].meta).not.toHaveProperty('final_verdict')
    expect(result.current.turns[1].meta?.final_verdict).toBe('reject')
  })

  it('creates the session first when run is called before one exists', async () => {
    createSessionMock.mockReset()
    createSessionMock.mockRejectedValueOnce(new ApiError('down')).mockResolvedValueOnce({ session_id: 's2' })
    estimateMock.mockResolvedValue(sessionEstimate())
    const { result } = renderHook(() => useSession())
    await waitFor(() => expect(result.current.error).not.toBeNull())

    await act(() => result.current.run(REQUEST, []))

    expect(estimateMock).toHaveBeenCalledWith('s2', REQUEST, [], expect.any(AbortSignal))
    expect(result.current.turns).toHaveLength(1)
    expect(result.current.error).toBeNull()
    expect(result.current.session.id).toBe('s2')
  })

  it('recreates the session and retries once on 404', async () => {
    createSessionMock.mockResolvedValueOnce({ session_id: 's2' })
    estimateMock
      .mockRejectedValueOnce(new ApiError('Error HTTP 404: not found', 404))
      .mockResolvedValueOnce(sessionEstimate({ history_turns: 1 }))
    const { result } = await mounted()

    await act(() => result.current.run(REQUEST, []))

    expect(createSessionMock).toHaveBeenCalledTimes(2)
    expect(estimateMock).toHaveBeenNthCalledWith(1, 's1', REQUEST, [], expect.any(AbortSignal))
    expect(estimateMock).toHaveBeenNthCalledWith(2, 's2', REQUEST, [], expect.any(AbortSignal))
    expect(result.current.turns).toHaveLength(1)
    expect(result.current.session).toMatchObject({ id: 's2', metadata: METADATA, turns: 1 })
  })

  it('gives up when the retry also fails', async () => {
    createSessionMock.mockResolvedValueOnce({ session_id: 's2' })
    estimateMock.mockRejectedValue(new ApiError('Error HTTP 404: not found', 404))
    const { result } = await mounted()

    await act(() => result.current.run(REQUEST, []))

    expect(estimateMock).toHaveBeenCalledTimes(2)
    expect(result.current.pending).toMatchObject({ status: 'error', error: 'Error HTTP 404: not found' })
  })

  it('does not retry other errors', async () => {
    estimateMock.mockRejectedValue(new ApiError('Error HTTP 502: upstream', 502))
    const { result } = await mounted()

    await act(() => result.current.run(REQUEST, []))

    expect(createSessionMock).toHaveBeenCalledTimes(1)
    expect(estimateMock).toHaveBeenCalledTimes(1)
    expect(result.current.pending).toMatchObject({ status: 'error', error: 'Error HTTP 502: upstream' })
  })

  it('appends turns in order and keeps earlier ones when a later send fails', async () => {
    estimateMock
      .mockResolvedValueOnce(sessionEstimate({ text: 'first' }))
      .mockResolvedValueOnce(sessionEstimate({ text: 'second' }))
      .mockRejectedValueOnce(new ApiError('Error HTTP 502: upstream', 502))
    const { result } = await mounted()

    let first = false
    await act(async () => void (first = await result.current.run({ ...REQUEST, description: 'one' }, [])))
    await act(() => result.current.run({ ...REQUEST, description: 'two' }, []))
    let third = true
    await act(async () => void (third = await result.current.run({ ...REQUEST, description: 'three' }, [])))

    expect(first).toBe(true)
    expect(third).toBe(false)
    expect(result.current.turns.map((turn) => [turn.description, turn.text])).toEqual([
      ['one', 'first'],
      ['two', 'second'],
    ])
    expect(result.current.pending).toMatchObject({ description: 'three', status: 'error' })
  })

  it('resets state and memory and creates a new session on newConversation', async () => {
    estimateMock.mockResolvedValue(sessionEstimate())
    const { result } = await mounted()
    await act(() => result.current.run(REQUEST, []))
    expect(result.current.session.turns).toBe(1)

    createSessionMock.mockResolvedValueOnce({ session_id: 's2' })
    await act(() => result.current.newConversation())

    expect(createSessionMock).toHaveBeenCalledTimes(2)
    expect(result.current.turns).toEqual([])
    expect(result.current.pending).toBeNull()
    expect(result.current.session).toEqual({ id: 's2', metadata: EMPTY_PROJECT_METADATA, turns: 0 })
  })

  it('ignores the result of a request aborted by newConversation', async () => {
    let resolve!: (value: ReturnType<typeof sessionEstimate>) => void
    estimateMock.mockReturnValue(new Promise((r) => (resolve = r)))
    const { result } = await mounted()
    act(() => void result.current.run(REQUEST, []))

    createSessionMock.mockResolvedValueOnce({ session_id: 's2' })
    await act(() => result.current.newConversation())
    await act(async () => resolve(sessionEstimate()))

    expect(result.current.turns).toEqual([])
    expect(result.current.pending).toBeNull()
    expect(result.current.session).toEqual({ id: 's2', metadata: EMPTY_PROJECT_METADATA, turns: 0 })
  })

  it('stores the active session id and refreshes the list after mount and after a run', async () => {
    listSessionsMock.mockResolvedValueOnce([]).mockResolvedValue([sessionSummary({ session_id: 's1' })])
    estimateMock.mockResolvedValue(sessionEstimate())
    const { result } = await mounted()
    expect(localStorage.getItem('estimator.sessionId')).toBe('s1')
    await waitFor(() => expect(listSessionsMock).toHaveBeenCalledTimes(1))

    await act(() => result.current.run(REQUEST, []))

    await waitFor(() => expect(result.current.sessions).toHaveLength(1))
    expect(listSessionsMock).toHaveBeenCalledTimes(2)
  })

  it('keeps the previous list when listing fails and estimation still works', async () => {
    listSessionsMock.mockRejectedValue(new ApiError('boom', 500))
    estimateMock.mockResolvedValue(sessionEstimate())
    const { result } = await mounted()

    await act(() => result.current.run(REQUEST, []))

    expect(result.current.sessions).toEqual([])
    expect(result.current.turns).toHaveLength(1)
  })

  it('resumes the stored session on mount instead of creating one', async () => {
    localStorage.setItem('estimator.sessionId', 'old')
    getSessionMock.mockResolvedValue(sessionDetail({ session_id: 'old', history_turns: 3 }))

    const { result } = renderHook(() => useSession())

    await waitFor(() => expect(result.current.session.id).toBe('old'))
    expect(createSessionMock).not.toHaveBeenCalled()
    expect(result.current.session).toEqual({ id: 'old', metadata: METADATA, turns: 3, memory: { anchors: 0, summaryChars: 0, audience: null, audienceRule: null } })
    expect(result.current.turns).toEqual([
      {
        description: 'Portal interno para reservar salas.',
        attachmentNames: [],
        text: '## Última estimación',
        meta: { prompt_version: 'v3', cache_hit: false },
      },
    ])
  })

  it('resumes the conversation of this tab, not the last one used in another tab', async () => {
    sessionStorage.setItem('estimator.sessionId', 'mine')
    localStorage.setItem('estimator.sessionId', 'other-tab')
    getSessionMock.mockResolvedValue(sessionDetail({ session_id: 'mine' }))

    const { result } = renderHook(() => useSession())

    await waitFor(() => expect(result.current.session.id).toBe('mine'))
    expect(getSessionMock).toHaveBeenCalledWith('mine', expect.any(AbortSignal))
  })

  it('creates a new session when the stored one is gone', async () => {
    localStorage.setItem('estimator.sessionId', 'old')
    getSessionMock.mockRejectedValue(new ApiError('Error HTTP 404: not found', 404))

    const { result } = renderHook(() => useSession())

    await waitFor(() => expect(result.current.session.id).toBe('s1'))
    expect(localStorage.getItem('estimator.sessionId')).toBe('s1')
    expect(result.current.turns).toEqual([])
  })

  it('refreshes anchors and summary from the session detail after a turn, keeping them if that fails', async () => {
    estimateMock.mockResolvedValue(sessionEstimate({ audience: 'executive', audience_rule: 'compliance' }))
    const { result } = await mounted()
    getSessionMock.mockResolvedValue(
      sessionDetail({ session_id: 's1', anchors_count: 2, summary_chars: 340, last_audience: 'executive', last_audience_rule: 'compliance' }),
    )

    await act(() => result.current.run(REQUEST, []))

    await waitFor(() =>
      expect(result.current.session.memory).toEqual({ anchors: 2, summaryChars: 340, audience: 'executive', audienceRule: 'compliance' }),
    )

    getSessionMock.mockRejectedValue(new ApiError('down'))
    await act(() => result.current.run(REQUEST, []))
    expect(result.current.session.memory).toEqual({ anchors: 2, summaryChars: 340, audience: 'executive', audienceRule: 'compliance' })
  })

  it('selectSession loads the detail: memory and the turns, replacing the current thread', async () => {
    estimateMock.mockResolvedValue(sessionEstimate())
    const { result } = await mounted()
    await act(() => result.current.run(REQUEST, []))
    getSessionMock.mockResolvedValue(
      sessionDetail({
        session_id: 'other',
        history_turns: 2,
        turns: [
          sessionTurn({ description: 'a', estimate: 'A', attachment_names: ['spec.pdf'] }),
          sessionTurn({ description: 'b', estimate: 'B', cache_hit: true }),
        ],
      }),
    )

    await act(() => result.current.selectSession('other'))

    expect(result.current.session).toEqual({ id: 'other', metadata: METADATA, turns: 2, memory: { anchors: 0, summaryChars: 0, audience: null, audienceRule: null } })
    expect(result.current.turns.map((turn) => [turn.description, turn.text, turn.attachmentNames])).toEqual([
      ['a', 'A', ['spec.pdf']],
      ['b', 'B', []],
    ])
    expect(result.current.turns[0].meta).toEqual({ prompt_version: 'v3', cache_hit: false })
    expect(result.current.turns[1].meta).toEqual({ prompt_version: 'v3', cache_hit: true })
    expect(localStorage.getItem('estimator.sessionId')).toBe('other')
  })

  it('selectSession on a session without estimate goes back to idle', async () => {
    const { result } = await mounted()
    getSessionMock.mockResolvedValue(sessionDetail({ session_id: 'other', turns: [], history_turns: 0 }))

    await act(() => result.current.selectSession('other'))

    expect(result.current.turns).toEqual([])
  })

  it('selectSession does nothing for the active session', async () => {
    const { result } = await mounted()

    await act(() => result.current.selectSession('s1'))

    expect(getSessionMock).not.toHaveBeenCalled()
  })

  it('selectSession refreshes the list on 404 and keeps the current session', async () => {
    const { result } = await mounted()
    getSessionMock.mockRejectedValue(new ApiError('Error HTTP 404: not found', 404))
    const before = listSessionsMock.mock.calls.length

    await act(() => result.current.selectSession('gone'))

    expect(listSessionsMock.mock.calls.length).toBe(before + 1)
    expect(result.current.session.id).toBe('s1')
    expect(result.current.error).toBe('Error HTTP 404: not found')
  })
})
