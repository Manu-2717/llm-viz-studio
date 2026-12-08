/// <reference types="vite/client" />
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import html from '../index.html?raw'
import { applyTheme, THEME_KEY, useTheme } from './theme'

const bootstrap = html.match(/<script>([\s\S]*?)<\/script>/)![1]

function Toggle() {
  const { theme, toggleTheme } = useTheme()
  return <button aria-pressed={theme === 'dark'} onClick={toggleTheme}>{theme}</button>
}

describe('theme preference', () => {
  let media: EventTarget & { matches: boolean }
  let container: HTMLDivElement
  let root: ReturnType<typeof createRoot>
  beforeEach(() => {
    ;(globalThis as any).IS_REACT_ACT_ENVIRONMENT = true
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: vi.fn((key: string) => values.get(key) ?? null),
      setItem: vi.fn((key: string, value: string) => { values.set(key, value) }),
      clear: () => values.clear(),
    })
    media = Object.assign(new EventTarget(), { matches: false })
    vi.stubGlobal('matchMedia', vi.fn(() => media))
    container = document.createElement('div')
    document.body.append(container)
    root = createRoot(container)
    applyTheme('light')
  })
  afterEach(async () => {
    await act(async () => root.unmount())
    container.remove()
    window.localStorage.clear()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })
  const boot = () => new Function(bootstrap)()
  const mount = () => act(async () => root.render(<Toggle />))

  it.each([false, true])('uses the system preference before rendering (dark=%s)', async dark => {
    media.matches = dark
    boot()
    expect(document.documentElement.dataset.theme).toBe(dark ? 'dark' : 'light')
    expect(document.documentElement.style.colorScheme).toBe(dark ? 'dark' : 'light')
    await mount()
    expect(container.textContent).toBe(dark ? 'dark' : 'light')
  })

  it('toggles, persists after reload, and ignores system changes after a choice', async () => {
    boot()
    await mount()
    await act(async () => container.querySelector('button')!.click())
    expect(window.localStorage.getItem(THEME_KEY)).toBe('dark')
    expect(container.querySelector('button')!.getAttribute('aria-pressed')).toBe('true')
    boot()
    expect(document.documentElement.dataset.theme).toBe('dark')
    await act(async () => media.dispatchEvent(new Event('change')))
    expect(document.documentElement.dataset.theme).toBe('dark')
    await act(async () => container.querySelector('button')!.click())
    expect(window.localStorage.getItem(THEME_KEY)).toBe('light')
  })

  it('follows system changes with no saved choice and synchronizes other tabs', async () => {
    boot()
    await mount()
    // A storage event also clears any previous in-memory explicit preference.
    await act(async () => window.dispatchEvent(new StorageEvent('storage', { key: THEME_KEY })))
    media.matches = true
    await act(async () => media.dispatchEvent(new Event('change')))
    expect(container.textContent).toBe('dark')
    window.localStorage.setItem(THEME_KEY, 'light')
    await act(async () => window.dispatchEvent(new StorageEvent('storage', { key: THEME_KEY })))
    expect(container.textContent).toBe('light')
  })

  it('falls back for invalid preferences and remains usable when storage throws', async () => {
    window.localStorage.setItem(THEME_KEY, 'invalid')
    media.matches = true
    boot()
    expect(document.documentElement.dataset.theme).toBe('dark')
    vi.spyOn(window.localStorage, 'getItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => { throw new Error('blocked') })
    boot()
    await mount()
    await act(async () => container.querySelector('button')!.click())
    expect(container.textContent).toBe('light')
    await act(async () => media.dispatchEvent(new Event('change')))
    expect(container.textContent).toBe('light')
  })
})
