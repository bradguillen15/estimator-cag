import { fireEvent, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { pdf } from '../test/fixtures'
import { withLocale } from '../test/render'
import { EstimateForm, PENDING_DRAFT_KEY } from './EstimateForm'

const DESCRIPTION = 'Portal interno para reservar salas de reuniones.'

function setup(busy = false, locale: 'es' | 'en' = 'es') {
  const onSubmit = vi.fn()
  const user = userEvent.setup()
  withLocale(<EstimateForm busy={busy} onSubmit={onSubmit} />, locale)
  return {
    onSubmit,
    user,
    description: screen.getByLabelText(
      locale === 'es' ? /transcripción o descripción del proyecto/i : /transcript or project description/i,
    ),
    submit: screen.getByRole('button', {
      name: locale === 'es' ? /generar estimación|generando/i : /generate estimate|generating/i,
    }),
  }
}

describe('EstimateForm', () => {
  it('keeps submit disabled until the description reaches 20 characters', async () => {
    const { user, description, submit } = setup()
    expect(submit).toBeDisabled()

    await user.type(description, 'Muy corto')
    expect(screen.getByText(/9 \/ 20000/)).toBeInTheDocument()
    expect(screen.getByText(/mínimo 20/)).toBeInTheDocument()
    expect(submit).toBeDisabled()

    await user.type(description, ' pero ahora ya alcanza')
    expect(submit).toBeEnabled()
    expect(screen.queryByText(/mínimo 20/)).not.toBeInTheDocument()
  })

  it('ignores surrounding whitespace when counting', async () => {
    const { user, description, submit } = setup()
    await user.type(description, `   ${'x'.repeat(19)}   `)
    expect(submit).toBeDisabled()
  })

  it('keeps a pasted text over the limit whole, says so and blocks submit', () => {
    const { description, submit } = setup()
    fireEvent.change(description, { target: { value: 'x'.repeat(20001) } })

    expect(description).toHaveValue('x'.repeat(20001))
    expect(description).not.toHaveAttribute('maxlength') // the browser would cut the paste silently
    expect(description).toBeInvalid()
    expect(screen.getByText(/demasiado largo, máximo 20000/)).toBeInTheDocument()
    expect(submit).toBeDisabled()
  })

  it('submits the trimmed description with the default options', async () => {
    const { user, description, submit, onSubmit } = setup()

    await user.type(description, `  ${DESCRIPTION}  `)
    await user.click(submit)

    expect(onSubmit).toHaveBeenCalledWith(
      {
        description: DESCRIPTION,
        project_type: 'mobile_app',
        detail_level: 'medium',
        output_format: 'phases_table',
      },
      [],
      false,
    )
  })

  it('submits the options the user picked', async () => {
    const { user, description, submit, onSubmit } = setup()

    await user.type(description, DESCRIPTION)
    await user.selectOptions(screen.getByLabelText('Tipo de proyecto'), 'Pipeline de datos')
    await user.selectOptions(screen.getByLabelText('Nivel de detalle'), 'Detallado')
    await user.selectOptions(screen.getByLabelText('Formato de salida'), 'Narrativo')
    await user.click(submit)

    expect(onSubmit).toHaveBeenCalledWith(
      {
        description: DESCRIPTION,
        project_type: 'data_pipeline',
        detail_level: 'detailed',
        output_format: 'narrative',
      },
      [],
      false,
    )
  })

  it('omits the audience when left on automatic and sends the chosen tier otherwise', async () => {
    const { user, description, submit, onSubmit } = setup()
    await user.type(description, DESCRIPTION)

    expect(screen.getByLabelText('Audiencia')).toHaveValue('auto')
    await user.click(submit)
    expect(onSubmit.mock.calls[0][0]).not.toHaveProperty('audience')

    await user.selectOptions(screen.getByLabelText('Audiencia'), 'Ejecutivo')
    await user.click(submit)
    expect(onSubmit.mock.calls[1][0]).toHaveProperty('audience', 'executive')
  })

  it('shows English labels when the locale is English', async () => {
    const { user, description, submit, onSubmit } = setup(false, 'en')

    expect(screen.getByLabelText('Project type')).toBeInTheDocument()
    await user.type(description, DESCRIPTION)
    await user.selectOptions(screen.getByLabelText('Project type'), 'Data pipeline')
    await user.click(submit)

    expect(onSubmit).toHaveBeenCalledWith(
      expect.objectContaining({ project_type: 'data_pipeline' }),
      [],
      false,
    )
    expect(submit).toHaveTextContent('Generate estimate')
  })

  it('submits with Cmd/Ctrl+Enter from the description', async () => {
    const { user, description, onSubmit } = setup()

    await user.type(description, DESCRIPTION)
    await user.keyboard('{Meta>}{Enter}{/Meta}')
    await user.keyboard('{Control>}{Enter}{/Control}')

    expect(onSubmit).toHaveBeenCalledTimes(2)
  })

  it('does not submit an invalid description with the shortcut', async () => {
    const { user, description, onSubmit } = setup()
    await user.type(description, 'corto{Meta>}{Enter}{/Meta}')
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('shows progress and blocks resubmission while busy', async () => {
    const { user, description, submit, onSubmit } = setup(true)

    await user.type(description, `${DESCRIPTION}{Meta>}{Enter}{/Meta}`)

    expect(submit).toHaveTextContent('Generando…')
    expect(submit).toBeDisabled()
    expect(onSubmit).not.toHaveBeenCalled()
  })

  it('passes the selected files on submit and lets the user remove one', async () => {
    const { user, description, submit, onSubmit } = setup()
    const a = pdf('a.pdf')
    const b = pdf('b.pdf')

    await user.type(description, DESCRIPTION)
    await user.upload(screen.getByLabelText(/adjuntos/i), [a, b])
    expect(screen.getByText('a.pdf')).toBeInTheDocument()
    expect(screen.getByText('b.pdf')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Quitar a.pdf' }))
    expect(screen.queryByText('a.pdf')).not.toBeInTheDocument()

    await user.click(submit)
    expect(onSubmit).toHaveBeenCalledWith(expect.any(Object), [b], false)
  })

  it('accepts only PDF and Word files in the picker', () => {
    setup()
    const input = screen.getByLabelText(/adjuntos/i)
    expect(input).toHaveAttribute('accept', '.pdf,.docx')
    expect(input).toHaveAttribute('multiple')
  })

  it('caps the attachments at 5 and shows a hint', async () => {
    const { user, description, submit, onSubmit } = setup()
    const files = Array.from({ length: 7 }, (_, index) => pdf(`f${index}.pdf`))

    await user.type(description, DESCRIPTION)
    await user.upload(screen.getByLabelText(/adjuntos/i), files)

    expect(screen.getAllByRole('button', { name: /^Quitar / })).toHaveLength(5)
    expect(screen.queryByText('f5.pdf')).not.toBeInTheDocument()
    expect(screen.getByText(/Máximo 5 archivos/)).toBeInTheDocument()

    await user.click(submit)
    expect(onSubmit).toHaveBeenCalledWith(expect.any(Object), files.slice(0, 5), false)
  })

  it('adds dropped PDF/Word files and rejects other types with a hint', async () => {
    const { user, description, submit, onSubmit } = setup()
    const a = pdf('a.pdf')
    const image = new File(['x'], 'photo.png', { type: 'image/png' })
    const zone = screen.getByText(/arrastra archivos aquí/i)
    const dataTransfer = { files: [a, image], types: ['Files'], dropEffect: 'none' }

    fireEvent.dragOver(zone, { dataTransfer })
    expect(zone.closest('label')).toHaveAttribute('data-dragging', 'true')
    fireEvent.drop(zone, { dataTransfer })

    expect(zone.closest('label')).not.toHaveAttribute('data-dragging')
    expect(screen.getByText('a.pdf')).toBeInTheDocument()
    expect(screen.queryByText('photo.png')).not.toBeInTheDocument()
    expect(screen.getByText(/solo se aceptan archivos pdf o word/i)).toBeInTheDocument()

    await user.type(description, DESCRIPTION)
    await user.click(submit)
    expect(onSubmit).toHaveBeenCalledWith(expect.any(Object), [a], false)
  })

  it('reads as a follow-up composer once the session has turns', () => {
    const onSubmit = vi.fn()
    withLocale(<EstimateForm busy={false} onSubmit={onSubmit} followUp />, 'en')

    expect(screen.getByPlaceholderText(/Continue the conversation/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Send' })).toBeInTheDocument()
  })

  it('clears the draft and files, but keeps the options, when resetKey changes', async () => {
    const user = userEvent.setup()
    const { rerender } = withLocale(<EstimateForm busy={false} onSubmit={vi.fn()} resetKey={0} />)
    await user.type(screen.getByLabelText(/transcripción o descripción del proyecto/i), DESCRIPTION)
    await user.upload(screen.getByLabelText(/adjuntos/i), pdf('brief.pdf'))
    await user.selectOptions(screen.getByLabelText('Nivel de detalle'), 'detailed')

    rerender(<EstimateForm busy={false} onSubmit={vi.fn()} resetKey={1} />)

    expect(screen.getByLabelText(/transcripción o descripción del proyecto/i)).toHaveValue('')
    expect(screen.queryByText('brief.pdf')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Nivel de detalle')).toHaveValue('detailed')
  })

  it('keeps the text typed while the estimate was running', async () => {
    const user = userEvent.setup()
    const { rerender } = withLocale(<EstimateForm busy={false} onSubmit={vi.fn()} resetKey={0} />)
    const description = screen.getByLabelText(/transcripción o descripción del proyecto/i)
    await user.type(description, DESCRIPTION)
    await user.click(screen.getByRole('button', { name: /generar estimación/i }))
    await user.clear(description)
    await user.type(description, 'El siguiente mensaje')

    rerender(<EstimateForm busy={false} onSubmit={vi.fn()} resetKey={1} />)

    expect(description).toHaveValue('El siguiente mensaje')
  })

  it('restores the unsent text and the options of its conversation', async () => {
    const user = userEvent.setup()
    const form = (storageKey: string) => <EstimateForm busy={false} onSubmit={vi.fn()} storageKey={storageKey} />
    const first = withLocale(form(PENDING_DRAFT_KEY)) // typed before the session exists
    await user.type(screen.getByLabelText(/transcripción o descripción del proyecto/i), 'Borrador')
    await user.selectOptions(screen.getByLabelText('Tipo de proyecto'), 'data_pipeline')
    first.unmount()

    const second = withLocale(form('composer:a'))
    expect(screen.getByLabelText(/transcripción o descripción del proyecto/i)).toHaveValue('Borrador')
    expect(screen.getByLabelText('Tipo de proyecto')).toHaveValue('data_pipeline')
    second.unmount()

    withLocale(form('composer:b')) // another conversation starts clean
    expect(screen.getByLabelText(/transcripción o descripción del proyecto/i)).toHaveValue('')
    expect(screen.getByLabelText('Tipo de proyecto')).toHaveValue('mobile_app')
  })

  it('keeps the critic review off by default and passes it on when toggled', async () => {
    const { user, description, submit, onSubmit } = setup()
    const toggle = screen.getByRole('checkbox', { name: 'Revisión con crítico' })
    expect(toggle).not.toBeChecked()
    expect(screen.getByText(/tarda más y usa más llamadas/i)).toBeInTheDocument()

    await user.type(description, DESCRIPTION)
    await user.click(submit)
    expect(onSubmit.mock.calls[0][2]).toBe(false)

    await user.click(toggle)
    await user.click(submit)
    expect(onSubmit.mock.calls[1][2]).toBe(true)
  })

  it('labels the critic review toggle in English', () => {
    setup(false, 'en')
    expect(screen.getByRole('checkbox', { name: 'Critic review' })).toBeInTheDocument()
  })
})
