export interface ApiEnvelope<T> {
  code: number
  success?: boolean
  msg?: string
  detail?: string | Array<{ msg?: string }>
  data: T
}

export class CursorExpiredError extends Error {
  readonly status: number

  constructor(message: string, status = 410) {
    super(message)
    this.name = 'CursorExpiredError'
    this.status = status
  }
}

export interface ParseJsonOptions {
  treatGoneAsCursorExpired?: boolean
  requireData?: boolean
}

export async function parseJsonOrThrow<T>(
  resp: Response,
  options: ParseJsonOptions = {}
): Promise<T> {
  const body = (await resp.json().catch(() => ({}))) as Partial<ApiEnvelope<T>>
  const missingRequiredData = options.requireData === true && !body.data
  if (!resp.ok || body.success === false || missingRequiredData) {
    let message = `HTTP ${resp.status}`
    if (typeof body.detail === 'string') {
      message = body.detail
    } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
      message = body.detail[0].msg
    } else if (typeof body.msg === 'string') {
      message = body.msg
    }
    if (options.treatGoneAsCursorExpired && (resp.status === 410 || resp.status === 400)) {
      throw new CursorExpiredError(message, resp.status)
    }
    throw new Error(message)
  }
  return body.data as T
}
