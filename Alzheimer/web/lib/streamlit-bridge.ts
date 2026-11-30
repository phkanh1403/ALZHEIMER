export function buildStreamlitUrl(
  patientId: string,
  age: number | string,
  mmse: number | string,
  faq: number | string,
  adas13: number | string,
  ravlt: number | string
): string {
  const baseUrl = (
    process.env.NEXT_PUBLIC_STREAMLIT_URL || 'http://localhost:8504'
  ).replace(/\/+$/, '');
  const params = new URLSearchParams({
    patientId,
    age: String(age),
    mmse: String(mmse),
    faq: String(faq),
    adas13: String(adas13),
    ravlt: String(ravlt),
  });

  return `${baseUrl}/?${params.toString()}`;
}