import type { Metadata, Viewport } from 'next'
import { Shell } from '@/components/shell'
import './globals.css'
import './workspace.css'

export const metadata: Metadata = {
  title: 'NeuroPath | MCI Dementia Risk',
  description: 'Research decision support: risk of a dementia diagnosis within 1–3 years for adults with MCI.',
  icons: {
    icon: [
      { url: '/icon-light-32x32.png', media: '(prefers-color-scheme: light)' },
      { url: '/icon-dark-32x32.png', media: '(prefers-color-scheme: dark)' },
      { url: '/icon.svg', type: 'image/svg+xml' },
    ],
    apple: '/apple-icon.png',
  },
}

export const viewport: Viewport = { colorScheme: 'light', themeColor: '#f6f8fb', width: 'device-width', initialScale: 1 }

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="antialiased">
        <Shell>{children}</Shell>
      </body>
    </html>
  )
}
