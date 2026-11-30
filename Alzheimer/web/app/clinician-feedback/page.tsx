import { Suspense } from 'react'
import { ClinicianFeedbackView } from '@/components/clinician-feedback-view'
import { Loading } from '@/components/ui'

export default function ClinicianFeedbackPage() {
  return (
    <Suspense fallback={<Loading />}>
      <ClinicianFeedbackView />
    </Suspense>
  )
}
