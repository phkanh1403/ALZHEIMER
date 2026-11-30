import { Suspense } from 'react'
import { PatientRiskView } from '@/components/patient-risk-view'
import { Loading } from '@/components/ui'

export default function PatientRiskPage() {
  return (
    <Suspense fallback={<Loading />}>
      <PatientRiskView />
    </Suspense>
  )
}
