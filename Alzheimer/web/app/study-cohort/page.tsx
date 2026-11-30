import { Suspense } from 'react'
import { StudyCohortView } from '@/components/study-cohort-view'
import { Loading } from '@/components/ui'

export default function StudyCohortPage() {
  return (
    <Suspense fallback={<Loading />}>
      <StudyCohortView />
    </Suspense>
  )
}
