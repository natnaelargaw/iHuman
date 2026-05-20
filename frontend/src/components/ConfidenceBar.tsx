interface Props {
  value: number   // 0–1
  color?: string
}

export function ConfidenceBar({ value, color = 'bg-indigo-500' }: Props) {
  const pct = Math.round(value * 100)
  return (
    <div className="mt-1">
      <div className="flex justify-between text-xs text-gray-400 mb-1">
        <span>Confidence</span>
        <span>{pct}%</span>
      </div>
      <div className="w-full bg-gray-700 rounded-full h-1.5">
        <div
          className={`${color} h-1.5 rounded-full transition-all duration-700`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  )
}
