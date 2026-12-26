// Netlify port of the Flask API in "brainbloom_final (1)/brainbloom_clean/app.py".
// model.json is generated from the trained model by ml/export_for_netlify.py.
import model from './model.json'

const GRADE_LABELS = ['A (>=3.5)', 'B (3.0-3.5)', 'C (2.5-3.0)', 'D (2.0-2.5)', 'F (<2.0)']
const GRADE_LETTERS = ['A', 'B', 'C', 'D', 'F']
const CHARTS = ['confusion_matrix.png', 'feature_importance.png', 'grade_distribution.png', 'model_comparison.png']

const THRESHOLDS: Record<number, [number, number]> = {
  6: [12, 18], 7: [14, 21], 8: [16, 24], 9: [18, 27], 10: [20, 30], 11: [22, 33], 12: [24, 36],
}

const ARCHETYPES = [
  { name: 'Aiden', gpa: 3.85, study: 14, abs: 3, grade: 'A', note: 'High study, low absences' },
  { name: 'Priya', gpa: 3.61, study: 12, abs: 5, grade: 'A', note: 'Consistent effort' },
  { name: 'Marcus',gpa: 3.12, study: 10, abs: 8, grade: 'B', note: 'Average study, sports' },
  { name: 'Lila',  gpa: 3.30, study: 11, abs: 6, grade: 'B', note: 'Tutored, moderate effort' },
  { name: 'Omar',  gpa: 2.75, study: 7, abs: 12, grade: 'C', note: 'Below-avg study' },
  { name: 'Chloe', gpa: 2.60, study: 8, abs: 10, grade: 'C', note: 'Limited study time' },
  { name: 'Dev',   gpa: 2.25, study: 5, abs: 18, grade: 'D', note: 'Low engagement' },
  { name: 'Ethan', gpa: 3.92, study: 16, abs: 2, grade: 'A', note: 'Top performer' },
  { name: 'Sofia', gpa: 2.88, study: 9, abs: 7, grade: 'C', note: 'Average, no tutoring' },
  { name: 'Zara',  gpa: 1.90, study: 4, abs: 22, grade: 'F', note: 'Attendance issues' },
]

// Matches Python's round(): exact ties go to the even digit.
function round(x: number, digits = 0): number {
  const scaled = x * 10 ** digits
  const floor = Math.floor(scaled)
  const isExactTie = scaled - floor === 0.5 && Number.isInteger(x * 2 ** 20)
  if (isExactTie) return (floor % 2 === 0 ? floor : floor + 1) / 10 ** digits
  return Number(x.toFixed(digits))
}

function predictProba(row: number[]): number[] {
  // scikit-learn trees compare 32-bit inputs against 64-bit thresholds.
  const x = row.map((v, i) => Math.fround((v - model.mean[i]) / model.scale[i]))
  const sums: number[] = model.classes.map(() => 0)
  for (const tree of model.trees) {
    let node = 0
    while (tree.left[node] !== -1) {
      node = x[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node]
    }
    tree.leaves[tree.leaf[node]].forEach((p, i) => { sums[i] += p })
  }
  return sums.map((s) => s / model.trees.length)
}

function classify(input: Record<string, unknown>): Response {
  const num = (key: string, fallback: number) => Number(input[key] ?? fallback)
  const age = Math.trunc(num('age', 10))
  const logicPct = num('logic_pct', 50)
  const attentionPct = num('attention_pct', 50)
  const overall = num('overall', 50)

  if (!Number.isFinite(age) || [logicPct, attentionPct, overall].some((v) => !(v >= 0 && v <= 100))) {
    return Response.json({ error: 'age must be a number and scores must be between 0 and 100' }, { status: 400 })
  }

  const studyTime = round(2 + (logicPct / 100) * 18, 1)
  const absences = round(28 - (attentionPct / 100) * 25)
  const gpa = round(1.0 + (overall / 100) * 3.0, 2)

  const values: Record<string, number> = {
    Age: age, Gender: 0, Ethnicity: 0, ParentalEducation: 2,
    StudyTimeWeekly: studyTime, Absences: absences, Tutoring: overall >= 60 ? 1 : 0,
    ParentalSupport: Math.min(4, round((overall / 100) * 4)), Extracurricular: logicPct >= 55 ? 1 : 0,
    Sports: 0, Music: 0, Volunteering: 0, GPA: gpa,
  }
  const proba = predictProba(model.features.map((f) => values[f] ?? 0))
  const predicted = model.classes[proba.indexOf(Math.max(...proba))]

  const [min, max] = THRESHOLDS[age] ?? [20, 30]
  const focusMin = round((attentionPct / 100) * max, 1)
  const status = focusMin < min ? 'below_threshold' : focusMin < min + (max - min) * 0.25 ? 'borderline' : 'normal'

  const distance = (a: (typeof ARCHETYPES)[number]) =>
    Math.abs(gpa - a.gpa) / 4 + Math.abs(studyTime - a.study) / 18 + Math.abs(absences - a.abs) / 25

  const recs: { title: string; reason: string; skill: string; icon: string }[] = []
  if (status !== 'normal' || attentionPct < 60) {
    recs.push(
      { title: 'Simon Says', reason: 'Trains attention sequencing', skill: 'focus', icon: '🟢' },
      { title: 'Maze Runner', reason: 'Sustained focus training', skill: 'focus', icon: '🌀' },
      { title: 'Attention Training', reason: 'Science-backed techniques', skill: 'focus', icon: '👁️' },
    )
  }
  if (logicPct < 65) {
    recs.push(
      { title: 'Pattern Puzzles', reason: 'Trains logical sequencing', skill: 'logic', icon: '🔢' },
      { title: 'Number Sort', reason: 'Builds reasoning speed', skill: 'logic', icon: '⬆️' },
      { title: 'Number Patterns', reason: 'Core logic topic', skill: 'logic', icon: '📚' },
    )
  }
  if (recs.length === 0) {
    recs.push(
      { title: 'Memory Match', reason: 'Strengthen working memory', skill: 'memory', icon: '🃏' },
      { title: 'Advanced Patterns', reason: 'Keep pushing logic skills', skill: 'logic', icon: '🔢' },
      { title: 'Brain Science', reason: 'Learn about your brain', skill: 'memory', icon: '🌍' },
    )
  }

  const { stats } = model
  return Response.json({
    predicted_grade: GRADE_LETTERS[predicted],
    predicted_label: GRADE_LABELS[predicted],
    probabilities: Object.fromEntries(proba.map((p, i) => [GRADE_LETTERS[i], round(p * 100, 1)])),
    est_gpa: gpa,
    logic_pct: logicPct,
    attention_pct: attentionPct,
    overall,
    attention: {
      est_focus_min: focusMin, threshold_min: min, threshold_max: max, status, age,
      gap: Math.max(0, round(min - focusMin, 1)),
    },
    comparison: {
      study_time: { you: studyTime, avg: stats.avg_study, unit: 'hrs/wk' },
      absences: { you: absences, avg: stats.avg_absences, unit: 'days' },
      est_gpa: { you: gpa, avg: stats.avg_gpa, unit: '' },
      attention_idx: { you: round(attentionPct / 100, 2), avg: 0.5, unit: '' },
    },
    nearest_students: [...ARCHETYPES].sort((a, b) => distance(a) - distance(b)).slice(0, 3),
    recommendations: recs,
    dataset_n: stats.n,
    model_used: model.model_used,
  })
}

export default async (req: Request) => {
  switch (new URL(req.url).pathname.replace(/\/$/, '')) {
    case '/api/status':
      return Response.json({
        ready: true,
        message: 'Model loaded and ready.',
        best_model: model.metrics.best_model,
        test_acc: model.metrics.test_acc,
        all_models: model.metrics.all_models,
      })
    case '/api/stats':
      return Response.json(model.stats)
    case '/api/charts':
      return Response.json({ charts: CHARTS })
    case '/api/classify': {
      if (req.method !== 'POST') return Response.json({ error: 'Use POST' }, { status: 405 })
      const body = await req.json().catch(() => null)
      if (!body || typeof body !== 'object') return Response.json({ error: 'Invalid JSON body' }, { status: 400 })
      return classify(body as Record<string, unknown>)
    }
    default:
      return Response.json({ error: 'Not found' }, { status: 404 })
  }
}

// Chart images are static files under /api/charts/, so only exact paths are listed.
export const config = {
  path: ['/api/status', '/api/stats', '/api/charts', '/api/classify'],
}
