import Navbar from './components/layout/Navbar'
import Dashboard from './pages/Dashboard'

export default function App() {
  return (
    <div className="min-h-screen bg-app text-label">
      <Navbar />
      <Dashboard />
    </div>
  )
}
