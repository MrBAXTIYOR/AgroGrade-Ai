export default function Header() {
  return (
    <header className="header">
      <a className="brand" href="#main" aria-label="AgroGrade AI home">
        <span className="brand-mark">AG</span>
        <span>AgroGrade <strong>AI</strong></span>
      </a>
      <nav aria-label="Main navigation">
        <a className="nav-link active" href="#main">Dashboard</a>
        <a className="nav-link" href="#model-info">About</a>
      </nav>
    </header>
  );
}
