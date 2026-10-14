import { Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import About from "./pages/About";
import Analyse from "./pages/Analyse";
import Evaluation from "./pages/Evaluation";
import History from "./pages/History";
import ModelStatus from "./pages/ModelStatus";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Analyse />} />
        <Route path="history" element={<History />} />
        <Route path="models" element={<ModelStatus />} />
        <Route path="evaluation" element={<Evaluation />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<Analyse />} />
      </Route>
    </Routes>
  );
}
